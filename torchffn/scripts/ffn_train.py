#!/usr/bin/env python3
"""
Training script for FFN models.

This script provides a command-line interface for training FFN models
on EM volume data with various configuration options.
"""

import argparse
import fcntl
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

_process_start = (time.time(), time.monotonic()) if os.environ.get('FFN_PHASE_TRACE') == '1' else None

import numpy as np
import torch
import torch.distributed as dist
import yaml

# Add torchffn to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from torchffn.models import FFN3D, create_ffn3d_small
from torchffn.training import TrainingLoop, TrainingConfig
from torchffn.training.loop import _configure_distributed_env
from torchffn.training.batching import BatchContract, CyclingDistributedSampler, UpdateBatchSampler
from torchffn.data import ClassBalancedSampler, EMVolumeDataset, FIB25Dataset, SyntheticDataset
from torch.utils.data import DataLoader, DistributedSampler
from torchffn.phase_trace import emit, phase, stamp


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train FFN model")
    
    # Configuration
    parser.add_argument("--config", type=str, required=True,
                       help="Path to YAML configuration file")
    parser.add_argument("--data-dir", type=str, default=None,
                       help="Path to data directory (overrides config)")
    parser.add_argument("--out-dir", type=str, default=None,
                       help="Output directory (overrides config)")
    
    # Model options
    parser.add_argument("--model-type", type=str, default="baseline",
                       choices=["baseline", "small", "custom"],
                       help="Model type to use")
    
    # Training options
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Per-device batch size (no gradient accumulation)")
    parser.add_argument("--microbatch-size", type=int, default=None,
                       help="Microbatch cap for explicit gradient accumulation")
    parser.add_argument("--global-batch-size", type=int, default=None,
                       help="Global samples per optimizer update")
    parser.add_argument("--epochs", type=int, default=None,
                       help="Number of epochs (overrides config)")
    parser.add_argument("--steps", type=int, default=None,
                       help="Maximum total optimizer steps")
    parser.add_argument("--recurrent-passes", type=int, default=None,
                       help="Optimizer updates on each retained exact cohort")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--distributed", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None,
                       help="Learning rate (overrides config)")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (overrides config)")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    
    # Data options
    parser.add_argument("--synthetic", action="store_true",
                       help="Use synthetic data instead of real data")
    parser.add_argument("--num-samples", type=int, default=None,
                       help="Number of synthetic samples (overrides config)")
    
    # Logging
    parser.add_argument("--log-interval", type=int, default=None,
                       help="Logging interval (overrides config)")
    parser.add_argument("--save-interval", type=int, default=None,
                       help="Save interval in epochs (overrides config)")
    parser.add_argument("--save-interval-steps", "--save-step-interval", dest="save_step_interval", type=int, default=None,
                       help="Save interval in optimizer updates (overrides config)")
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_model(config: dict, model_type: str) -> FFN3D:
    """Create FFN model based on configuration and type."""
    if model_type == "baseline":
        return FFN3D(**config['model'])
    elif model_type == "small":
        return create_ffn3d_small(
            input_channels=config['model']['input_channels'],
            center_crop_size=config['model']['center_crop_size']
        )
    else:  # custom
        return FFN3D(**config['model'])


def _region(value: list, name: str) -> tuple[slice, slice, slice]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must contain three [start, stop] pairs")
    if any(not isinstance(pair, (list, tuple)) or len(pair) != 2 or
           any(type(n) is not int for n in pair) or pair[0] < 0 or pair[0] >= pair[1]
           for pair in value):
        raise ValueError(f"{name} must contain three nonempty integer [start, stop] pairs")
    return tuple(slice(start, stop) for start, stop in value)


def create_dataset(config: dict, args, split: str = 'train') -> torch.utils.data.Dataset:
    """Construct only the explicitly selected dataset and region."""
    dataset_config = config.get('data', {})
    _resolve_workers(config, args)
    if args.synthetic:
        if split != 'train':
            raise ValueError("synthetic validation requires a separate explicit dataset")
        return SyntheticDataset(
            num_samples=args.num_samples if args.num_samples is not None else dataset_config.get('num_samples', 1000),
            volume_size=tuple(dataset_config.get('volume_size', [64, 64, 32])),
            fov_size=tuple(dataset_config.get('fov_size', [33, 33, 17])),
            center_crop_size=tuple(dataset_config.get('center_crop_size', [17, 17, 9])),
            num_objects_range=tuple(dataset_config.get('num_objects_range', [1, 3])),
            object_size_range=tuple(dataset_config.get('object_size_range', [3.0, 8.0])),
            noise_level=dataset_config.get('noise_level', 0.1),
            seed=config.get('training', {}).get('seed', 42)
        )
    if dataset_config.get('type') == 'fib25':
        if args.data_dir is not None:
            raise ValueError("--data-dir is only supported for data.type=em")
        required = ('raw_path', 'label_path', 'raw_key', 'label_key', 'raw_axes', 'label_axes', f'{split}_region')
        missing = [name for name in required if dataset_config.get(name) is None]
        if missing:
            raise ValueError(f"FIB25 data requires explicit fields: {', '.join(missing)}")
        for name in ('raw_path', 'label_path', 'raw_key', 'label_key'):
            if not isinstance(dataset_config[name], str) or not dataset_config[name].strip():
                raise ValueError(f"data.{name} must be a nonempty string")
        for name in ('raw_path', 'label_path'):
            if not Path(dataset_config[name]).is_file():
                raise FileNotFoundError(f"FIB25 data.{name} is not a file: {dataset_config[name]}")
        for name in ('raw_axes', 'label_axes'):
            axes = dataset_config[name]
            if not isinstance(axes, (list, tuple)) or len(axes) != 3 or any(type(axis) is not int for axis in axes) or sorted(axes) != [0, 1, 2]:
                raise ValueError(f"data.{name} must be a permutation of [0, 1, 2]")
        preload = dataset_config.get('preload', True)
        if type(preload) is not bool:
            raise ValueError('data.preload must be a boolean')
        region = _region(dataset_config[f'{split}_region'], f'data.{split}_region')
        if dataset_config.get('validation_region') is not None:
            train_region = _region(dataset_config['train_region'], 'data.train_region')
            validation_region = _region(dataset_config['validation_region'], 'data.validation_region')
            if all(a.start < b.stop and b.start < a.stop for a, b in zip(train_region, validation_region)):
                raise ValueError("FIB25 train and validation regions must be disjoint")
        return FIB25Dataset(
            dataset_config['raw_path'], dataset_config['label_path'],
            raw_key=dataset_config['raw_key'], label_key=dataset_config['label_key'],
            raw_axes=tuple(dataset_config['raw_axes']), label_axes=tuple(dataset_config['label_axes']),
            region=region,
            patch_size=tuple(dataset_config.get('patch_size', [49, 49, 49])),
            fov_size=tuple(dataset_config.get('fov_size', [33, 33, 33])),
            center_crop_size=tuple(dataset_config.get('center_crop_size', [33, 33, 33])),
            raw_offset=dataset_config.get('raw_offset', 0.0), raw_scale=dataset_config.get('raw_scale', 1.0),
            preload=preload,
        )
    if dataset_config.get('type') == 'em':
        data_dir = args.data_dir if args.data_dir is not None else dataset_config.get('data_dir')
        if not data_dir:
            raise ValueError("data.type=em requires data.data_dir or --data-dir")
        return EMVolumeDataset(
            data_dir=data_dir,
            split=split,
            fov_size=tuple(config.get('data', {}).get('fov_size', [33, 33, 17])),
            center_crop_size=tuple(config.get('data', {}).get('center_crop_size', [17, 17, 9])),
            samples_per_volume=config.get('data', {}).get('samples_per_volume', 100),
            augmentation_config=config.get('data', {}).get('augmentation'),
            normalize_method=config.get('data', {}).get('normalize_method', 'per_volume'),
            seed=config.get('training', {}).get('seed', 42)
        )
    raise ValueError("choose data.type=fib25 or data.type=em, or pass --synthetic")


class BalancedDistributedSampler(DistributedSampler):
    """Balance classes using disjoint rank shards; tiny classes repeat across ranks."""

    def __init__(self, dataset: torch.utils.data.Dataset, fractions: np.ndarray, *, rank: int,
                 world_size: int, batch_size: int, seed: int, bin_edges: list[float] | None = None,
                 contract: BatchContract | None = None) -> None:
        super().__init__(dataset, num_replicas=world_size, rank=rank, shuffle=False, seed=seed)
        if len(fractions) != len(dataset):
            raise ValueError("fraction index length does not match FIB25 dataset")
        balanced = ClassBalancedSampler(fractions, seed=seed, bin_edges=bin_edges)
        self.groups = balanced.groups
        self.active_classes = balanced.active_classes
        self.num_samples = ((len(dataset) + world_size * batch_size - 1) //
                            (world_size * batch_size)) * batch_size
        self.total_size = self.num_samples * world_size
        if contract is not None:
            updates = (len(dataset) + contract.global_batch_size - 1) // contract.global_batch_size
            self.num_samples = updates * contract.quota(rank)
            self.total_size = updates * contract.global_batch_size

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng([self.seed, self.epoch])
        shards: dict[int, np.ndarray] = {}
        for class_id in self.active_classes:
            class_id = int(class_id)
            class_rng = np.random.default_rng([self.seed, self.epoch, class_id])
            group = class_rng.permutation(self.groups[class_id])
            if len(group) >= self.num_replicas:
                shards[class_id] = group[self.rank::self.num_replicas].copy()
            else:
                offset = self.rank % len(group)
                shards[class_id] = group[offset:offset + 1].copy()
            del group
        counts = {int(class_id): 0 for class_id in self.active_classes}
        emitted = 0
        while emitted < self.num_samples:
            for class_id in rng.permutation(self.active_classes):
                class_id = int(class_id)
                shard = shards[class_id]
                yield int(shard[counts[class_id] % len(shard)])
                counts[class_id] += 1
                emitted += 1
                if emitted == self.num_samples:
                    return


def create_dataloader(dataset: torch.utils.data.Dataset, config: dict, args) -> DataLoader:
    """Create data loader."""
    training = config.get('training', {})
    workers = _resolve_workers(config, args)
    if training.get('recurrent_passes', 1) > 1 and not isinstance(dataset, FIB25Dataset):
        raise ValueError("recurrence requires a FIB25 dataset")
    distributed = training.get('distributed', False)
    if distributed and not dist.is_initialized():
        _configure_distributed_env()
    rank = (dist.get_rank() if dist.is_initialized() else int(os.environ['RANK'])) if distributed else 0
    world_size = (dist.get_world_size() if dist.is_initialized() else int(os.environ['WORLD_SIZE'])) if distributed else 1
    batching = config.get('batch', {})
    accumulation = batching.get('gradient_accumulation', False)
    if type(accumulation) is not bool:
        raise ValueError("batch.gradient_accumulation must be a boolean")
    contract = None
    if accumulation:
        if 'per_device_batch_size' in batching:
            raise ValueError("per_device_batch_size is ambiguous with gradient accumulation")
        contract = BatchContract(batching.get('global_batch_size'), batching.get('microbatch_size'), world_size)
        batch_size = contract.microbatch_size
    else:
        if 'microbatch_size' in batching:
            raise ValueError("microbatch_size requires gradient accumulation")
        batch_size = batching.get('per_device_batch_size', training.get('batch_size', 4))
        global_batch = batching.get('global_batch_size', batch_size * world_size)
        if type(batch_size) is not int or type(global_batch) is not int or batch_size <= 0 or global_batch <= 0:
            raise ValueError("global and per-device batch sizes must be positive integers")
        if global_batch != batch_size * world_size:
            raise ValueError("global_batch_size must equal world_size * per_device_batch_size; gradient accumulation is not supported")
    seed = training.get('seed', 42)
    sampler = None
    collate_fn = None
    if isinstance(dataset, FIB25Dataset):
        cache = config.get('data', {}).get('fraction_cache')
        if not isinstance(cache, str) or not cache.strip():
            raise ValueError("data.fraction_cache is required for FIB25 class balancing")
        cache_path = Path(cache)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(cache_path) + '.lock', 'a') as cache_lock:
            with phase('fraction_index_lock_wait'):
                fcntl.flock(cache_lock, fcntl.LOCK_EX)
            with phase('fraction_index'):
                fractions = dataset.fraction_index(cache_path)
            fcntl.flock(cache_lock, fcntl.LOCK_UN)
        with phase('sampler_construction'):
            sampler = BalancedDistributedSampler(dataset, fractions, rank=rank, world_size=world_size,
                                                 batch_size=batch_size, seed=seed,
                                                 bin_edges=config.get('data', {}).get('bin_edges'), contract=contract)
        collate_fn = dataset.collate_recurrent
    elif contract is not None:
        sampler = CyclingDistributedSampler(dataset, rank=rank, contract=contract, seed=seed)
    elif distributed:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, seed=seed, drop_last=True)
    generator = torch.Generator().manual_seed(seed + rank)
    loader_options = dict(collate_fn=collate_fn, num_workers=workers,
                          pin_memory=training.get('device', 'cpu').split(':')[0] in ('cuda', 'xpu'),
                          generator=generator)
    if contract is not None:
        loader = DataLoader(dataset, batch_sampler=UpdateBatchSampler(sampler, contract), **loader_options)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None,
                            sampler=sampler, drop_last=True, **loader_options)
    if len(loader) == 0:
        raise ValueError("training dataset has fewer samples per rank than the per-device batch size")
    return loader


def _resolve_workers(config: dict, args) -> int:
    passes = config.get('training', {}).get('recurrent_passes', 1)
    if type(passes) is not int or passes <= 0:
        raise ValueError("training.recurrent_passes must be a positive integer")
    workers = args.num_workers
    if workers is not None and (type(workers) is not int or workers < 0):
        raise ValueError("num_workers must be a nonnegative integer")
    if passes > 1:
        if args.synthetic or config.get('data', {}).get('type') != 'fib25':
            raise ValueError("recurrence requires data.type=fib25")
        if config.get('batch', {}).get('gradient_accumulation') is not True:
            raise ValueError("recurrence requires exact gradient accumulation")
        if workers not in (None, 0):
            raise ValueError("recurrence requires zero loader workers")
        return 0
    return 2 if workers is None else workers


def update_config_with_args(config: dict, args):
    """Update configuration with command line arguments."""
    if args.out_dir is not None:
        config.setdefault('training', {})['save_dir'] = args.out_dir
    
    if args.batch_size is not None:
        config.setdefault('batch', {})['per_device_batch_size'] = args.batch_size
    if args.microbatch_size is not None:
        config.setdefault('batch', {})['microbatch_size'] = args.microbatch_size
    if args.global_batch_size is not None:
        config.setdefault('batch', {})['global_batch_size'] = args.global_batch_size
    
    if args.epochs is not None:
        config.setdefault('training', {})['num_epochs'] = args.epochs
    if args.steps is not None:
        config.setdefault('training', {})['steps'] = args.steps
    if getattr(args, 'recurrent_passes', None) is not None:
        config.setdefault('training', {})['recurrent_passes'] = args.recurrent_passes
    if args.distributed is not None:
        config.setdefault('training', {})['distributed'] = args.distributed
    if args.seed is not None:
        config.setdefault('training', {})['seed'] = args.seed
    
    if args.lr is not None:
        config.setdefault('training', {})['learning_rate'] = args.lr
    
    if args.device is not None:
        config.setdefault('training', {})['device'] = args.device
    
    if args.resume is not None:
        config.setdefault('training', {})['resume_from'] = args.resume
    
    if args.log_interval is not None:
        config.setdefault('training', {})['log_interval'] = args.log_interval
    
    if args.save_interval is not None:
        config.setdefault('training', {})['save_interval'] = args.save_interval
    if getattr(args, 'save_step_interval', None) is not None:
        config.setdefault('training', {})['save_step_interval'] = args.save_step_interval
    for key in ('num_epochs', 'steps', 'log_interval', 'save_interval', 'save_step_interval', 'recurrent_passes'):
        value = config.get('training', {}).get(key)
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"training.{key} must be a positive integer")
    _resolve_workers(config, args)


def main():
    """Main training function."""
    if _process_start is not None:
        emit('process_bootstrap', _process_start, stamp())
    args = parse_args()
    
    # Load configuration
    with phase('config_load'):
        config = load_config(args.config)
    
    # Update config with command line arguments
    update_config_with_args(config, args)
    torch.manual_seed(config.get('training', {}).get('seed', 42))
    
    # Create model
    print("Creating model...")
    with phase('model_construction'):
        model = create_model(config, args.model_type)
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create dataset
    print("Creating dataset...")
    with phase('dataset_construction', split='train'):
        dataset = create_dataset(config, args)
    print(f"Dataset created with {len(dataset)} samples")
    
    # Create data loader
    with phase('dataloader_construction', split='train'):
        dataloader = create_dataloader(dataset, config, args)
    batch_sampler = dataloader.batch_sampler
    sampler = batch_sampler.sampler
    batch_size = batch_sampler.contract.microbatch_size if isinstance(batch_sampler, UpdateBatchSampler) else dataloader.batch_size
    print(f"Data loader created with batch size {batch_size}")
    val_loader = None
    if not args.synthetic and config.get('data', {}).get('type') == 'fib25' and config['data'].get('validation_region') is not None:
        with phase('dataset_construction', split='validation'):
            val_dataset = create_dataset(config, args, split='validation')
        val_sampler = None
        if config.get('training', {}).get('distributed', False):
            val_sampler = DistributedSampler(val_dataset, num_replicas=sampler.num_replicas,
                                             rank=sampler.rank, shuffle=False)
        with phase('dataloader_construction', split='validation'):
            val_loader = DataLoader(val_dataset, batch_size=batch_size, sampler=val_sampler,
                                    collate_fn=val_dataset.collate_recurrent, num_workers=_resolve_workers(config, args))
    
    # Create training configuration
    training_config_dict = config.get('training', {}).copy()
    training_config_dict['batch_size'] = batch_size
    
    # Convert string values to appropriate types
    if 'learning_rate' in training_config_dict:
        training_config_dict['learning_rate'] = float(training_config_dict['learning_rate'])
    if 'weight_decay' in training_config_dict:
        training_config_dict['weight_decay'] = float(training_config_dict['weight_decay'])
    
    training_config = TrainingConfig(
        model_config=config.get('model', {}),
        **training_config_dict
    )
    
    # Create training loop
    print("Creating training loop...")
    with phase('training_loop_construction'):
        training_loop = TrainingLoop(
            model=model,
            train_loader=dataloader,
            val_loader=val_loader,
            config=training_config
        )
    
    # Start training
    print("Starting training...")
    try:
        training_loop.train()
    except KeyboardInterrupt:
        print("Training interrupted by user")
    finally:
        training_loop.close()
    
    print("Training completed!")


if __name__ == "__main__":
    main()
