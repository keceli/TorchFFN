"""
Training loop for FFN models.

This module provides the main training loop with support for mixed precision,
gradient clipping, learning rate scheduling, and logging.
"""

import os
import random
import re
from collections.abc import Iterator
from contextlib import nullcontext
from hashlib import sha256
from itertools import count
from pathlib import Path
from typing import Dict, Optional, Union
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
import yaml

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    # Create a dummy SummaryWriter class
    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass
        def add_scalar(self, *args, **kwargs):
            pass
        def close(self):
            pass

from .losses import create_loss_function
from .batching import UpdateBatchSampler
from .recurrence import _Cohort, _RetainedBatch, _recurrence_descriptor, _replay_configuration
from ..data.fib25 import FIB25Dataset
from ..phase_trace import UpdateTrace, enabled as trace_enabled, phase


def _atomic_checkpoint_save(payload: dict, path: Path) -> None:
    """Publish on the same filesystem without exposing a partial pickle."""
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temporary.open('xb') as stream:
            torch.save(payload, stream)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _configure_distributed_env() -> None:
    """Translate PALS variables to the environment used by process-group init."""
    for target, sources in (
        ('RANK', ('PALS_RANKID', 'PMIX_RANK')),
        ('LOCAL_RANK', ('PALS_LOCAL_RANKID',)),
        ('WORLD_SIZE', ('PALS_NRANKS',)),
    ):
        if target not in os.environ:
            for source in sources:
                if source in os.environ:
                    os.environ[target] = os.environ[source]
                    break
    nodes = []
    if 'PBS_NODEFILE' in os.environ:
        with open(os.environ['PBS_NODEFILE']) as nodefile:
            nodes = list(dict.fromkeys(line.strip() for line in nodefile if line.strip()))
    if 'WORLD_SIZE' not in os.environ and 'PALS_LOCAL_SIZE' in os.environ and nodes:
        os.environ['WORLD_SIZE'] = str(int(os.environ['PALS_LOCAL_SIZE']) * len(nodes))
    if nodes:
        os.environ.setdefault('MASTER_ADDR', nodes[0])
    os.environ.setdefault('MASTER_PORT', '29500')
    for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'):
        if name not in os.environ:
            raise ValueError(f"distributed launch requires {name}")
    rank, local_rank, world_size = (int(os.environ[name]) for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    if world_size <= 0 or not 0 <= rank < world_size or local_rank < 0:
        raise ValueError("invalid distributed rank or world size")


def _center_crop(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    if tensor.ndim != 5 or len(shape) != 3 or any(
        size <= 0 or size > outer for outer, size in zip(tensor.shape[-3:], shape)
    ):
        raise ValueError("crop must fit within a 5D tensor")
    slices = tuple(slice((outer - size) // 2, (outer - size) // 2 + size)
                   for outer, size in zip(tensor.shape[-3:], shape))
    return tensor[(slice(None), slice(None), *slices)]


def update_pom_logits(pom_logits: torch.Tensor, delta_logits: torch.Tensor) -> torch.Tensor:
    """Add predicted logits to the centered POM crop, never probabilities."""
    if pom_logits.shape[:2] != delta_logits.shape[:2] or delta_logits.ndim != 5:
        raise ValueError("POM and logits must have matching batch and channel dimensions")
    return _center_crop(pom_logits, tuple(delta_logits.shape[-3:])) + delta_logits


def update_batch_pom(
    pom_logits: torch.Tensor, logits: torch.Tensor, starts: torch.Tensor
) -> torch.Tensor:
    """Replace full-POM windows with cumulative output logits at spatial starts.

    Starts are [batch, 3] in D/H/W order. The model output is centered within
    each FOV; here the caller supplies starts for the output-sized windows.
    """
    if pom_logits.ndim != 5 or logits.ndim != 5 or pom_logits.shape[:2] != logits.shape[:2]:
        raise ValueError("POM and logits must be 5D with matching batch and channel dimensions")
    if starts.shape != (pom_logits.shape[0], 3):
        raise ValueError("starts must have shape [batch, 3]")
    updated = pom_logits.clone()
    for index, start in enumerate(starts.tolist()):
        if any(pos < 0 or pos + size > outer for pos, size, outer in
               zip(start, logits.shape[-3:], pom_logits.shape[-3:])):
            raise ValueError("POM update window is out of bounds")
        slices = tuple(slice(pos, pos + size) for pos, size in zip(start, logits.shape[-3:]))
        region = (index, slice(None), *slices)
        updated[region] = logits[index]
    return updated


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute accuracy for binary segmentation."""
    predictions = torch.sigmoid(logits) > threshold
    correct = (predictions == (targets > threshold)).float()
    return correct.mean().item()


def compute_f1_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute F1 score for binary segmentation."""
    predictions = torch.sigmoid(logits) > threshold
    
    # Convert to binary
    pred_binary = predictions.float()
    target_binary = (targets > threshold).float()
    
    # Compute true positives, false positives, false negatives
    tp = (pred_binary * target_binary).sum()
    fp = (pred_binary * (1 - target_binary)).sum()
    fn = ((1 - pred_binary) * target_binary).sum()
    
    # Compute precision and recall
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    
    # Compute F1 score
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    return f1.item()


def _metric_statistics(logits: torch.Tensor, targets: torch.Tensor, loss: torch.Tensor) -> list[float]:
    predictions = torch.sigmoid(logits) > 0.5
    positive = targets > 0.5
    counts = torch.stack(((predictions == positive).sum(), (predictions & positive).sum(),
                          (predictions & ~positive).sum(), (~predictions & positive).sum()))
    correct, tp, fp, fn = counts.tolist()
    samples = targets.shape[0]
    return [loss.item() * samples, samples, correct, targets.numel(), tp, fp, fn]


class TrainingConfig:
    """Configuration for training."""
    
    def __init__(
        self,
        # Model parameters
        model_config: Dict,
        
        # Training parameters
        batch_size: int = 8,
        num_epochs: int = 100,
        learning_rate: float = 0.0012,
        weight_decay: float = 0.0,
        
        # Optimization parameters
        optimizer: str = "adam",
        scheduler: str = "none",
        warmup_epochs: int = 10,
        gradient_clip_norm: float = 1.0,
        
        # Mixed precision
        use_amp: bool = True,
        amp_init_scale: float = 65536.0,
        
        # Loss parameters
        loss_config: Optional[Dict] = None,
        
        # Logging parameters
        log_interval: int = 10,
        save_interval: int = 1000,
        val_interval: int = 500,
        
        # Checkpointing
        save_dir: str = "checkpoints",
        resume_from: Optional[str] = None,
        
        # Device
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        
        # Random seed
        seed: int = 42,
        distributed: bool = False,
        steps: Optional[int] = None,
        fov_size: int = 33,
        gradient_clip_value: float = 0.7,
        recurrent_passes: int = 1,
        save_step_interval: Optional[int] = None,
    ):
        self.model_config = model_config
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_epochs = warmup_epochs
        self.gradient_clip_norm = gradient_clip_norm
        self.gradient_clip_value = gradient_clip_value
        self.use_amp = use_amp
        self.amp_init_scale = amp_init_scale
        self.loss_config = loss_config or {'type': 'ffn', 'bce_weight': 1.0, 'dice_weight': 0.0}
        self.log_interval = log_interval
        self.save_interval = save_interval
        if save_step_interval is not None and (type(save_step_interval) is not int or save_step_interval <= 0):
            raise ValueError("save_step_interval must be a positive integer")
        self.save_step_interval = save_step_interval
        self.val_interval = val_interval
        self.save_dir = save_dir
        self.resume_from = resume_from
        self.device = device
        self.seed = seed
        self.distributed = distributed
        self.steps = steps
        self.fov_size = fov_size
        if type(recurrent_passes) is not int or recurrent_passes <= 0:
            raise ValueError("recurrent_passes must be a positive integer")
        self.recurrent_passes = recurrent_passes
        if steps is not None and steps <= 0:
            raise ValueError("steps must be positive")
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "TrainingConfig":
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return cls(model_config=config.get('model', {}), **config.get('training', {}))


class TrainingLoop:
    """
    Main training loop for FFN models.
    
    Handles training with mixed precision, gradient clipping, learning rate
    scheduling, checkpointing, and logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: Optional[Union[TrainingConfig, str]] = None,
    ):
        """
        Args:
            model: FFN model to train
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            config: Training configuration
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        if isinstance(config, str):
            self.config = TrainingConfig.from_yaml(config)
        else:
            self.config = config or TrainingConfig({})

        batch_sampler = self.train_loader.batch_sampler
        self.batch_contract = batch_sampler.contract if isinstance(batch_sampler, UpdateBatchSampler) else None
        self.sampler = batch_sampler.sampler if self.batch_contract is not None else self.train_loader.sampler
        if self.config.recurrent_passes > 1:
            if self.batch_contract is None or not isinstance(self.train_loader.dataset, FIB25Dataset):
                raise ValueError("recurrence requires exact batching and a FIB25 dataset")
            if self.train_loader.num_workers != 0 or self.train_loader.persistent_workers:
                raise ValueError("recurrence requires zero loader workers")
        if self.config.loss_config.get('reduction', 'mean') != 'mean':
            raise ValueError("training metrics require a mean-reduced loss")

        # The legacy gradient_clip_norm setting is retained for config compatibility;
        # paper training clips each gradient element using gradient_clip_value.
        self.device = torch.device(self.config.device)
        self._owns_process_group = False
        if self.config.distributed:
            if not dist.is_initialized():
                _configure_distributed_env()
            local_rank = int(os.environ.get('LOCAL_RANK', '0'))
            rank = dist.get_rank() if dist.is_initialized() else int(os.environ['RANK'])
            world_size = dist.get_world_size() if dist.is_initialized() else int(os.environ['WORLD_SIZE'])
            sampler = self.sampler
            if not isinstance(sampler, DistributedSampler) or sampler.rank != rank or sampler.num_replicas != world_size:
                raise ValueError("distributed training requires a DistributedSampler matching rank and world size")
            if self.device.type in ('cuda', 'xpu'):
                device_index = 0 if self.device.type == 'xpu' and torch.xpu.device_count() == 1 else local_rank
                self.device = torch.device(self.device.type, device_index)
                getattr(torch, self.device.type).set_device(self.device)
            if not dist.is_initialized():
                backend = {'cpu': 'gloo', 'cuda': 'nccl', 'xpu': 'xccl'}[self.device.type]
                with phase('process_group_init', backend=backend):
                    dist.init_process_group(backend=backend)
                self._owns_process_group = True
        self.rank = dist.get_rank() if self.config.distributed else 0
        if self.batch_contract is not None:
            world_size = dist.get_world_size() if self.config.distributed else 1
            if self.batch_contract.world_size != world_size or self.sampler.rank != self.rank:
                raise ValueError("batch contract must match the training rank and world size")
        with phase('model_to_device', self.device):
            self.model.to(self.device)
        if self.config.distributed:
            device_ids = [self.device.index] if self.device.type != 'cpu' else None
            with phase('ddp_wrap', self.device):
                self.model = DistributedDataParallel(self.model, device_ids=device_ids)

        seed = self.config.seed + self.rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Initialize training components
        with phase('training_components_setup'):
            self._setup_training()
        
        # Initialize logging
        with phase('logging_setup'):
            self._setup_logging()
        
        # Load checkpoint if resuming
        self.start_epoch = 0
        self.global_step = 0
        self.batch_in_epoch = 0
        self.epoch_microbatches_processed = 0
        self.active_cohort = None
        self._in_update = False
        self.epoch_totals = {'loss': 0.0, 'accuracy': 0.0, 'f1_score': 0.0}
        self.epoch_metric_statistics = [0.0] * 7
        self.epoch_start_rng = None
        if self.config.resume_from:
            with phase('checkpoint_load'):
                self._load_checkpoint(self.config.resume_from)
    
    def _setup_training(self):
        """Setup training components (optimizer, scheduler, loss, etc.)."""
        # Create optimizer
        if self.config.optimizer.lower() == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer.lower() == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )
        elif self.config.optimizer.lower() == "sgd":
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")
        
        # Create scheduler
        if self.config.scheduler.lower() == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.num_epochs,
                eta_min=self.config.learning_rate * 0.01
            )
        elif self.config.scheduler.lower() == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=max(1, self.config.num_epochs // 3),
                gamma=0.1
            )
        elif self.config.scheduler.lower() == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=10
            )
        else:
            self.scheduler = None
        
        # Create loss function
        self.criterion = create_loss_function(self.config.loss_config).to(self.device)
        
        # Mixed precision scaler
        if self.config.use_amp:
            self.scaler = torch.amp.GradScaler(
                self.device.type,
                init_scale=self.config.amp_init_scale,
                enabled=self.device.type != 'cpu',
            )
        else:
            self.scaler = None
    
    def _setup_logging(self):
        """Setup logging and checkpointing."""
        # Create save directory
        self.save_dir = Path(self.config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(self.save_dir / "logs") if self.rank == 0 else None
        
        # Training metrics
        self.train_metrics = {
            'loss': 0.0,
            'accuracy': 0.0,
            'f1_score': 0.0,
            'lr': 0.0,
            'epoch': 0,
            'step': 0,
        }
        
        self.val_metrics = {
            'loss': 0.0,
            'accuracy': 0.0,
            'f1_score': 0.0,
            'epoch': 0,
        }
    
    def train(self):
        """Run the training loop."""
        print(f"Starting training for {self.config.num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.start_epoch, self.config.num_epochs):
            if self.config.steps is not None and self.global_step >= self.config.steps:
                break
            sampler = self.sampler
            if hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)
            dataset = self.train_loader.dataset
            if hasattr(dataset, 'set_epoch'):
                dataset.set_epoch(epoch)
            # Train for one epoch
            train_metrics = self._train_epoch(epoch)
            if self.batch_in_epoch:
                self._log_partial_metrics(epoch, train_metrics)
                self._save_checkpoint(epoch, train_metrics['loss'], is_final=True)
                break
            
            # Validate
            if self.val_loader is not None and (epoch + 1) % self.config.val_interval == 0:
                val_metrics = self._validate_epoch(epoch)
                self.val_metrics.update(val_metrics)
                self.val_metrics['epoch'] = epoch
            
            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(train_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Log epoch metrics
            self._log_epoch_metrics(epoch, train_metrics)

            if (self.config.save_step_interval is not None and
                    self.global_step % self.config.save_step_interval == 0):
                self._save_checkpoint(epoch, train_metrics['loss'], is_step=True)
            
            # Save checkpoint
            if (epoch + 1) % self.config.save_interval == 0:
                self._save_checkpoint(epoch, train_metrics['loss'])
            self._save_checkpoint(epoch, train_metrics['loss'], is_final=True)
        
        print("Training completed!")
    
    def _forward_batch(self, batch: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Direct batches use input/target; recurrent batches also supply pom_logits.

        Recurrent input may instead be an image channel. When image and POM are
        larger than the FOV, both are centered before feeding the model. A
        preassembled input must contain POM probabilities, not POM logits.
        """
        target = batch['target'].to(self.device)
        pom_logits = batch.get('pom_logits')
        if pom_logits is None:
            logits = self.model(batch['input'].to(self.device))
        else:
            pom_logits = pom_logits.to(self.device)
            if 'image' in batch:
                image = batch['image'].to(self.device)
                shape = tuple(min(size, self.config.fov_size) for size in image.shape[-3:])
                image = _center_crop(image, shape)
                pom_input_logits = _center_crop(pom_logits, shape)
                input_tensor = torch.cat((image, torch.sigmoid(pom_input_logits)), dim=1)
            else:
                input_tensor = batch['input'].to(self.device)
            delta_logits = self.model(input_tensor)
            logits = update_pom_logits(pom_logits, delta_logits)
        if target.shape != logits.shape:
            target = _center_crop(target, tuple(logits.shape[-3:]))
        if target.shape != logits.shape:
            raise ValueError("target and logits must have matching batch and channel dimensions")
        loss = self.criterion(logits.float(), target.float())
        return logits, target, loss

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        num_batches = len(self.train_loader)
        recurrent = self.config.recurrent_passes > 1
        if recurrent:
            resume_rng = self._capture_rng() if self.batch_in_epoch else None
            if not self.batch_in_epoch:
                self.epoch_start_rng = self._capture_rng()
            self.train_loader.batch_sampler.set_start_update(self.batch_in_epoch // self.batch_contract.rounds)
            source = iter(self.train_loader)
            if resume_rng is not None:
                self._restore_rng(resume_rng)
            batches = self._retained_batches(source)
        elif self.batch_in_epoch:
            if self.train_loader.persistent_workers:
                raise ValueError("mid-epoch resume requires non-persistent loader workers")
            resume_rng = self._capture_rng()
            self._restore_rng(self.epoch_start_rng)
        else:
            self.epoch_start_rng = self._capture_rng()
        if not recurrent:
            batches = iter(self.train_loader)
            for _ in range(self.batch_in_epoch):
                next(batches)
            if self.batch_in_epoch:
                self._restore_rng(resume_rng)

        rounds = self.batch_contract.rounds if self.batch_contract is not None else 1
        update_statistics = [0.0] * 7
        trace = None
        if trace_enabled():
            batches = self._traced_batches(batches, epoch, rounds)
        for batch_idx, batch in enumerate(batches, start=self.epoch_microbatches_processed):
            if trace_enabled():
                trace = self._update_trace
                if recurrent:
                    trace.fields['pass'] = self.active_cohort.completed_passes
            if batch_idx % rounds == 0:
                self.optimizer.zero_grad()
                self._in_update = True
            with trace.phase('forward', synchronize=True) if trace else nullcontext():
                with torch.amp.autocast(self.device.type, enabled=self.config.use_amp):
                    logits, target, loss = self._forward_batch(batch)
            if self.batch_contract is not None:
                weighted_loss = loss * (target.shape[0] * self.batch_contract.world_size /
                                        self.batch_contract.global_batch_size)
            else:
                weighted_loss = loss
            with trace.phase('backward', synchronize=True) if trace else nullcontext():
                if self.scaler is not None:
                    self.scaler.scale(weighted_loss).backward()
                else:
                    weighted_loss.backward()

            # Compute metrics
            with trace.phase('metric_sync', synchronize=True) if trace else nullcontext():
                with torch.no_grad():
                    statistics = _metric_statistics(logits, target, loss)
                    self.epoch_metric_statistics = [a + b for a, b in zip(self.epoch_metric_statistics, statistics)]
                    update_statistics = [a + b for a, b in zip(update_statistics, statistics)]
                loss_sum, samples, correct, count, tp, fp, fn = statistics
                loss_value = loss_sum / samples
                accuracy = correct / count
                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
            
            # Update metrics
            self.epoch_totals['loss'] += loss_value
            self.epoch_totals['accuracy'] += accuracy
            self.epoch_totals['f1_score'] += f1
            self.epoch_microbatches_processed += 1
            if recurrent:
                with trace.phase('pom_update', synchronize=True) if trace else nullcontext():
                    full_pom = batch['pom_logits']
                    starts = torch.tensor([[(outer - inner) // 2 for outer, inner in
                                            zip(full_pom.shape[-3:], logits.shape[-3:])]] * logits.shape[0])
                    batch['pom_logits'] = update_batch_pom(full_pom, logits.detach().cpu(), starts)
            if (batch_idx + 1) % rounds:
                continue

            with trace.phase('gradient_clip', synchronize=True) if trace else nullcontext():
                if self.scaler is not None and self.config.gradient_clip_value > 0:
                    self.scaler.unscale_(self.optimizer)
                if self.config.gradient_clip_value > 0:
                    for parameter in self.model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.clamp_(-self.config.gradient_clip_value, self.config.gradient_clip_value)

            with trace.phase('optimizer_step', synchronize=True) if trace else nullcontext():
                if self.scaler is not None:
                    previous_scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scaler.get_scale() < previous_scale:
                        raise RuntimeError("gradient scaler skipped optimizer update; no checkpoint was written")
                else:
                    self.optimizer.step()
            self._in_update = False
            self.global_step += 1
            if recurrent:
                self.active_cohort.completed_passes += 1
                if self.active_cohort.completed_passes == self.config.recurrent_passes:
                    self.active_cohort = None
            else:
                self.batch_in_epoch = batch_idx + 1

            if trace:
                trace.finish()

            log_step = batch_idx if self.batch_contract is None else self.global_step - 1
            if log_step % self.config.log_interval == 0:
                update_metrics = self._reduce_metrics(update_statistics)
                loss_value = update_metrics['loss']
                accuracy = update_metrics['accuracy']
                f1 = update_metrics['f1_score']
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch}, Batch {batch_idx}/{num_batches}, "
                      f"Loss: {loss_value:.6f}, Acc: {accuracy:.4f}, F1: {f1:.4f}, LR: {current_lr:.2e}")
                
                # Log to TensorBoard
                if self.writer is not None:
                    self.writer.add_scalar('train/loss', loss_value, self.global_step)
                    self.writer.add_scalar('train/accuracy', accuracy, self.global_step)
                    self.writer.add_scalar('train/f1_score', f1, self.global_step)
                    self.writer.add_scalar('train/lr', current_lr, self.global_step)
            update_statistics = [0.0] * 7
            if (self.config.save_step_interval is not None and
                    self.global_step % self.config.save_step_interval == 0 and
                    (self.batch_in_epoch != num_batches or self.active_cohort is not None)):
                checkpoint_loss = self._reduce_metrics(self.epoch_metric_statistics)['loss']
                self._save_checkpoint(epoch, checkpoint_loss, is_step=True)
            if (self.config.steps is not None and self.global_step >= self.config.steps and
                    (self.batch_in_epoch != num_batches or self.active_cohort is not None)):
                break
        if self.batch_in_epoch == 0:
            raise ValueError("training loader produced no batches")
        metrics = self._reduce_metrics(self.epoch_metric_statistics)
        if self.batch_in_epoch == num_batches and self.active_cohort is None:
            self.batch_in_epoch = 0
            self.epoch_microbatches_processed = 0
            self.epoch_totals = {'loss': 0.0, 'accuracy': 0.0, 'f1_score': 0.0}
            self.epoch_metric_statistics = [0.0] * 7
            self.epoch_start_rng = None
        return metrics

    def _reduce_metrics(self, statistics: list[float]) -> Dict[str, float]:
        if self.config.distributed:
            totals = torch.tensor(statistics, dtype=torch.float64, device=self.device)
            try:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            except RuntimeError as error:
                raise RuntimeError('distributed metric reduction failed; local metrics were not published') from error
            statistics = totals.tolist()
        loss, samples, correct, count, tp, fp, fn = statistics
        return {'loss': loss / samples, 'accuracy': correct / count,
                'f1_score': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}

    def _traced_batches(self, batches: Iterator, epoch: int, rounds: int) -> Iterator:
        for index in count(self.epoch_microbatches_processed):
            if index % rounds == 0:
                self._update_trace = UpdateTrace(epoch, self.global_step, self.device)
            with self._update_trace.phase('batch_acquisition'):
                try:
                    batch = next(batches)
                except StopIteration:
                    return
            yield batch

    def _retained_batches(self, source: Iterator[_RetainedBatch]) -> Iterator[_RetainedBatch]:
        while self.active_cohort is not None or self.batch_in_epoch < len(self.train_loader):
            if self.active_cohort is None:
                rounds = self.batch_contract.rounds
                first_ordinal = (self.batch_in_epoch // rounds) * self.batch_contract.quota(self.rank)
                with phase('cohort_acquisition', step=self.global_step):
                    self.active_cohort = _Cohort.acquire([next(source) for _ in range(rounds)], first_ordinal)
                self.batch_in_epoch += rounds
            yield from self.active_cohort.microbatches
    
    def _validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        statistics = [0.0] * 7
        
        with torch.no_grad():
            for batch in self.val_loader:
                with torch.amp.autocast(self.device.type, enabled=self.config.use_amp):
                    logits, target, loss = self._forward_batch(batch)
                
                batch_statistics = _metric_statistics(logits, target, loss)
                statistics = [a + b for a, b in zip(statistics, batch_statistics)]

        metrics = self._reduce_metrics(statistics)
        avg_loss, avg_accuracy, avg_f1 = metrics['loss'], metrics['accuracy'], metrics['f1_score']
        
        # Log validation metrics
        if self.writer is not None:
            self.writer.add_scalar('val/loss', avg_loss, epoch)
            self.writer.add_scalar('val/accuracy', avg_accuracy, epoch)
            self.writer.add_scalar('val/f1_score', avg_f1, epoch)
        
        print(f"Validation - Epoch {epoch}, Loss: {avg_loss:.6f}, Acc: {avg_accuracy:.4f}, F1: {avg_f1:.4f}")
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
            'f1_score': avg_f1
        }

    def _log_partial_metrics(self, epoch: int, metrics: Dict[str, float]) -> None:
        current_lr = self.optimizer.param_groups[0]['lr']
        self.train_metrics.update(metrics, lr=current_lr, epoch=epoch, step=self.global_step)
        print(f"Partial epoch {epoch}, step {self.global_step}, Loss: {metrics['loss']:.6f}, "
              f"Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(f'partial/train_{key}', value, self.global_step)
    
    def _log_epoch_metrics(self, epoch: int, train_metrics: Dict[str, float]):
        """Log epoch-level metrics."""
        current_lr = self.optimizer.param_groups[0]['lr']
        
        self.train_metrics.update({
            'loss': train_metrics['loss'],
            'accuracy': train_metrics['accuracy'],
            'f1_score': train_metrics['f1_score'],
            'lr': current_lr,
            'epoch': epoch,
            'step': self.global_step,
        })
        
        # Log to TensorBoard
        if self.writer is not None:
            self.writer.add_scalar('epoch/train_loss', train_metrics['loss'], epoch)
            self.writer.add_scalar('epoch/train_accuracy', train_metrics['accuracy'], epoch)
            self.writer.add_scalar('epoch/train_f1_score', train_metrics['f1_score'], epoch)
            self.writer.add_scalar('epoch/lr', current_lr, epoch)
    
    def _capture_rng(self):
        return {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'device': getattr(torch, self.device.type).get_rng_state(self.device)
            if self.device.type in ('cuda', 'xpu') else None,
            'loader': self.train_loader.generator.get_state()
            if self.train_loader.generator is not None else None,
            'sampler_generator': self.sampler.generator.get_state()
            if getattr(self.sampler, 'generator', None) is not None else None,
            'sampler': self.sampler.state_dict()
            if hasattr(self.sampler, 'state_dict') else None,
            'dataset': self.train_loader.dataset.state_dict()
            if hasattr(self.train_loader.dataset, 'state_dict') else None,
        }

    def _restore_rng(self, rng):
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng['device'] is not None and self.device.type in ('cuda', 'xpu'):
            getattr(torch, self.device.type).set_rng_state(rng['device'], self.device)
        if rng['loader'] is not None and self.train_loader.generator is not None:
            self.train_loader.generator.set_state(rng['loader'])
        if rng.get('sampler_generator') is not None:
            self.sampler.generator.set_state(rng['sampler_generator'])
        if rng.get('sampler') is not None:
            self.sampler.load_state_dict(rng['sampler'])
        if rng.get('dataset') is not None:
            self.train_loader.dataset.load_state_dict(rng['dataset'])

    def _trajectory_descriptor(self) -> dict:
        config = self.config
        scheduler = config.scheduler.lower()
        return {
            'optimizer': (config.optimizer.lower(), config.learning_rate, config.weight_decay),
            'scheduler': (scheduler, config.num_epochs if scheduler == 'cosine' else
                          max(1, config.num_epochs // 3) if scheduler == 'step' else None),
            'amp': (config.use_amp, config.amp_init_scale, self.device.type),
            'loss': config.loss_config.copy(),
            'gradient_clip_value': config.gradient_clip_value,
            'seed': config.seed,
            'model_config': config.model_config.copy(),
            'validation_interval': config.val_interval if self.val_loader is not None else None,
        }

    def _replay_descriptor(self, loader: DataLoader, sampler) -> dict:
        replay = _replay_configuration(loader, sampler)
        dataset = loader.dataset
        for name in ('volume_size', 'num_objects_range', 'object_size_range', 'noise_level'):
            if hasattr(dataset, name):
                replay['dataset'][name] = getattr(dataset, name)
        return replay

    def _save_checkpoint(self, epoch: int, loss: float, is_final: bool = False, is_step: bool = False) -> None:
        """Save model, per-rank RNG, and mid-epoch replay state."""
        with phase('checkpoint_total', epoch=epoch, step=self.global_step, final=is_final):
            self._save_checkpoint_impl(epoch, loss, is_final, is_step)

    def _save_checkpoint_impl(self, epoch: int, loss: float, is_final: bool, is_step: bool) -> None:
        checkpoint_name = ('final_checkpoint.pth' if is_final else
                           f'checkpoint_step_{self.global_step}.pth' if is_step else f'checkpoint_epoch_{epoch}.pth')
        publications: list[dict] = []
        if self.config.distributed:
            world_size = dist.get_world_size()
            if self.rank == 0:
                names = [checkpoint_name]
                if loss <= min(getattr(self, 'best_loss', float('inf')), loss):
                    names.append('best_model.pth')
                for name in names:
                    generation = uuid4().hex
                    publications.append({
                        'name': name, 'rank_state_format': 'sidecar_v1',
                        'rank_state_generation': generation, 'rank_state_world_size': world_size,
                        'rank_state_files': [f'{Path(name).stem}.rank{rank:05d}.{generation}.pth'
                                             for rank in range(world_size)],
                    })
            publications_plan: list[list[dict]] = [publications]
            with phase('checkpoint_plan_broadcast', epoch=epoch, step=self.global_step):
                dist.broadcast_object_list(publications_plan, src=0)
            publications = publications_plan[0]
        write_error: Exception | None = None
        rank_state: dict | None = None
        try:
            if self._in_update or (self.batch_contract is not None and self.batch_in_epoch % self.batch_contract.rounds):
                raise ValueError("checkpoints require complete update boundaries")
            with phase('checkpoint_state_capture', epoch=epoch, step=self.global_step):
                rank_state = {'rng': self._capture_rng(), 'epoch_start_rng': self.epoch_start_rng,
                              'epoch_totals': self.epoch_totals,
                              'epoch_metric_statistics': self.epoch_metric_statistics,
                              'epoch_microbatches_processed': self.epoch_microbatches_processed,
                              'loader_cursor': self.batch_in_epoch,
                              'sampler_update_cursor': self.batch_in_epoch // self.batch_contract.rounds
                              if self.batch_contract is not None else self.batch_in_epoch,
                              'active_cohort': self.active_cohort.checkpoint() if self.active_cohort is not None else None,
                              'replay_configuration': self._replay_descriptor(self.train_loader, self.sampler),
                              'validation_replay': self._replay_descriptor(self.val_loader, self.val_loader.sampler)
                              if self.val_loader is not None else None,
                              'validation_generator': self.val_loader.generator.get_state()
                              if self.val_loader is not None and self.val_loader.generator is not None else None}
            if publications:
                with phase('checkpoint_sidecar_write', epoch=epoch, step=self.global_step):
                    for publication in publications:
                        _atomic_checkpoint_save({
                            'format': 'sidecar_v1', 'version': 1,
                            'generation': publication['rank_state_generation'],
                            'rank': self.rank, 'world_size': world_size, 'rank_state': rank_state,
                        }, self.save_dir / publication['rank_state_files'][self.rank])
        except Exception as error:
            # Every rank reaches the failure reduction even if capture or file IO fails.
            write_error = error
        if self.config.distributed:
            failed = torch.tensor(int(write_error is not None), device=self.device)
            with phase('checkpoint_sidecar_status', epoch=epoch, step=self.global_step):
                dist.all_reduce(failed, op=dist.ReduceOp.MAX)
                if failed.item():
                    raise RuntimeError('checkpoint sidecar write failed; main checkpoint was not published') from write_error
        elif write_error is not None:
            raise write_error
        else:
            publications = [{'name': checkpoint_name, 'state_by_rank': [rank_state]}]
            if loss <= min(getattr(self, 'best_loss', float('inf')), loss):
                publications.append({'name': 'best_model.pth', 'state_by_rank': [rank_state]})

        publication_error: Exception | None = None
        if self.rank == 0:
            try:
                with phase('checkpoint_publish', epoch=epoch, step=self.global_step):
                    self._publish_checkpoint(epoch, loss, publications)
            except Exception as error:
                publication_error = error
        if self.config.distributed:
            publication_status = [str(publication_error) if publication_error is not None else None]
            with phase('checkpoint_publication_broadcast', epoch=epoch, step=self.global_step):
                dist.broadcast_object_list(publication_status, src=0)
            if publication_status[0] is not None:
                raise RuntimeError(f'checkpoint publication failed: {publication_status[0]}') from publication_error
        elif publication_error is not None:
            raise publication_error

    def _publish_checkpoint(
        self, epoch: int, loss: float, publications: list[dict],
    ) -> None:
        """Only rank zero serializes shared state, after all sidecars are published."""
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
        best_loss = min(getattr(self, 'best_loss', float('inf')), loss)
        checkpoint: dict = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'config': self.config.__dict__,
            'global_step': self.global_step,
            'best_loss': best_loss,
            'batch_in_epoch': self.batch_in_epoch,
            'batches_per_epoch': len(self.train_loader),
            'batch_contract': self.batch_contract.checkpoint() if self.batch_contract is not None else {'mode': 'legacy'},
            'recurrence': _recurrence_descriptor(self.config.recurrent_passes, self.config.fov_size),
            'trajectory': self._trajectory_descriptor(),
            'replay_configuration': self._replay_descriptor(self.train_loader, self.sampler),
            'validation_replay': self._replay_descriptor(self.val_loader, self.val_loader.sampler)
            if self.val_loader is not None else None,
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        for publication in publications:
            name = publication['name']
            checkpoint.update({key: value for key, value in publication.items() if key != 'name'})
            _atomic_checkpoint_save(checkpoint, self.save_dir / name)
        self.best_loss = best_loss
        # Keep immutable generations: deleting an old manifest's files can race resume readers.
        print(f"Checkpoint saved: {self.save_dir / publications[0]['name']}")
    
    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Agree on a validated publication before restoring mutable state."""
        load_error: Exception | None = None
        checkpoint: dict = {}
        rank_state: dict | None = None
        active_cohort: _Cohort | None = None
        identity: tuple[str | None, str] | None = None
        try:
            # Hash and load the same open inode, even if the pathname is replaced.
            with Path(checkpoint_path).open('rb') as stream:
                digest = sha256()
                if self.config.distributed:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(chunk)
                    stream.seek(0)
                checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
            checkpoint, rank_state, active_cohort = self._validate_checkpoint(checkpoint, checkpoint_path)
            identity = (checkpoint.get('rank_state_generation'), digest.hexdigest())
        except Exception as error:
            # This boundary must capture every local read/validation failure so
            # peers reach the same decision; the original exception is retained.
            load_error = error
        if self.config.distributed:
            failed = torch.tensor(int(load_error is not None), device=self.device)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item():
                raise RuntimeError('checkpoint read or validation failed on at least one rank; '
                                   'mutable state was not restored') from load_error
            publication = [identity]
            dist.broadcast_object_list(publication, src=0)
            mismatch = torch.tensor(int(identity != publication[0]), device=self.device)
            dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
            if mismatch.item():
                raise RuntimeError('checkpoint publication identity mismatch across ranks; '
                                   'mutable state was not restored')
        elif load_error is not None:
            raise load_error

        # Load model state
        model = self.model.module if isinstance(self.model, DistributedDataParallel) else self.model
        model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Load scheduler state
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # Load scaler state
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        # Load training state
        self.batch_in_epoch = checkpoint.get('batch_in_epoch', 0)
        self.active_cohort = active_cohort
        self.epoch_microbatches_processed = (rank_state.get('epoch_microbatches_processed', self.batch_in_epoch)
                                             if rank_state is not None else self.batch_in_epoch)
        self.start_epoch = checkpoint['epoch'] + (0 if self.batch_in_epoch else 1)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_loss = checkpoint.get('best_loss', checkpoint.get('loss', float('inf')))
        if rank_state is not None:
            self.epoch_start_rng = rank_state['epoch_start_rng']
            self.epoch_totals = rank_state['epoch_totals']
            self.epoch_metric_statistics = rank_state.get('epoch_metric_statistics') or [0.0] * 7
            self._restore_rng(rank_state['rng'])
            if rank_state.get('validation_generator') is not None:
                self.val_loader.generator.set_state(rank_state['validation_generator'])
        elif 'rng_by_rank' in checkpoint:
            self._restore_rng(checkpoint['rng_by_rank'][self.rank])

        print(f"Checkpoint loaded: {checkpoint_path}")
        print(f"Resuming from epoch {self.start_epoch}, step {self.global_step}")

    def _validate_checkpoint(
        self, checkpoint: dict, checkpoint_path: str,
    ) -> tuple[dict, dict | None, _Cohort | None]:
        """Read local rank state and validate replay without mutating the trainer."""
        current_contract = self.batch_contract.checkpoint() if self.batch_contract is not None else {'mode': 'legacy'}
        batch_in_epoch = checkpoint.get('batch_in_epoch', 0)
        if type(batch_in_epoch) is not int or not 0 <= batch_in_epoch <= len(self.train_loader):
            raise ValueError("invalid loader cursor")
        if checkpoint.get('batch_contract', {'mode': 'legacy'}) != current_contract:
            raise ValueError("resume requires the same batch contract")
        if batch_in_epoch and self.batch_contract is not None and batch_in_epoch % self.batch_contract.rounds:
            raise ValueError("mid-epoch resume requires a complete update boundary")
        if self.train_loader.persistent_workers:
            raise ValueError("resume requires non-persistent loader workers")
        if self.val_loader is not None and self.val_loader.persistent_workers:
            raise ValueError("resume requires non-persistent validation workers")
        if checkpoint.get('trajectory') != self._trajectory_descriptor():
            raise ValueError("resume requires the same trajectory configuration")
        if ((self.scheduler is not None) != ('scheduler_state_dict' in checkpoint) or
                (self.scaler is not None) != ('scaler_state_dict' in checkpoint)):
            raise ValueError("resume requires scheduler and scaler state")
        descriptor = _recurrence_descriptor(self.config.recurrent_passes, self.config.fov_size)
        if checkpoint.get('recurrence', descriptor if self.config.recurrent_passes == 1 else None) != descriptor:
            raise ValueError("resume requires the same recurrence descriptor")
        if checkpoint.get('batches_per_epoch') != len(self.train_loader):
            raise ValueError("resume requires the same loader length")
        validation_replay = (self._replay_descriptor(self.val_loader, self.val_loader.sampler)
                             if self.val_loader is not None else None)
        rank_state = None
        active_cohort = None
        world_size = dist.get_world_size() if self.config.distributed else 1
        if any(key.startswith('rank_state_') for key in checkpoint):
            generation = checkpoint.get('rank_state_generation')
            files = checkpoint.get('rank_state_files')
            if (checkpoint.get('rank_state_format') != 'sidecar_v1' or
                    type(checkpoint.get('rank_state_world_size')) is not int or
                    checkpoint['rank_state_world_size'] != world_size or
                    not isinstance(generation, str) or len(generation) != 32 or
                    any(character not in '0123456789abcdef' for character in generation) or
                    not isinstance(files, list) or len(files) != world_size or
                    any(not isinstance(name, str) for name in files) or
                    'state_by_rank' in checkpoint):
                raise ValueError('invalid rank state manifest')
            first_name = re.fullmatch(r'([A-Za-z0-9_-]+)\.rank00000\.' + generation + r'\.pth', files[0])
            if (first_name is None or len(set(files)) != world_size or
                    files != [f'{first_name[1]}.rank{rank:05d}.{generation}.pth' for rank in range(world_size)]):
                raise ValueError('invalid rank state manifest filenames or generation')
            sidecar = torch.load(Path(checkpoint_path).parent / files[self.rank],
                                 map_location='cpu', weights_only=False)
            if (not isinstance(sidecar, dict) or sidecar.get('format') != 'sidecar_v1' or
                    type(sidecar.get('version')) is not int or sidecar['version'] != 1 or
                    sidecar.get('generation') != generation or
                    type(sidecar.get('rank')) is not int or sidecar['rank'] != self.rank or
                    type(sidecar.get('world_size')) is not int or sidecar['world_size'] != world_size or
                    not isinstance(sidecar.get('rank_state'), dict)):
                raise ValueError('invalid rank state sidecar metadata or generation')
            rank_state = sidecar['rank_state']
            del sidecar
        elif 'state_by_rank' in checkpoint:
            if not isinstance(checkpoint['state_by_rank'], list) or len(checkpoint['state_by_rank']) != world_size:
                raise ValueError("resume requires the same rank state count")
            rank_state = checkpoint['state_by_rank'][self.rank]
            if rank_state is None:
                raise ValueError('invalid local rank state')
        if rank_state is not None:
            if not isinstance(rank_state, dict) or any(
                key not in rank_state for key in ('rng', 'epoch_start_rng', 'epoch_totals')
            ):
                raise ValueError('invalid local rank state')
            totals = rank_state['epoch_totals']
            if (not isinstance(totals, dict) or set(totals) != {'loss', 'accuracy', 'f1_score'} or
                    any(type(value) not in (int, float) for value in totals.values())):
                raise ValueError('invalid local epoch totals')
            statistics = rank_state.get('epoch_metric_statistics')
            if statistics is not None and (not isinstance(statistics, list) or len(statistics) != 7 or
                                           any(type(value) not in (int, float) for value in statistics)):
                raise ValueError('invalid local epoch metric statistics')
            if batch_in_epoch and statistics is None:
                raise ValueError('mid-epoch resume requires epoch metric statistics')
            if batch_in_epoch and self.config.recurrent_passes == 1 and rank_state['epoch_start_rng'] is None:
                raise ValueError('mid-epoch resume requires epoch start RNG')
            if rank_state.get('replay_configuration') != self._replay_descriptor(self.train_loader, self.sampler):
                raise ValueError("resume requires the same replay configuration")
            if rank_state.get('validation_replay') != validation_replay:
                raise ValueError("resume requires the same validation replay configuration")
            validation_generator = rank_state.get('validation_generator')
            if ((validation_generator is not None) !=
                    (self.val_loader is not None and self.val_loader.generator is not None) or
                    (validation_generator is not None and not isinstance(validation_generator, torch.Tensor))):
                raise ValueError("resume requires validation generator state")
        elif batch_in_epoch:
            raise ValueError('mid-epoch resume requires epoch metric statistics')
        elif (checkpoint.get('replay_configuration') != self._replay_descriptor(self.train_loader, self.sampler) or
              checkpoint.get('validation_replay') != validation_replay):
            raise ValueError("resume requires the same replay configuration")

        rng_states = []
        if rank_state is not None:
            rng_states.append(rank_state['rng'])
            if rank_state['epoch_start_rng'] is not None:
                rng_states.append(rank_state['epoch_start_rng'])
        elif 'rng_by_rank' in checkpoint:
            rng_by_rank = checkpoint['rng_by_rank']
            if not isinstance(rng_by_rank, list) or len(rng_by_rank) != world_size:
                raise ValueError('invalid rank RNG state count')
            rng_states.append(rng_by_rank[self.rank])
        for rng in rng_states:
            if (not isinstance(rng, dict) or
                    not isinstance(rng.get('python'), tuple) or
                    not isinstance(rng.get('numpy'), tuple) or
                    not isinstance(rng.get('torch'), torch.Tensor) or
                    any(key not in rng or (rng[key] is not None and not isinstance(rng[key], torch.Tensor))
                        for key in ('device', 'loader')) or
                    (rng.get('sampler_generator') is not None and
                     not isinstance(rng['sampler_generator'], torch.Tensor))):
                raise ValueError('invalid local RNG state')
        if self.config.recurrent_passes > 1:
            if rank_state is None:
                raise ValueError("recurrence resume requires per-rank state")
            if 'active_cohort' not in rank_state:
                raise ValueError("recurrence resume requires explicit active cohort state")
            rounds = self.batch_contract.rounds
            cursor = batch_in_epoch // rounds
            processed = rank_state.get('epoch_microbatches_processed')
            if (rank_state.get('loader_cursor') != batch_in_epoch or
                    rank_state.get('sampler_update_cursor') != cursor or
                    type(processed) is not int or processed < 0 or processed % rounds):
                raise ValueError("invalid recurrence cursors")
            state = rank_state.get('active_cohort')
            if state is not None:
                active_cohort = _Cohort.restore(state, self.batch_contract, self.rank)
                passes = active_cohort.completed_passes
                if type(passes) is not int or not 0 < passes < self.config.recurrent_passes:
                    raise ValueError("invalid active cohort completed_passes")
                quota = self.batch_contract.quota(self.rank)
                if cursor == 0 or active_cohort.occurrence_ordinals[0] != (cursor - 1) * quota:
                    raise ValueError("active cohort does not match sampler cursor")
                expected_processed = ((cursor - 1) * self.config.recurrent_passes + passes) * rounds
            else:
                expected_processed = cursor * self.config.recurrent_passes * rounds
            if processed != expected_processed:
                raise ValueError("active cohort and processed microbatches disagree")

        return checkpoint, rank_state, active_cohort
    
    def close(self):
        """Close training loop and cleanup resources."""
        if self.writer is not None:
            self.writer.close()
        if self._owns_process_group:
            dist.destroy_process_group()
