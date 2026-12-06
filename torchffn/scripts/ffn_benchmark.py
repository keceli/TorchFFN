#!/usr/bin/env python3
"""
Benchmarking script for FFN models.

This script provides benchmarking capabilities for evaluating FFN model
performance on various metrics and datasets.
"""

import argparse
import hashlib
import time
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import numpy as np
import yaml

# Add torchffn to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from torchffn.models import FFN3D
from torchffn.inference import FloodFillEngine, FloodFillConfig
from torchffn.data import load_volume, SyntheticDataset
from torchffn.metrics import (
    compute_adapted_rand_error,
    compute_dice_score,
    compute_iou_score,
    compute_precision_recall,
    compute_rand_score,
    compute_vi_score,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Benchmark FFN model")
    
    # Required arguments
    parser.add_argument("--model", type=str, required=True,
                       help="Path to trained model checkpoint")
    
    # Data options
    parser.add_argument("--gt", type=str, default=None,
                       help="Path to ground truth volume")
    parser.add_argument("--pred", type=str, default=None,
                       help="Path to predicted volume")
    parser.add_argument("--raw", type=str, default=None, help="Raw volume identity for provenance")
    parser.add_argument("--raw-key", default="volume")
    parser.add_argument("--gt-key", default="volume", help="Ground-truth dataset key; FIB25 labels use stack")
    parser.add_argument("--pred-key", default="volume")
    parser.add_argument("--axes", default=None, help="Axes of supplied volumes, e.g. zyx")
    parser.add_argument("--region", default=None, help="Source region represented by the supplied volumes")
    parser.add_argument("--label-provenance", default=None)
    parser.add_argument("--prediction-provenance", default=None)
    parser.add_argument("--input-kind", choices=("binary", "instance"), default=None)
    parser.add_argument("--ignore-target-label", type=int, action="append", default=[])
    parser.add_argument("--synthetic", action="store_true",
                       help="Use synthetic data for benchmarking")
    parser.add_argument("--num-samples", type=int, default=100,
                       help="Number of synthetic samples")
    
    # Model options
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use for inference")
    
    # Benchmark options
    parser.add_argument("--metrics", type=str, nargs="+", 
                       default=["dice", "iou"],
                       help="Metrics: dice, iou, precision, recall, vi, rand, are")
    parser.add_argument("--threshold", type=float, default=0.5,
                       help="Threshold for binary metrics")
    parser.add_argument("--synthetic-scoring-batch-size", type=int, default=4,
                       help="Batch size for untimed synthetic patch scoring")
    
    # Performance options
    parser.add_argument("--warmup-runs", type=int, default=5,
                       help="Number of warmup runs")
    parser.add_argument("--benchmark-runs", type=int, default=10,
                       help="Number of benchmark runs")
    
    # Output options
    parser.add_argument("--output", type=str, default=None,
                       help="Output file for benchmark results")
    parser.add_argument("--verbose", action="store_true",
                       help="Verbose output")
    
    return parser.parse_args()


def load_model(model_path: str, device: str) -> FFN3D:
    """Load trained model from checkpoint."""
    print(f"Loading model from {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    config = checkpoint.get('config', {})
    model_config = config.get('model_config', config.get('model', {}))
    
    # Create model
    model = FFN3D(**model_config)
    with open(model_path, 'rb') as checkpoint_file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b''):
            digest.update(chunk)
    model.benchmark_provenance = {
        'path': str(Path(model_path).resolve()),
        'sha256': digest.hexdigest(),
        'step': checkpoint.get('global_step', checkpoint.get('step')),
        'epoch': checkpoint.get('epoch'),
        'effective_model_config': model.get_config(),
    }
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    return model


def synchronize_device(device: str | torch.device) -> None:
    device = torch.device(device)
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).synchronize(device)


def benchmark_model_forward(model: FFN3D, input_shape: tuple, device: str, 
                          warmup_runs: int, benchmark_runs: int) -> dict:
    """Benchmark model forward pass."""
    print("Benchmarking model forward pass...")
    if benchmark_runs <= 0 or warmup_runs < 0:
        raise ValueError("benchmark runs must be positive and warmup runs nonnegative")
    
    # Create dummy input
    dummy_input = torch.randn(1, model.input_channels, *input_shape, device=device)
    
    # Warmup runs
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model(dummy_input)
    
    # Benchmark runs
    synchronize_device(device)
    start_time = time.perf_counter()
    
    for _ in range(benchmark_runs):
        with torch.no_grad():
            _ = model(dummy_input)
    
    synchronize_device(device)
    end_time = time.perf_counter()
    
    avg_time = (end_time - start_time) / benchmark_runs
    throughput = 1.0 / avg_time
    
    return {
        'forward_batch_one_avg_time_ms': avg_time * 1000,
        'forward_batch_one_fovs_per_second': throughput,
        'input_shape': list(input_shape),
        'batch_size': 1,
        'warmup_runs': warmup_runs,
        'measured_runs': benchmark_runs,
        'processed_fovs': benchmark_runs,
        'timing_scope': 'synchronized model forward calls, excluding input creation and warmup',
    }


def benchmark_flood_fill(engine: FloodFillEngine, raw_volume: torch.Tensor, 
                        seeds: list, warmup_runs: int, benchmark_runs: int) -> dict:
    """Benchmark flood-fill inference."""
    print("Benchmarking flood-fill inference...")
    selected_seeds = seeds[:5]
    if not selected_seeds or benchmark_runs <= 0 or warmup_runs < 0:
        raise ValueError("flood-fill benchmark requires seeds, positive runs and nonnegative warmup")
    
    # Warmup runs
    for _ in range(warmup_runs):
        for seed in selected_seeds:
            with torch.no_grad():
                _, _ = engine.flood_fill_from_seed(raw_volume, seed)
    
    # Benchmark runs
    synchronize_device(engine.device)
    start_time = time.perf_counter()
    accepted_sizes = []
    for _ in range(benchmark_runs):
        for seed in selected_seeds:
            with torch.no_grad():
                mask, _ = engine.flood_fill_from_seed(raw_volume, seed)
                accepted_sizes.append(int(mask.sum().item()))
    
    synchronize_device(engine.device)
    end_time = time.perf_counter()
    
    avg_time = (end_time - start_time) / (benchmark_runs * len(selected_seeds))
    throughput = 1.0 / avg_time
    
    return {
        'independent_seed_avg_time_ms': avg_time * 1000,
        'independent_seed_flood_fills_per_second': throughput,
        'seed_count': len(selected_seeds),
        'seed_identities': [list(seed) for seed in selected_seeds],
        'warmup_runs': warmup_runs,
        'measured_runs': benchmark_runs,
        'measured_seed_calls': benchmark_runs * len(selected_seeds),
        'processed_fovs': None,
        'accepted_voxels': sum(accepted_sizes),
        'rejected_seeds': sum(size == 0 for size in accepted_sizes),
        'volume_shape': list(raw_volume.shape),
        'timing_scope': 'independent seed calls and accepted-mask counting, excluding warmup, with device synchronization',
    }


def compute_metrics(pred: torch.Tensor, target: torch.Tensor,
                   metrics: list, threshold: float, *, labels: bool = False,
                   ignored_target_labels: tuple[int, ...] = ()) -> dict:
    """Compute specified metrics."""
    results = {}
    
    label_metrics = {'vi', 'rand', 'are'} & set(metrics)
    if label_metrics and not labels:
        raise ValueError("vi, rand and are require instance label volumes, not probabilities")
    unknown = set(metrics) - {'dice', 'iou', 'precision', 'recall', 'vi', 'rand', 'are'}
    if unknown:
        raise ValueError(f"Unknown metrics: {sorted(unknown)}")
    if pred.shape != target.shape or pred.ndim != 5:
        raise ValueError("metrics require matching [batch, channel, depth, height, width] tensors")
    scores = {name: [] for name in ('dice', 'iou', 'precision', 'recall', 'vi', 'vi_split', 'vi_merge', 'rand', 'are')}
    for prediction, truth in zip(pred, target):
        keep = torch.ones_like(truth, dtype=torch.bool)
        for label in ignored_target_labels:
            keep = keep & (truth != label)
        binary_target = ((truth != 0) if labels else (truth > threshold))[keep].float()
        binary_pred = ((prediction != 0).float() if labels else prediction)[keep]
        if binary_target.numel():
            if 'dice' in metrics:
                scores['dice'].append(compute_dice_score(binary_pred, binary_target, threshold).item())
            if 'iou' in metrics:
                scores['iou'].append(compute_iou_score(binary_pred, binary_target, threshold).item())
            if 'precision' in metrics or 'recall' in metrics:
                precision, recall = compute_precision_recall(binary_pred, binary_target, threshold)
                scores['precision'].append(precision.item())
                scores['recall'].append(recall.item())
        if 'vi' in metrics:
            vi = compute_vi_score(prediction, truth, ignored_target_labels=ignored_target_labels)
            if vi is not None:
                for name, value in zip(('vi', 'vi_split', 'vi_merge'), vi):
                    scores[name].append(value)
        for name, function in (('rand', compute_rand_score), ('are', compute_adapted_rand_error)):
            if name in metrics:
                value = function(prediction, truth, ignored_target_labels=ignored_target_labels)
                if value is not None:
                    scores[name].append(value)
    for name in metrics:
        names = ('vi', 'vi_split', 'vi_merge') if name == 'vi' else (name,)
        for metric in names:
            values = scores[metric]
            if metric in ('vi', 'vi_split', 'vi_merge', 'rand', 'are'):
                results[metric] = float(np.mean(values)) if values else None
            else:
                results[f'{metric}_mean'] = float(np.mean(values)) if values else None
                results[f'{metric}_std'] = float(np.std(values)) if values else None
            results[f'{metric}_sample_count'] = len(values)
    return results


def benchmark_synthetic_data(model: FFN3D, device: str, num_samples: int, 
                           batch_size: int, metrics: list, threshold: float) -> dict:
    """Benchmark on synthetic data."""
    print(f"Creating synthetic dataset with {num_samples} samples...")
    if model.input_channels != 2:
        raise ValueError("synthetic dataset supplies two input channels")
    crop = model.center_crop_size
    crop = (crop, crop, crop) if isinstance(crop, int) else tuple(crop)
    
    # Create synthetic dataset
    dataset = SyntheticDataset(
        num_samples=num_samples,
        volume_size=(64, 64, 64),
        fov_size=(33, 33, 33),
        center_crop_size=crop,
        num_objects_range=(1, 3),
        object_size_range=(3.0, 8.0),
        noise_level=0.1,
        seed=42
    )
    
    # Create data loader
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    # Run inference
    all_predictions = []
    all_targets = []
    
    print("Running inference on synthetic data...")
    with torch.no_grad():
        for batch in dataloader:
            input_tensor = batch['input'].to(device)
            target = batch['target'].to(device)
            
            # Forward pass
            logits = model(input_tensor)
            probs = torch.sigmoid(logits)
            
            all_predictions.append(probs.cpu())
            all_targets.append(target.cpu())
    
    # Concatenate all predictions and targets
    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    
    # Compute metrics
    print("Computing metrics...")
    metrics_results = compute_metrics(predictions, targets, metrics, threshold)
    
    return metrics_results


def benchmark_real_data(gt_path: str, pred_path: str, device: str, metrics: list,
                        threshold: float, *, gt_key: str, pred_key: str,
                        input_kind: str | None, ignored_target_labels: tuple[int, ...]) -> dict:
    """Benchmark on real data."""
    print(f"Loading ground truth from {gt_path}")
    if input_kind not in ('binary', 'instance'):
        raise ValueError("real scoring requires explicit binary or instance input declaration")
    if input_kind != 'instance' and {'vi', 'rand', 'are'} & set(metrics):
        raise ValueError("instance metrics require an explicit instance declaration")
    gt_volume = load_volume(gt_path, key=gt_key, device=device)
    
    print(f"Loading predictions from {pred_path}")
    pred_volume = load_volume(pred_path, key=pred_key, device=device)
    
    # Ensure same shape
    if gt_volume.shape != pred_volume.shape:
        raise ValueError(f"Shape mismatch: GT {gt_volume.shape} vs Pred {pred_volume.shape}")
    if gt_volume.ndim != 3:
        raise ValueError("real scoring requires three-dimensional volumes")
    gt_array = gt_volume.detach().cpu().numpy()
    pred_array = pred_volume.detach().cpu().numpy()
    if input_kind == 'instance':
        if not np.issubdtype(gt_array.dtype, np.integer) or not np.issubdtype(pred_array.dtype, np.integer):
            raise ValueError("instance labels must have integer dtype")
    else:
        keep = ~np.isin(gt_array, ignored_target_labels)
        if not np.isin(gt_array[keep], (0, 1)).all() or not np.isin(pred_array[keep], (0, 1)).all():
            raise ValueError("binary inputs must contain only 0 and 1 outside ignored target labels")
    
    # Convert to batch format for metrics computation
    gt_batch = gt_volume.unsqueeze(0).unsqueeze(0)  # [1, 1, D, H, W]
    pred_batch = pred_volume.unsqueeze(0).unsqueeze(0)  # [1, 1, D, H, W]
    
    # Compute metrics
    print("Computing metrics...")
    metrics_results = compute_metrics(
        pred_batch, gt_batch, metrics, threshold, labels=input_kind == 'instance',
        ignored_target_labels=ignored_target_labels,
    )
    metrics_results['evaluated_volume_shape'] = list(gt_volume.shape)
    
    return metrics_results


def main():
    """Main benchmark function."""
    args = parse_args()
    
    # Set device
    device = args.device
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = "cpu"
    
    # Load model
    model = load_model(args.model, device)
    
    # Benchmark results
    results = {
        'checkpoint': model.benchmark_provenance,
        'device': device,
        'requested_metrics': args.metrics,
        'threshold': args.threshold,
        'paper_validation': {'available': False, 'reason': 'held-out validation provenance is unavailable'},
        'metric_conventions': {
            'aggregation': 'unweighted mean over independently evaluated samples',
            'vi_logarithm': 'natural',
            'vi_split': 'H(prediction|target)',
            'vi_merge': 'H(target|prediction)',
            'are': 'one minus pairwise F1 over distinct voxel pairs',
            'rand': 'accuracy over distinct voxel pairs',
            'instance_target_ignored_labels': [0, *args.ignore_target_label],
            'binary_target_ignored_labels': args.ignore_target_label,
            'prediction_zero': 'ordinary label for instance metrics; background for binary metrics',
            'empty_domain': 'unavailable',
            'empty_positive_pair_denominator': 'ARE 0 for a nonempty domain; Rand 1 for one voxel',
            'binary_smoothing': 1e-6,
        },
        'data': {
            'raw_path': args.raw, 'raw_key': args.raw_key,
            'target_path': args.gt, 'target_key': args.gt_key,
            'prediction_path': args.pred, 'prediction_key': args.pred_key,
            'axes': args.axes, 'region': args.region,
            'label_provenance': args.label_provenance,
            'prediction_provenance': args.prediction_provenance,
            'input_kind': args.input_kind,
        },
        'effective_inference_config': None,
    }
    
    # Benchmark model forward pass
    forward_results = benchmark_model_forward(
        model, (33, 33, 33), device, args.warmup_runs, args.benchmark_runs
    )
    results['forward_pass'] = forward_results
    
    # Benchmark flood-fill inference
    if args.synthetic and model.input_channels == 3:
        # Create synthetic volume for flood-fill benchmark
        raw_volume = torch.randn(64, 64, 64, device=device)
        seeds = [(32, 32, 32)]  # Center seed
        
        crop = model.center_crop_size
        crop = (crop, crop, crop) if isinstance(crop, int) else tuple(crop)
        config = FloodFillConfig(fov_size=(33, 33, 33), center_crop_size=crop)
        results['effective_inference_config'] = asdict(config)
        engine = FloodFillEngine(model, config, device)
        
        flood_fill_results = benchmark_flood_fill(
            engine, raw_volume, seeds, args.warmup_runs, args.benchmark_runs
        )
        results['flood_fill'] = flood_fill_results
    elif args.synthetic:
        print("Flood-fill benchmark unavailable: engine requires a three-channel model")
        results['flood_fill_unavailable'] = 'engine requires a three-channel model'
    
    # Benchmark metrics
    if args.synthetic and model.input_channels == 2:
        metrics_results = benchmark_synthetic_data(
            model, device, args.num_samples, args.synthetic_scoring_batch_size, args.metrics, args.threshold
        )
        results['data']['synthetic'] = {
            'sample_count': args.num_samples,
            'scoring_batch_size': args.synthetic_scoring_batch_size,
            'seed': 42,
            'volume_size': [64, 64, 64],
            'fov_size': [33, 33, 33],
            'center_crop_size': model.center_crop_size,
            'num_objects_range': [1, 3],
            'object_size_range': [3.0, 8.0],
            'noise_level': 0.1,
            'score_scope': 'target-conditioned patch diagnostics, not segmentation',
        }
    elif args.synthetic:
        print("Synthetic metrics unavailable: dataset supplies two input channels")
        metrics_results = {}
    elif args.gt and args.pred:
        metrics_results = benchmark_real_data(
            args.gt, args.pred, device, args.metrics, args.threshold,
            gt_key=args.gt_key, pred_key=args.pred_key, input_kind=args.input_kind,
            ignored_target_labels=tuple(args.ignore_target_label),
        )
        results['data']['sample_count'] = 1
        results['data']['prediction_source'] = 'externally supplied, not generated by this benchmark'
    else:
        print("No data provided for metrics benchmarking")
        metrics_results = {}
    
    results['metrics'] = metrics_results
    
    # Print results
    print("\n" + "="*50)
    print("BENCHMARK RESULTS")
    print("="*50)
    
    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print(f"Metrics: {args.metrics}")
    print(f"Threshold: {args.threshold}")
    
    print("\nForward Pass Performance:")
    print(f"  Batch-one average time: {forward_results['forward_batch_one_avg_time_ms']:.2f} ms")
    print(f"  Batch-one throughput: {forward_results['forward_batch_one_fovs_per_second']:.2f} FOVs/s")
    
    if 'flood_fill' in results:
        print("\nFlood-Fill Performance:")
        print(f"  Independent seed average: {results['flood_fill']['independent_seed_avg_time_ms']:.2f} ms")
        print(f"  Independent seed throughput: {results['flood_fill']['independent_seed_flood_fills_per_second']:.2f} seeds/s")
    
    if metrics_results:
        print("\nMetrics:")
        for metric, value in metrics_results.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
    
    # Save results
    if args.output:
        print(f"\nSaving results to {args.output}")
        with open(args.output, 'w') as f:
            yaml.safe_dump(results, f, default_flow_style=False)
    
    print("\nBenchmark completed!")


if __name__ == "__main__":
    main()
