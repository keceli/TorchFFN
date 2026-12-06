"""
Segmentation metrics for evaluating FFN performance.

This module provides various metrics commonly used in EM connectomics,
including VI (Variation of Information), RAND, Dice, IoU, and object-wise statistics.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Union


def compute_dice_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> torch.Tensor:
    """
    Compute Dice score between prediction and target.
    
    Args:
        pred: Prediction tensor [B, 1, D, H, W] or [D, H, W]
        target: Target tensor [B, 1, D, H, W] or [D, H, W]
        threshold: Threshold for binarization
        smooth: Smoothing factor
        
    Returns:
        Dice score tensor
    """
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    # Flatten tensors
    pred_flat = pred_binary.view(pred_binary.size(0), -1) if pred_binary.dim() > 3 else pred_binary.flatten()
    target_flat = target.view(target.size(0), -1) if target.dim() > 3 else target.flatten()
    
    # Compute intersection and union
    intersection = (pred_flat * target_flat).sum(dim=-1)
    union = pred_flat.sum(dim=-1) + target_flat.sum(dim=-1)
    
    # Compute Dice score
    dice = (2.0 * intersection + smooth) / (union + smooth)
    
    return dice


def compute_iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> torch.Tensor:
    """
    Compute IoU (Intersection over Union) score.
    
    Args:
        pred: Prediction tensor [B, 1, D, H, W] or [D, H, W]
        target: Target tensor [B, 1, D, H, W] or [D, H, W]
        threshold: Threshold for binarization
        smooth: Smoothing factor
        
    Returns:
        IoU score tensor
    """
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    # Flatten tensors
    pred_flat = pred_binary.view(pred_binary.size(0), -1) if pred_binary.dim() > 3 else pred_binary.flatten()
    target_flat = target.view(target.size(0), -1) if target.dim() > 3 else target.flatten()
    
    # Compute intersection and union
    intersection = (pred_flat * target_flat).sum(dim=-1)
    union = pred_flat.sum(dim=-1) + target_flat.sum(dim=-1) - intersection
    
    # Compute IoU
    iou = (intersection + smooth) / (union + smooth)
    
    return iou


def compute_precision_recall(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute precision and recall.
    
    Args:
        pred: Prediction tensor [B, 1, D, H, W] or [D, H, W]
        target: Target tensor [B, 1, D, H, W] or [D, H, W]
        threshold: Threshold for binarization
        smooth: Smoothing factor
        
    Returns:
        Tuple of (precision, recall) tensors
    """
    # Binarize predictions
    pred_binary = (pred > threshold).float()
    
    # Flatten tensors
    pred_flat = pred_binary.view(pred_binary.size(0), -1) if pred_binary.dim() > 3 else pred_binary.flatten()
    target_flat = target.view(target.size(0), -1) if target.dim() > 3 else target.flatten()
    
    # Compute true positives, false positives, false negatives
    tp = (pred_flat * target_flat).sum(dim=-1)
    fp = (pred_flat * (1 - target_flat)).sum(dim=-1)
    fn = ((1 - pred_flat) * target_flat).sum(dim=-1)
    
    # Compute precision and recall
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    
    return precision, recall


def _label_contingency(
    pred_labels: torch.Tensor, target_labels: torch.Tensor, ignore_target_zero: bool,
    ignored_target_labels: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Count observed label pairs without allocating by label value or pair grid."""
    if pred_labels.shape != target_labels.shape:
        raise ValueError("prediction and target label shapes must match")
    if pred_labels.ndim > 3 and pred_labels.shape[0] != 1:
        raise ValueError("label metrics require one independent sample at a time")
    pred = pred_labels.detach().cpu().numpy().reshape(-1)
    target = target_labels.detach().cpu().numpy().reshape(-1)
    if not np.issubdtype(pred.dtype, np.integer) or not np.issubdtype(target.dtype, np.integer):
        raise ValueError("segmentation labels must be integers")
    ignored = (0,) + ignored_target_labels if ignore_target_zero else ignored_target_labels
    if ignored:
        keep = ~np.isin(target, ignored)
        pred, target = pred[keep], target[keep]
    _, pred_index = np.unique(pred, return_inverse=True)
    _, target_index = np.unique(target, return_inverse=True)
    pairs, counts = np.unique(
        np.stack((pred_index, target_index), axis=1), axis=0, return_counts=True
    )
    return (
        pairs[:, 0], pairs[:, 1], counts.astype(np.float64),
        np.bincount(pred_index), np.bincount(target_index),
    )


def compute_vi_score(
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
    *,
    ignore_target_zero: bool = True,
    ignored_target_labels: tuple[int, ...] = (),
) -> Tuple[float, float, float] | None:
    """Return (VI, split, merge) in nats, using natural logarithms.

    By default target label 0 is ignored; prediction label 0 remains a label.
    Split is H(prediction | target), merge is H(target | prediction).
    An empty evaluated domain is unavailable (None).
    """
    pred_index, target_index, counts, pred_sums, target_sums = _label_contingency(
        pred_labels, target_labels, ignore_target_zero, ignored_target_labels
    )
    n = counts.sum()
    if n == 0:
        return None
    probabilities = counts / n
    split = -np.sum(probabilities * np.log(counts / target_sums[target_index]))
    merge = -np.sum(probabilities * np.log(counts / pred_sums[pred_index]))
    return float(split + merge), float(split), float(merge)


def compute_adapted_rand_error(
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
    *,
    ignore_target_zero: bool = True,
    ignored_target_labels: tuple[int, ...] = (),
) -> float | None:
    """Return 1 - pairwise F1, excluding target label 0 by default.

    Pairs are distinct unordered voxels; prediction label 0 is a regular label.
    When neither clustering contains a positive pair, the error is zero.
    This distinct-pair convention differs from variants that include self-pairs.
    """
    _, _, counts, pred_sums, target_sums = _label_contingency(
        pred_labels, target_labels, ignore_target_zero, ignored_target_labels
    )
    if counts.sum() == 0:
        return None
    pred_counts = pred_sums.astype(np.float64)
    target_counts = target_sums.astype(np.float64)
    true_pairs = np.sum(counts * (counts - 1))
    pred_pairs = np.sum(pred_counts * (pred_counts - 1))
    target_pairs = np.sum(target_counts * (target_counts - 1))
    denominator = pred_pairs + target_pairs
    return float(1.0 - 2.0 * true_pairs / denominator) if denominator else 0.0


def compute_rand_score(
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
    *,
    ignore_target_zero: bool = True,
    ignored_target_labels: tuple[int, ...] = (),
) -> float | None:
    """Return Rand index (pair accuracy), not adapted Rand error.

    Target label 0 is ignored by default; prediction 0 is a regular label.
    One evaluated voxel has index 1; an empty domain is unavailable.
    """
    _, _, counts, pred_sums, target_sums = _label_contingency(
        pred_labels, target_labels, ignore_target_zero, ignored_target_labels
    )
    if counts.sum() == 0:
        return None
    pred_counts = pred_sums.astype(np.float64)
    target_counts = target_sums.astype(np.float64)
    true_pairs = np.sum(counts * (counts - 1))
    pred_pairs = np.sum(pred_counts * (pred_counts - 1))
    target_pairs = np.sum(target_counts * (target_counts - 1))
    n = counts.sum()
    total_pairs = n * (n - 1)
    return float(1.0 - (pred_pairs + target_pairs - 2 * true_pairs) / total_pairs) if total_pairs else 1.0


def compute_object_stats(
    pred_labels: torch.Tensor,
    target_labels: torch.Tensor,
    *, ignored_target_labels: tuple[int, ...] = (),
) -> Dict[str, float] | None:
    """
    Compute object-wise statistics.
    
    Args:
        pred_labels: Predicted labels [D, H, W]
        target_labels: Target labels [D, H, W]
        
    Returns:
        Dictionary of object statistics
    """
    # Convert to numpy
    pred_np = pred_labels.detach().cpu().numpy()
    target_np = target_labels.detach().cpu().numpy()
    if pred_np.shape != target_np.shape:
        raise ValueError("prediction and target label shapes must match")
    if pred_labels.ndim > 3 and pred_labels.shape[0] != 1:
        raise ValueError("object metrics require one independent sample at a time")
    if ignored_target_labels:
        keep = ~np.isin(target_np, ignored_target_labels)
        pred_np, target_np = pred_np[keep], target_np[keep]
    if target_np.size == 0:
        return None
    
    # Get unique labels
    pred_unique = np.unique(pred_np)
    target_unique = np.unique(target_np)
    
    # Remove background (0)
    pred_unique = pred_unique[pred_unique > 0]
    target_unique = target_unique[target_unique > 0]
    
    stats = {
        'num_pred_objects': len(pred_unique),
        'num_target_objects': len(target_unique),
        'num_objects': max(len(pred_unique), len(target_unique)),
    }
    
    if len(pred_unique) == 0 or len(target_unique) == 0:
        stats.update({
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0,
            'unmatched_prediction_count': len(pred_unique),
            'unmatched_target_count': len(target_unique),
        })
        return stats
    
    # Compute object-wise precision and recall
    # This is a simplified implementation
    # In practice, you'd use more sophisticated object matching
    
    # Count objects that have significant overlap
    threshold = 0.5  # IoU threshold for object matching
    
    matched_pred = set()
    matched_target = set()
    
    for p_label in pred_unique:
        for t_label in target_unique:
            if p_label in matched_pred or t_label in matched_target:
                continue
            
            # Compute IoU between objects
            pred_mask = (pred_np == p_label)
            target_mask = (target_np == t_label)
            
            intersection = np.sum(pred_mask & target_mask)
            union = np.sum(pred_mask | target_mask)
            
            if union > 0:
                iou = intersection / union
                if iou >= threshold:
                    matched_pred.add(p_label)
                    matched_target.add(t_label)
    
    # Compute statistics
    precision = len(matched_pred) / len(pred_unique) if len(pred_unique) > 0 else 0.0
    recall = len(matched_target) / len(target_unique) if len(target_unique) > 0 else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    unmatched_prediction_count = len(pred_unique) - len(matched_pred)
    unmatched_target_count = len(target_unique) - len(matched_target)
    
    stats.update({
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'unmatched_prediction_count': unmatched_prediction_count,
        'unmatched_target_count': unmatched_target_count,
    })
    
    return stats


class SegmentationMetrics:
    """
    Comprehensive segmentation metrics calculator.
    
    Means and standard deviations are over independent samples, not batches.
    Target label 0 is ignored by instance metrics; additional ignored target
    labels are also excluded from binary metrics when labels are supplied.
    """
    
    def __init__(self, threshold: float = 0.5, *, ignored_target_labels: tuple[int, ...] = ()):
        """
        Args:
            threshold: Threshold for binarizing predictions
        """
        self.threshold = threshold
        self.ignored_target_labels = ignored_target_labels
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        self.dice_scores = []
        self.iou_scores = []
        self.precision_scores = []
        self.recall_scores = []
        self.vi_scores = []
        self.vi_split_scores = []
        self.vi_merge_scores = []
        self.are_scores = []
        self.rand_scores = []
        self.object_stats = []
        self.label_samples = 0
        self.unavailable_label_samples = 0
        self.binary_samples = 0
        self.unavailable_binary_samples = 0
    
    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        pred_labels: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None
    ):
        """
        Update metrics with new predictions and targets.
        
        Args:
            pred: Prediction probabilities [B, 1, D, H, W] or [D, H, W]
            target: Target binary mask [B, 1, D, H, W] or [D, H, W]
            pred_labels: Predicted labels [D, H, W] (optional)
            target_labels: Target labels [D, H, W] (optional)
        """
        if (pred_labels is None) != (target_labels is None):
            raise ValueError("prediction and target labels must be provided together")
        if pred.shape != target.shape:
            raise ValueError("prediction and target shapes must match")
        if (pred_labels is not None and target_labels is not None and pred.ndim == 5
                and pred.shape[:2] == (1, 1) and target_labels.ndim == 3):
            pred_labels = pred_labels.unsqueeze(0).unsqueeze(0)
            target_labels = target_labels.unsqueeze(0).unsqueeze(0)
        if target_labels is not None and (pred_labels.shape != target_labels.shape or target_labels.shape != target.shape):
            raise ValueError("binary inputs and labels must have matching shapes")
        predictions = pred if pred.ndim > 3 else [pred]
        targets = target if target.ndim > 3 else [target]
        labels = target_labels if target_labels is not None and target_labels.ndim > 3 else [target_labels]
        if target_labels is None:
            labels = [None] * len(predictions)
        for prediction, truth, label in zip(predictions, targets, labels):
            self.binary_samples += 1
            if label is not None and self.ignored_target_labels:
                keep = torch.ones_like(label, dtype=torch.bool)
                for ignored in self.ignored_target_labels:
                    keep = keep & (label != ignored)
                prediction, truth = prediction[keep], truth[keep]
            if truth.numel() == 0:
                self.unavailable_binary_samples += 1
                continue
            self.dice_scores.append(compute_dice_score(prediction, truth, self.threshold).item())
            self.iou_scores.append(compute_iou_score(prediction, truth, self.threshold).item())
            precision, recall = compute_precision_recall(prediction, truth, self.threshold)
            self.precision_scores.append(precision.item())
            self.recall_scores.append(recall.item())
        
        # Compute advanced metrics if labels are provided
        if pred_labels is not None and target_labels is not None:
            pairs = zip(pred_labels, target_labels) if pred_labels.ndim > 3 else [(pred_labels, target_labels)]
            for prediction, truth in pairs:
                self.label_samples += 1
                vi = compute_vi_score(prediction, truth, ignored_target_labels=self.ignored_target_labels)
                if vi is None:
                    self.unavailable_label_samples += 1
                    continue
                total, split, merge = vi
                self.vi_scores.append(total)
                self.vi_split_scores.append(split)
                self.vi_merge_scores.append(merge)
                self.are_scores.append(compute_adapted_rand_error(
                    prediction, truth, ignored_target_labels=self.ignored_target_labels
                ))
                self.rand_scores.append(compute_rand_score(
                    prediction, truth, ignored_target_labels=self.ignored_target_labels
                ))
                self.object_stats.append(compute_object_stats(
                    prediction, truth, ignored_target_labels=self.ignored_target_labels
                ))

    def compute(self) -> Dict[str, float | None]:
        """
        Compute final metrics.
        
        Returns:
            Dictionary of computed metrics
        """
        metrics = {}
        if self.binary_samples:
            metrics['binary_sample_count'] = self.binary_samples
            metrics['unavailable_binary_sample_count'] = self.unavailable_binary_samples
        
        if self.dice_scores:
            metrics['dice_mean'] = np.mean(self.dice_scores)
            metrics['dice_std'] = np.std(self.dice_scores)
        
        if self.iou_scores:
            metrics['iou_mean'] = np.mean(self.iou_scores)
            metrics['iou_std'] = np.std(self.iou_scores)
        
        if self.precision_scores:
            metrics['precision_mean'] = np.mean(self.precision_scores)
            metrics['precision_std'] = np.std(self.precision_scores)
        
        if self.recall_scores:
            metrics['recall_mean'] = np.mean(self.recall_scores)
            metrics['recall_std'] = np.std(self.recall_scores)
        if self.binary_samples and not self.dice_scores:
            for name in ('dice', 'iou', 'precision', 'recall'):
                metrics[f'{name}_mean'] = None
                metrics[f'{name}_std'] = None
        
        if self.label_samples:
            metrics['label_sample_count'] = self.label_samples
            metrics['unavailable_label_sample_count'] = self.unavailable_label_samples
            for name, scores in (
                ('vi', self.vi_scores), ('vi_split', self.vi_split_scores),
                ('vi_merge', self.vi_merge_scores), ('are', self.are_scores),
                ('rand', self.rand_scores),
            ):
                metrics[f'{name}_mean'] = float(np.mean(scores)) if scores else None
                metrics[f'{name}_std'] = float(np.std(scores)) if scores else None
        
        if self.object_stats:
            # Aggregate object statistics
            all_precisions = [stats['precision'] for stats in self.object_stats]
            all_recalls = [stats['recall'] for stats in self.object_stats]
            all_f1_scores = [stats['f1_score'] for stats in self.object_stats]
            
            metrics['object_precision_mean'] = np.mean(all_precisions)
            metrics['object_recall_mean'] = np.mean(all_recalls)
            metrics['object_f1_mean'] = np.mean(all_f1_scores)
            
            metrics['object_precision_std'] = np.std(all_precisions)
            metrics['object_recall_std'] = np.std(all_recalls)
            metrics['object_f1_std'] = np.std(all_f1_scores)
            metrics['unmatched_prediction_count'] = sum(s['unmatched_prediction_count'] for s in self.object_stats)
            metrics['unmatched_target_count'] = sum(s['unmatched_target_count'] for s in self.object_stats)
        
        return metrics
