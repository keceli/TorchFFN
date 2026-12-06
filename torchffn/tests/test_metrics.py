import math

import pytest
import torch

from torchffn.metrics import (
    SegmentationMetrics,
    compute_adapted_rand_error,
    compute_object_stats,
    compute_rand_score,
    compute_vi_score,
)


@pytest.mark.parametrize(
    ("pred", "target", "are", "rand", "split", "merge"),
    [
        ([1, 1, 2, 2], [3, 3, 4, 4], 0.0, 1.0, 0.0, 0.0),
        ([1, 1, 2, 2], [3, 3, 3, 3], 0.5, 1 / 3, math.log(2), 0.0),
        ([1, 1, 1, 1], [3, 3, 4, 4], 0.5, 1 / 3, 0.0, math.log(2)),
        ([1, 2, 1, 2], [3, 3, 4, 4], 1.0, 1 / 3, math.log(2), math.log(2)),
        ([0, 0, 1, 1], [3, 3, 3, 3], 0.5, 1 / 3, math.log(2), 0.0),
        ([10**12, 10**12, 2, 2], [7, 7, 9, 9], 0.0, 1.0, 0.0, 0.0),
        ([1, 1, 1, 2], [3, 3, 4, 4], 3 / 5, 1 / 2,
         math.log(2) / 2, 3 * math.log(3) / 4 - math.log(2) / 2),
        ([1, 2], [3, 3], 1, 0, math.log(2), 0),
        ([1, 1], [3, 4], 1, 0, 0, math.log(2)),
    ],
)
def test_pair_metrics_and_vi_distinguish_splits_and_merges(
    pred: list[int], target: list[int], are: float, rand: float, split: float, merge: float
) -> None:
    prediction, ground_truth = torch.tensor(pred), torch.tensor(target)
    assert compute_adapted_rand_error(prediction, ground_truth) == pytest.approx(are)
    assert compute_rand_score(prediction, ground_truth) == pytest.approx(rand)
    assert compute_vi_score(prediction, ground_truth) == pytest.approx((split + merge, split, merge))


def test_ignored_target_background_does_not_change_metrics() -> None:
    pred = torch.tensor([1, 1, 2, 2, 999, 0])
    target = torch.tensor([3, 3, 3, 3, 0, 0])
    assert compute_adapted_rand_error(pred, target) == pytest.approx(0.5)
    assert compute_rand_score(pred, target) == pytest.approx(1 / 3)
    assert compute_vi_score(pred, target) == pytest.approx((math.log(2), math.log(2), 0))


def test_background_can_be_included_explicitly() -> None:
    pred = torch.tensor([1, 1, 1, 1])
    target = torch.tensor([3, 3, 0, 0])
    assert compute_adapted_rand_error(pred, target, ignore_target_zero=False) == pytest.approx(0.5)
    assert compute_vi_score(pred, target, ignore_target_zero=False) == pytest.approx(
        (math.log(2), 0, math.log(2))
    )


@pytest.mark.parametrize("pred,target", [([2], [1]), ([1, 2], [3, 4])])
def test_pair_metrics_handle_no_positive_pair_domains(
    pred: list[int], target: list[int]
) -> None:
    prediction = torch.tensor(pred, dtype=torch.int64)
    ground_truth = torch.tensor(target, dtype=torch.int64)
    assert compute_adapted_rand_error(prediction, ground_truth) == 0.0
    assert compute_rand_score(prediction, ground_truth) == 1.0
    assert compute_vi_score(prediction, ground_truth) == pytest.approx((0, 0, 0))


@pytest.mark.parametrize("pred,target", [([], []), ([2], [0]), ([2, 1], [255, 255])])
def test_empty_evaluated_domain_is_unavailable(pred: list[int], target: list[int]) -> None:
    prediction = torch.tensor(pred, dtype=torch.int64)
    truth = torch.tensor(target, dtype=torch.int64)
    for metric in (compute_adapted_rand_error, compute_rand_score, compute_vi_score):
        assert metric(prediction, truth, ignored_target_labels=(255,)) is None


def test_void_255_excludes_only_target_voxel() -> None:
    pred, target = torch.tensor([1, 1]), torch.tensor([3, 255])
    assert compute_adapted_rand_error(pred, target, ignored_target_labels=(255,)) == 0
    assert compute_vi_score(pred, target, ignored_target_labels=(255,)) == pytest.approx((0, 0, 0))
    assert compute_vi_score(pred, target) == pytest.approx((math.log(2), 0, math.log(2)))


def test_aggregation_keeps_independent_ids_and_distinct_metrics() -> None:
    pred = torch.tensor([1, 1, 1, 2, 1, 1, 1, 2]).reshape(2, 1, 1, 1, 4)
    target = torch.tensor([3, 3, 4, 4, 3, 3, 4, 4]).reshape(2, 1, 1, 1, 4)
    metrics = SegmentationMetrics()
    metrics.update(torch.ones_like(pred), torch.ones_like(target), pred, target)
    result = metrics.compute()
    assert result['label_sample_count'] == 2
    assert result['are_mean'] == pytest.approx(3 / 5)
    assert result['rand_mean'] == pytest.approx(1 / 2)
    assert result['vi_split_mean'] == pytest.approx(math.log(2) / 2)
    assert result['vi_merge_mean'] == pytest.approx(3 * math.log(3) / 4 - math.log(2) / 2)
    assert result['vi_mean'] == pytest.approx(3 * math.log(3) / 4)
    with pytest.raises(ValueError):
        compute_vi_score(pred, target)


def test_aggregation_marks_all_ignored_samples_unavailable() -> None:
    metric = SegmentationMetrics(ignored_target_labels=(255,))
    pred = torch.ones((1, 1, 1, 1, 2), dtype=torch.int64)
    target = torch.full_like(pred, 255)
    metric.update(pred, pred, pred, target)
    result = metric.compute()
    assert result['unavailable_label_sample_count'] == 1
    assert result['unavailable_binary_sample_count'] == 1
    assert result['dice_mean'] is None
    assert result['vi_mean'] is None
    assert result['are_mean'] is None
    assert result['rand_mean'] is None


def test_binary_aggregation_is_invariant_to_batch_partition() -> None:
    pred = torch.tensor([1., 0., 0.]).reshape(3, 1, 1, 1, 1)
    target = torch.ones_like(pred)
    whole, split = SegmentationMetrics(), SegmentationMetrics()
    whole.update(pred, target)
    split.update(pred[:2], target[:2])
    split.update(pred[2:], target[2:])
    assert split.compute()['dice_mean'] == pytest.approx(whole.compute()['dice_mean'])
    assert whole.compute()['dice_mean'] == pytest.approx(1 / 3, abs=1e-6)


@pytest.mark.parametrize(
    'pred,target,unmatched_pred,unmatched_target',
    [([1, 2], [3, 0], 1, 0), ([1, 0], [3, 4], 0, 1),
     ([1], [0], 1, 0), ([0], [3], 0, 1)],
)
def test_unmatched_objects_are_not_splits_or_merges(
    pred: list[int], target: list[int], unmatched_pred: int, unmatched_target: int,
) -> None:
    result = compute_object_stats(torch.tensor(pred), torch.tensor(target))
    assert result['unmatched_prediction_count'] == unmatched_pred
    assert result['unmatched_target_count'] == unmatched_target


def test_pair_metrics_reject_mismatched_shapes_and_noninteger_labels() -> None:
    for metric in (compute_adapted_rand_error, compute_vi_score, compute_rand_score):
        with pytest.raises(ValueError):
            metric(torch.tensor([1, 2]), torch.tensor([1]))
        with pytest.raises(ValueError):
            metric(torch.tensor([1.0]), torch.tensor([1]))
