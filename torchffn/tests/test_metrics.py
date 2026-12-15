import pytest
import torch

from torchffn.metrics import compute_rand_score, compute_vi_score


@pytest.mark.parametrize(
    ("prediction", "target", "vi", "split", "merge", "rand"),
    [
        ([1, 1, 2, 2], [1, 1, 2, 2], 0.0, 0.0, 0.0, 1.0),
        ([0, 1, 1, 2], [0, 1, 2, 2], 1.0, 0.5, 0.5, 2 / 3),
        ([0, 0, 1, 1], [0, 1, 1, 1], 1.1887218755, 0.6887218755, 0.5, 0.5),
        ([1, 1, 1, 1], [1, 1, 2, 2], 1.0, 0.0, 1.0, 1 / 3),
        ([0, 0, 0, 0], [1, 1, 2, 2], 1.0, 0.0, 1.0, 1 / 3),
        ([0, 0], [0, 0], 0.0, 0.0, 0.0, 1.0),
        ([1], [1], 0.0, 0.0, 0.0, 1.0),
        ([], [], 0.0, 0.0, 0.0, 1.0),
    ],
)
def test_instance_metrics_compare_complete_partitions(
    prediction: list[int],
    target: list[int],
    vi: float,
    split: float,
    merge: float,
    rand: float,
) -> None:
    pred_labels = torch.tensor(prediction, dtype=torch.int64)
    target_labels = torch.tensor(target, dtype=torch.int64)
    assert compute_vi_score(pred_labels, target_labels) == pytest.approx(
        (vi, split, merge)
    )
    assert compute_rand_score(pred_labels, target_labels) == pytest.approx(rand)
