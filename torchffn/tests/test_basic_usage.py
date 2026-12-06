import torch

from examples.basic_usage import (
    create_synthetic_volume,
    run_multi_seed_segmentation,
    run_single_seed_segmentation,
    setup_model_and_engine,
)


def test_example_segments_aligned_full_volume() -> None:
    torch.manual_seed(42)
    volume, labels = create_synthetic_volume()
    model, engine = setup_model_and_engine()
    engine.config.max_steps = 2
    depth, height, width = volume.shape
    seed = (depth // 2, height // 2, width // 2)
    assert volume.shape == labels.shape == (64, 64, 32)
    assert len(torch.unique(labels)) > 2
    with torch.no_grad():
        assert (
            model(torch.zeros(1, 3, *engine.config.fov_size)).shape[2:]
            == engine.config.center_crop_size
        )
    object_mask, _ = run_single_seed_segmentation(engine, volume, seed)
    result = run_multi_seed_segmentation(engine, volume, [seed])
    assert object_mask.shape == result.shape == volume.shape
    assert torch.equal(object_mask > 0, result > 0)
