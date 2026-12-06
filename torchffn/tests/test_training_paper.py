import os
import random
import runpy
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

import torchffn.training.loop as training_loop
from torchffn.data import FIB25Dataset, SyntheticDataset
from torchffn.scripts.ffn_train import create_model, load_config
from torchffn.training import TrainingConfig, TrainingLoop
from torchffn.training.batching import (
    BatchContract,
    CyclingDistributedSampler,
    UpdateBatchSampler,
)
from torchffn.training.loop import update_batch_pom, update_pom_logits
from torchffn.training.recurrence import (
    _Cohort,
    _replay_configuration,
    _sampler_groups_digest,
)


def assert_rng_equal(actual, expected) -> None:
    assert actual.keys() == expected.keys()
    assert actual["python"] == expected["python"]
    assert actual["numpy"][0] == expected["numpy"][0]
    np.testing.assert_array_equal(actual["numpy"][1], expected["numpy"][1])
    assert actual["numpy"][2:] == expected["numpy"][2:]
    for key in ("torch", "device", "loader", "sampler_generator"):
        if expected[key] is None:
            assert actual[key] is None
        else:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["sampler"] == expected["sampler"]
    assert actual["dataset"] == expected["dataset"]


def test_pom_adds_logits_to_center_crop() -> None:
    pom = torch.arange(125.0).reshape(1, 1, 5, 5, 5)
    logits = torch.full((1, 1, 3, 3, 3), 2.0)
    torch.testing.assert_close(
        update_pom_logits(pom, logits), pom[:, :, 1:4, 1:4, 1:4] + 2
    )
    with pytest.raises(ValueError):
        update_pom_logits(pom, torch.zeros(1, 1, 6, 5, 5))


def test_batch_pom_updates_only_selected_offsets() -> None:
    pom = torch.full((2, 1, 49, 49, 49), 4.0)
    logits = torch.ones(2, 1, 33, 33, 33)
    starts = torch.tensor([[0, 8, 16], [16, 8, 0]])
    result = update_batch_pom(pom, logits, starts)
    expected = torch.full_like(pom, 4.0)
    expected[0, :, 0:33, 8:41, 16:49] = 1
    expected[1, :, 16:49, 8:41, 0:33] = 1
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(pom, torch.full_like(pom, 4.0))
    with pytest.raises(ValueError):
        update_batch_pom(pom, logits, torch.tensor([[17, 0, 0], [0, 0, 0]]))


@pytest.mark.parametrize("key", ["image", "input"])
def test_recurrent_batches_use_updated_logits_for_soft_target_loss(
    tmp_path: Path, key: str
) -> None:
    model = nn.Conv3d(2, 1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.weight[0, 1, 0, 0, 0] = 1.0
        model.bias.fill_(0.5)
    pom = torch.full((1, 1, 3, 3, 3), 1.0)
    target = torch.full((1, 1, 3, 3, 3), 0.95)
    data = torch.zeros(1, 1 if key == "image" else 2, 3, 3, 3)
    if key == "input":
        data[:, 1] = torch.sigmoid(pom[:, 0])
    batch = {key: data, "pom_logits": pom, "target": target}
    loop = TrainingLoop(
        model,
        DataLoader([]),
        config=TrainingConfig({}, device="cpu", use_amp=False, save_dir=str(tmp_path)),
    )
    try:
        result, actual_target, loss = loop._forward_batch(batch)
        torch.testing.assert_close(result, 1.5 + torch.sigmoid(pom))
        torch.testing.assert_close(actual_target, target)
        torch.testing.assert_close(
            loss, nn.functional.binary_cross_entropy_with_logits(result, target)
        )
    finally:
        loop.close()


def test_recurrent_image_and_pom_are_centered_and_target_follows_output(
    tmp_path: Path,
) -> None:
    conv = nn.Conv3d(2, 1, 1, bias=False)
    with torch.no_grad():
        conv.weight[0, 0, 0, 0, 0] = 2
        conv.weight[0, 1, 0, 0, 0] = -1
    model = nn.Sequential(conv, nn.AvgPool3d(3))
    image = torch.arange(125.0).reshape(1, 1, 5, 5, 5) / 200
    pom_logits = image * 2 - 1
    target = image * 0.8 + 0.05
    loop = TrainingLoop(
        model,
        DataLoader([]),
        config=TrainingConfig(
            {}, device="cpu", use_amp=False, fov_size=3, save_dir=str(tmp_path)
        ),
    )
    try:
        logits, aligned_target, loss = loop._forward_batch(
            {
                "image": image,
                "pom_logits": pom_logits,
                "target": target,
                "starts": torch.tensor([[0, 0, 0]]),
            }
        )
        image_center = image[:, :, 1:4, 1:4, 1:4]
        pom_center = pom_logits[:, :, 1:4, 1:4, 1:4]
        expected = pom_logits[:, :, 2:3, 2:3, 2:3] + (
            2 * image_center - torch.sigmoid(pom_center)
        ).mean(dim=(2, 3, 4), keepdim=True)
        torch.testing.assert_close(logits, expected)
        torch.testing.assert_close(aligned_target, target[:, :, 2:3, 2:3, 2:3])
        torch.testing.assert_close(
            loss,
            nn.functional.binary_cross_entropy_with_logits(
                expected, target[:, :, 2:3, 2:3, 2:3]
            ),
        )
    finally:
        loop.close()


@pytest.mark.parametrize("amp_init_scale", [None, 1024.0])
def test_amp_scaler_uses_configured_initial_scale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    amp_init_scale: float | None,
) -> None:
    calls = []

    class FakeScaler:
        def __init__(self, device: str, *, init_scale: float, enabled: bool) -> None:
            calls.append((device, init_scale, enabled))

    monkeypatch.setattr(training_loop.torch.amp, "GradScaler", FakeScaler)
    overrides = {} if amp_init_scale is None else {"amp_init_scale": amp_init_scale}
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader([0]),
        config=TrainingConfig(
            {}, device="cpu", use_amp=True, save_dir=str(tmp_path), **overrides
        ),
    )
    try:
        expected_scale = 65536.0 if amp_init_scale is None else amp_init_scale
        assert calls == [("cpu", expected_scale, False)]
    finally:
        loop.close()


@pytest.mark.parametrize("use_amp", [False, True])
def test_training_clips_each_gradient_element_not_global_norm(
    tmp_path: Path, use_amp: bool
) -> None:
    model = nn.Conv3d(4, 1, 1, bias=False)
    nn.init.zeros_(model.weight)
    batch = {
        "input": torch.tensor([[[[4.0]]], [[[-4.0]]], [[[4.0]]], [[[-4.0]]]]),
        "target": torch.ones(1, 1, 1, 1),
    }
    loop = TrainingLoop(
        model,
        DataLoader([batch], batch_size=1),
        config=TrainingConfig(
            {},
            device="cpu",
            use_amp=use_amp,
            optimizer="sgd",
            learning_rate=1,
            num_epochs=1,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.train()
        torch.testing.assert_close(
            model.weight.flatten(), torch.tensor([0.7, -0.7, 0.7, -0.7])
        )
        assert model.weight.norm().item() > 1
    finally:
        loop.close()


@pytest.mark.parametrize(
    "rank_source,world_source",
    [
        ("PALS_RANKID", "PALS_NRANKS"),
        ("PMIX_RANK", "PBS_NODEFILE"),
    ],
)
def test_pals_environment_is_mapped_before_gloo_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank_source: str,
    world_source: str,
) -> None:
    for name in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "PALS_RANKID",
        "PMIX_RANK",
        "PALS_LOCAL_RANKID",
        "PALS_NRANKS",
        "PALS_LOCAL_SIZE",
        "PBS_NODEFILE",
    ):
        monkeypatch.delenv(name, raising=False)
    nodefile = tmp_path / "nodes"
    nodefile.write_text("node-a\nnode-a\nnode-b\nnode-b\n")
    monkeypatch.setenv("PBS_NODEFILE", str(nodefile))
    monkeypatch.setenv(rank_source, "3")
    monkeypatch.setenv("PALS_LOCAL_RANKID", "1")
    monkeypatch.setenv("PALS_LOCAL_SIZE", "2")
    world_size = 6 if world_source == "PALS_NRANKS" else 4
    if world_source == "PALS_NRANKS":
        monkeypatch.setenv("PALS_NRANKS", "6")
    dataset = [
        {"input": torch.zeros(2, 1, 1, 1), "target": torch.zeros(1, 1, 1, 1)}
    ] * 8
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=3)
    loader = DataLoader(dataset, sampler=sampler)
    observed = {}

    def fake_init(*, backend: str) -> None:
        observed.update(
            {
                name: os.environ[name]
                for name in (
                    "RANK",
                    "LOCAL_RANK",
                    "WORLD_SIZE",
                    "MASTER_ADDR",
                    "MASTER_PORT",
                )
            }
        )
        observed["backend"] = backend

    monkeypatch.setattr(training_loop.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(training_loop.dist, "init_process_group", fake_init)
    monkeypatch.setattr(training_loop.dist, "get_rank", lambda: 3)
    monkeypatch.setattr(training_loop.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(
        training_loop, "DistributedDataParallel", lambda model, device_ids: model
    )
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        loader,
        config=TrainingConfig(
            {}, distributed=True, device="cpu", use_amp=False, save_dir=str(tmp_path)
        ),
    )
    try:
        assert observed == {
            "RANK": "3",
            "LOCAL_RANK": "1",
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "node-a",
            "MASTER_PORT": "29500",
            "backend": "gloo",
        }
    finally:
        loop.close()


@pytest.mark.parametrize("device_count,expected_index", [(1, 0), (12, 11)])
def test_distributed_xpu_uses_visible_device_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_count: int,
    expected_index: int,
) -> None:
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "PBS_NODEFILE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "PALS_RANKID": "11",
        "PALS_LOCAL_RANKID": "11",
        "PALS_NRANKS": "12",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "29500")
    samples = [0] * 12
    loader = DataLoader(
        samples, sampler=DistributedSampler(samples, num_replicas=12, rank=11)
    )
    model = nn.Conv3d(2, 1, 1)
    selected = []
    placed = []
    ddp_devices = []
    backends = []
    monkeypatch.setattr(torch.xpu, "device_count", lambda: device_count)
    monkeypatch.setattr(torch.xpu, "set_device", selected.append)
    monkeypatch.setattr(model, "to", lambda device: placed.append(device) or model)
    monkeypatch.setattr(training_loop.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        training_loop.dist,
        "init_process_group",
        lambda *, backend: backends.append(backend),
    )
    monkeypatch.setattr(training_loop.dist, "get_rank", lambda: 11)
    monkeypatch.setattr(training_loop.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(
        training_loop,
        "DistributedDataParallel",
        lambda module, device_ids: ddp_devices.append(device_ids) or module,
    )
    monkeypatch.setattr(TrainingLoop, "_setup_training", lambda self: None)
    monkeypatch.setattr(
        TrainingLoop, "_setup_logging", lambda self: setattr(self, "writer", None)
    )

    loop = TrainingLoop(
        model,
        loader,
        config=TrainingConfig(
            {}, distributed=True, device="xpu", use_amp=False, save_dir=str(tmp_path)
        ),
    )
    try:
        expected = torch.device("xpu", expected_index)
        assert selected == [expected]
        assert placed == [expected]
        assert ddp_devices == [[expected_index]]
        assert backends == ["xccl"]
    finally:
        loop.close()


@pytest.mark.parametrize("device_count,expected_index", [(1, 0), (12, 11)])
def test_xccl_probe_allocates_on_selected_visible_device(
    monkeypatch: pytest.MonkeyPatch,
    device_count: int,
    expected_index: int,
) -> None:
    probe = runpy.run_path(
        str(Path(__file__).parents[2] / "scripts" / "probes" / "ffn_xccl_smoke.py")
    )
    for name, value in {
        "PALS_RANKID": "11",
        "PALS_LOCAL_RANKID": "11",
        "PALS_NRANKS": "12",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "29500")
    selected = []
    allocated = []

    class FakeTensor:
        def item(self) -> float:
            return 78.0

    def make_tensor(values: list[float], *, device: torch.device) -> FakeTensor:
        assert values == [12.0]
        allocated.append(device)
        return FakeTensor()

    monkeypatch.setattr(torch.xpu, "device_count", lambda: device_count)
    monkeypatch.setattr(torch.xpu, "set_device", selected.append)
    monkeypatch.setattr(torch.xpu, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "tensor", make_tensor)
    monkeypatch.setattr(training_loop.dist, "init_process_group", lambda **kwargs: None)
    monkeypatch.setattr(training_loop.dist, "all_reduce", lambda value, op: None)
    monkeypatch.setattr(training_loop.dist, "destroy_process_group", lambda: None)

    probe["main"]()
    expected = torch.device("xpu", expected_index)
    assert selected == [expected]
    assert allocated == [expected]


def test_distributed_training_rejects_unsharded_loader_before_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("PBS_NODEFILE", raising=False)
    monkeypatch.setattr(training_loop.dist, "is_initialized", lambda: False)

    def fail_init(*args, **kwargs):
        pytest.fail("process group initialized before sampler validation")

    monkeypatch.setattr(training_loop.dist, "init_process_group", fail_init)
    with pytest.raises(ValueError, match="DistributedSampler"):
        TrainingLoop(
            nn.Conv3d(2, 1, 1),
            DataLoader([0]),
            config=TrainingConfig(
                {}, distributed=True, device="cpu", save_dir=str(tmp_path)
            ),
        )


def test_distributed_checkpoint_loads_into_unwrapped_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeDDP(nn.Module):
        def __init__(self, module: nn.Module, device_ids: list[int] | None) -> None:
            super().__init__()
            self.module = module

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.module(inputs)

    def forbidden_all_gather(*args, **kwargs) -> None:
        pytest.fail("checkpoint gathered rank states")

    monkeypatch.setattr(training_loop.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(training_loop.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(training_loop.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(training_loop.dist, "gather_object", forbidden_all_gather)
    monkeypatch.setattr(training_loop.dist, "all_gather_object", forbidden_all_gather)
    monkeypatch.setattr(
        training_loop.dist, "broadcast_object_list", lambda values, src: None
    )
    monkeypatch.setattr(training_loop.dist, "all_reduce", lambda value, op: None)
    monkeypatch.setattr(training_loop, "DistributedDataParallel", FakeDDP)
    samples = [{"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}] * 2
    sampler = DistributedSampler(samples, num_replicas=1, rank=0)
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples, sampler=sampler),
        config=TrainingConfig(
            {},
            distributed=True,
            device="cpu",
            use_amp=False,
            num_epochs=1,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.train()
        expected = loop.model.module.weight.detach().clone()
        assert sampler.epoch == 0
    finally:
        loop.close()
    checkpoint = torch.load(
        tmp_path / "final_checkpoint.pth", map_location="cpu", weights_only=False
    )
    assert "state_by_rank" not in checkpoint
    assert checkpoint["rank_state_format"] == "sidecar_v1"
    assert checkpoint["rank_state_world_size"] == 1
    assert len(checkpoint["rank_state_files"]) == 1
    sidecar = torch.load(
        tmp_path / checkpoint["rank_state_files"][0],
        map_location="cpu",
        weights_only=False,
    )
    assert sidecar["generation"] == checkpoint["rank_state_generation"]
    assert sidecar["rank_state"]["loader_cursor"] == 0
    best = torch.load(
        tmp_path / "best_model.pth", map_location="cpu", weights_only=False
    )
    assert best["rank_state_generation"] != checkpoint["rank_state_generation"]
    assert best["rank_state_files"][0].startswith("best_model.rank00000.")
    best_sidecar = torch.load(
        tmp_path / best["rank_state_files"][0], weights_only=False
    )
    assert best_sidecar["generation"] == best["rank_state_generation"]
    assert best["best_loss"] == checkpoint["best_loss"]
    unwrapped = nn.Conv3d(2, 1, 1)
    unwrapped.load_state_dict(checkpoint["model_state_dict"])
    torch.testing.assert_close(unwrapped.weight, expected)
    resumed = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples, sampler=sampler),
        config=TrainingConfig(
            {},
            distributed=True,
            device="cpu",
            use_amp=False,
            num_epochs=2,
            save_dir=str(tmp_path),
            resume_from=str(tmp_path / "final_checkpoint.pth"),
        ),
    )
    try:
        torch.testing.assert_close(resumed.model.module.weight, expected)
        assert resumed.start_epoch == 1
        assert resumed.global_step == 2
    finally:
        resumed.close()


def test_nonzero_checkpoint_rank_writes_only_local_sidecar_and_never_serializes_main(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = [{"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}]
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples),
        config=TrainingConfig({}, device="cpu", use_amp=False, save_dir=str(tmp_path)),
    )
    loop.config.distributed = True
    loop.rank = 1
    generation = "a" * 32
    collectives: list[str] = []
    saved: list[dict] = []
    save = torch.save

    def broadcast(values: list, src: int) -> None:
        assert src == 0
        collectives.append("broadcast")
        if len(collectives) == 1:
            values[0] = [
                {
                    "name": "final_checkpoint.pth",
                    "rank_state_format": "sidecar_v1",
                    "rank_state_generation": generation,
                    "rank_state_world_size": 2,
                    "rank_state_files": [
                        f"final_checkpoint.rank{rank:05d}.{generation}.pth"
                        for rank in range(2)
                    ],
                }
            ]

    def reduce(value: torch.Tensor, op: object) -> None:
        assert value.item() == 0
        collectives.append("reduce")

    def save_local(payload: dict, stream: object) -> None:
        saved.append(payload)
        save(payload, stream)

    def forbidden(*args, **kwargs) -> None:
        pytest.fail(
            "nonzero checkpoint rank gathered peer states or serialized shared state"
        )

    monkeypatch.setattr(training_loop.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(training_loop.dist, "gather_object", forbidden)
    monkeypatch.setattr(training_loop.dist, "all_gather_object", forbidden)
    monkeypatch.setattr(training_loop.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(training_loop.dist, "all_reduce", reduce)
    monkeypatch.setattr(loop.model, "state_dict", forbidden)
    monkeypatch.setattr(loop.optimizer, "state_dict", forbidden)
    monkeypatch.setattr(torch, "save", save_local)
    try:
        loop._save_checkpoint(0, 0.5, is_final=True)
        assert collectives == ["broadcast", "reduce", "broadcast"]
        assert len(saved) == 1
        assert saved[0]["rank"] == 1 and saved[0]["world_size"] == 2
        assert saved[0]["generation"] == generation
        assert saved[0]["rank_state"]["loader_cursor"] == 0
        assert (
            "model_state_dict" not in saved[0]
            and "optimizer_state_dict" not in saved[0]
        )
        assert [path.name for path in tmp_path.glob("*.pth")] == [
            f"final_checkpoint.rank00001.{generation}.pth"
        ]
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        loop.close()


def test_replay_groups_digest_hashes_bytes_and_distinguishes_content_and_boundaries() -> (
    None
):
    class ByteOnlyGroup(np.ndarray):
        def tolist(self) -> list:
            pytest.fail("replay digest materialized Python indices")

        def __repr__(self) -> str:
            pytest.fail("replay digest materialized an array representation")

    groups = (
        np.array([1, 2, 3], dtype=np.int64).view(ByteOnlyGroup),
        np.array([4, 5], dtype=np.int64).view(ByteOnlyGroup),
    )
    digest = _sampler_groups_digest(groups)
    assert digest == _sampler_groups_digest(tuple(group.copy() for group in groups))
    assert digest != _sampler_groups_digest(groups[::-1])
    assert digest != _sampler_groups_digest((groups[0].astype(np.int32), groups[1]))
    assert digest != _sampler_groups_digest((groups[0].reshape(1, 3), groups[1]))
    assert digest != _sampler_groups_digest((np.array([1, 2]), np.array([3, 4, 5])))
    assert _sampler_groups_digest(None) is None
    dataset = [0] * 5
    sampler = DistributedSampler(dataset, num_replicas=1, rank=0)
    sampler.groups = groups
    loader = DataLoader(dataset, sampler=sampler)
    assert _replay_configuration(loader, sampler)["sampler"]["groups"] == digest
    groups[0][1] = 7
    assert _replay_configuration(loader, sampler)["sampler"]["groups"] != digest


@pytest.mark.parametrize(
    "change",
    [
        "format",
        "missing_format",
        "world_size",
        "boolean_world_size",
        "generation",
        "missing_files",
        "file_count",
        "duplicate",
        "traversal",
        "absolute",
        "backslash",
        "file_generation",
        "unordered",
        "inline",
        "sidecar_generation",
        "sidecar_rank",
        "sidecar_world_size",
        "sidecar_format",
        "sidecar_version",
        "sidecar_state",
    ],
)
def test_sidecar_manifest_rejects_incompatibility_before_mutable_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    samples = [{"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}]
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples),
        config=TrainingConfig({}, device="cpu", use_amp=False, save_dir=str(tmp_path)),
    )
    try:
        loop._save_checkpoint(0, 0.5, is_final=True)
        path = tmp_path / "final_checkpoint.pth"
        checkpoint = torch.load(path, weights_only=False)
        state = checkpoint.pop("state_by_rank")[0]
        generation = "b" * 32
        files = [
            f"final_checkpoint.rank{rank:05d}.{generation}.pth" for rank in range(2)
        ]
        checkpoint.update(
            rank_state_format="sidecar_v1",
            rank_state_generation=generation,
            rank_state_world_size=2,
            rank_state_files=files.copy(),
        )
        sidecar = {
            "format": "sidecar_v1",
            "version": 1,
            "generation": generation,
            "rank": 1,
            "world_size": 2,
            "rank_state": state,
        }
        if change == "format":
            checkpoint["rank_state_format"] = "unknown"
        elif change == "missing_format":
            del checkpoint["rank_state_format"]
        elif change == "world_size":
            checkpoint["rank_state_world_size"] = 3
        elif change == "boolean_world_size":
            checkpoint["rank_state_world_size"] = True
        elif change == "generation":
            checkpoint["rank_state_generation"] = "../bad"
        elif change == "missing_files":
            del checkpoint["rank_state_files"]
        elif change == "file_count":
            checkpoint["rank_state_files"] = files[:1]
        elif change == "duplicate":
            checkpoint["rank_state_files"] = [files[0], files[0]]
        elif change == "traversal":
            checkpoint["rank_state_files"][0] = "../" + files[0]
        elif change == "absolute":
            checkpoint["rank_state_files"][0] = "/" + files[0]
        elif change == "backslash":
            checkpoint["rank_state_files"][0] = "directory\\" + files[0]
        elif change == "file_generation":
            checkpoint["rank_state_files"][0] = files[0].replace(generation, "c" * 32)
        elif change == "unordered":
            checkpoint["rank_state_files"].reverse()
        elif change == "inline":
            checkpoint["state_by_rank"] = [state, state]
        elif change == "sidecar_generation":
            sidecar["generation"] = "c" * 32
        elif change == "sidecar_rank":
            sidecar["rank"] = 0
        elif change == "sidecar_world_size":
            sidecar["world_size"] = 3
        elif change == "sidecar_format":
            sidecar["format"] = "unknown"
        elif change == "sidecar_version":
            sidecar["version"] = True
        elif change == "sidecar_state":
            sidecar["rank_state"] = None
        torch.save(checkpoint, path)
        torch.save(sidecar, tmp_path / files[1])
        loop.config.distributed = True
        loop.rank = 1
        monkeypatch.setattr(training_loop.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(training_loop.dist, "all_reduce", lambda value, op: None)

        def forbidden_restore(*args: object, **kwargs: object) -> None:
            pytest.fail("mutable state restored before sidecar validation")

        monkeypatch.setattr(loop.model, "load_state_dict", forbidden_restore)
        monkeypatch.setattr(loop.optimizer, "load_state_dict", forbidden_restore)
        monkeypatch.setattr(loop, "_restore_rng", forbidden_restore)
        with pytest.raises(
            RuntimeError, match="checkpoint read or validation failed"
        ) as caught:
            loop._load_checkpoint(str(path))
        assert isinstance(caught.value.__cause__, ValueError)
        assert "rank state" in str(caught.value.__cause__)
    finally:
        loop.close()


@pytest.mark.parametrize("state_format", ["sidecar", "legacy_inline", "legacy_rng"])
def test_resume_opens_only_main_and_local_sidecar_and_restores_local_rng(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state_format: str,
) -> None:
    samples = [{"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}]
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples),
        config=TrainingConfig({}, device="cpu", use_amp=False, save_dir=str(tmp_path)),
    )
    try:
        loop._save_checkpoint(0, 0.5, is_final=True)
        path = tmp_path / "final_checkpoint.pth"
        checkpoint = torch.load(path, weights_only=False)
        state = checkpoint.pop("state_by_rank")[0]
        torch.manual_seed(91)
        local_state = deepcopy(state)
        local_state["rng"] = loop._capture_rng()
        for key in ("sampler_generator", "sampler", "dataset"):
            local_state["rng"].pop(key)
        local_state["epoch_totals"]["loss"] = 7.0
        expected_rng = torch.rand(4)
        generation = "d" * 32
        files = [
            f"final_checkpoint.rank{rank:05d}.{generation}.pth" for rank in range(2)
        ]
        if state_format == "sidecar":
            checkpoint.update(
                rank_state_format="sidecar_v1",
                rank_state_generation=generation,
                rank_state_world_size=2,
                rank_state_files=files,
            )
            torch.save(
                {
                    "format": "sidecar_v1",
                    "version": 1,
                    "generation": generation,
                    "rank": 1,
                    "world_size": 2,
                    "rank_state": local_state,
                },
                tmp_path / files[1],
            )
        elif state_format == "legacy_inline":
            checkpoint["state_by_rank"] = [state, local_state]
        else:
            checkpoint["rng_by_rank"] = [state["rng"], local_state["rng"]]
        torch.save(checkpoint, path)
        loop.config.distributed = True
        loop.rank = 1
        monkeypatch.setattr(training_loop.dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(training_loop.dist, "all_reduce", lambda value, op: None)
        monkeypatch.setattr(
            training_loop.dist, "broadcast_object_list", lambda values, src: None
        )
        load = torch.load
        opened: list[Path] = []

        def load_local(filename: str | Path | BinaryIO, **kwargs: object) -> dict:
            opened_path = (
                Path(filename)
                if isinstance(filename, (str, Path))
                else Path(filename.name)
            )
            assert opened_path in (
                path,
                tmp_path / files[1],
            ), "resume opened a peer sidecar"
            opened.append(opened_path)
            return load(filename, **kwargs)

        monkeypatch.setattr(torch, "load", load_local)
        loop._load_checkpoint(str(path))
        assert opened == (
            [path, tmp_path / files[1]] if state_format == "sidecar" else [path]
        )
        torch.testing.assert_close(torch.rand(4), expected_rng, rtol=0, atol=0)
        if state_format != "legacy_rng":
            assert loop.epoch_totals["loss"] == 7.0
    finally:
        loop.close()


@pytest.mark.parametrize("state_format", ["inline", "sidecar", "legacy_rng"])
@pytest.mark.parametrize(
    "key,change",
    [
        (key, change)
        for key in ("python", "numpy", "torch", "device", "loader")
        for change in ("missing", "wrong_type")
    ]
    + [("sampler_generator", "wrong_type")],
)
def test_invalid_local_rng_is_rejected_before_mutable_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    state_format: str,
    key: str,
    change: str,
) -> None:
    samples = [{"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}] * 2
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples, generator=torch.Generator()),
        config=TrainingConfig(
            {}, device="cpu", use_amp=True, scheduler="step", save_dir=str(tmp_path)
        ),
    )
    try:
        loop._save_checkpoint(0, 0.5, is_final=True)
        path = tmp_path / "final_checkpoint.pth"
        checkpoint = torch.load(path, weights_only=False)
        state = checkpoint["state_by_rank"][0]
        if change == "missing":
            del state["rng"][key]
        else:
            state["rng"][key] = "invalid"
        if state_format == "legacy_rng":
            checkpoint["rng_by_rank"] = [state["rng"]]
            del checkpoint["state_by_rank"]
        elif state_format == "sidecar":
            generation = "a" * 32
            filename = f"final_checkpoint.rank00000.{generation}.pth"
            checkpoint.update(
                rank_state_format="sidecar_v1",
                rank_state_generation=generation,
                rank_state_world_size=1,
                rank_state_files=[filename],
            )
            del checkpoint["state_by_rank"]
            torch.save(
                {
                    "format": "sidecar_v1",
                    "version": 1,
                    "generation": generation,
                    "rank": 0,
                    "world_size": 1,
                    "rank_state": state,
                },
                tmp_path / filename,
            )
        torch.save(checkpoint, path)
        before_rng = deepcopy(loop._capture_rng())
        before_training = (
            loop.start_epoch,
            loop.global_step,
            loop.batch_in_epoch,
            loop.epoch_microbatches_processed,
            deepcopy(loop.epoch_totals),
            loop.epoch_start_rng,
        )

        def forbidden_restore(*args, **kwargs):
            pytest.fail("mutable state restored before RNG validation")

        for component in (loop.model, loop.optimizer, loop.scheduler, loop.scaler):
            monkeypatch.setattr(component, "load_state_dict", forbidden_restore)
        monkeypatch.setattr(loop, "_restore_rng", forbidden_restore)
        with pytest.raises(ValueError):
            loop._load_checkpoint(str(path))
        assert (
            loop.start_epoch,
            loop.global_step,
            loop.batch_in_epoch,
            loop.epoch_microbatches_processed,
            loop.epoch_totals,
            loop.epoch_start_rng,
        ) == before_training
        assert_rng_equal(loop._capture_rng(), before_rng)
    finally:
        loop.close()


@pytest.mark.parametrize(
    "change",
    [
        "totals_type",
        "totals_missing",
        "totals_extra",
        "totals_value",
        "epoch_rng_none",
        "epoch_rng_type",
        "epoch_rng_missing_key",
        "epoch_rng_wrong_key_type",
    ],
)
@pytest.mark.parametrize("sidecar", [False, True])
def test_invalid_replay_state_is_rejected_before_mutable_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    sidecar: bool,
) -> None:
    samples = [{"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}] * 2
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples, generator=torch.Generator()),
        config=TrainingConfig(
            {}, device="cpu", use_amp=True, scheduler="step", save_dir=str(tmp_path)
        ),
    )
    try:
        loop.batch_in_epoch = 1
        loop.epoch_start_rng = loop._capture_rng()
        loop._save_checkpoint(0, 0.5, is_final=True)
        path = tmp_path / "final_checkpoint.pth"
        checkpoint = torch.load(path, weights_only=False)
        state = checkpoint["state_by_rank"][0]
        if change == "totals_type":
            state["epoch_totals"] = []
        elif change == "totals_missing":
            del state["epoch_totals"]["loss"]
        elif change == "totals_extra":
            state["epoch_totals"]["extra"] = 1.0
        elif change == "totals_value":
            state["epoch_totals"]["loss"] = "invalid"
        elif change == "epoch_rng_none":
            state["epoch_start_rng"] = None
        elif change == "epoch_rng_type":
            state["epoch_start_rng"] = []
        elif change == "epoch_rng_missing_key":
            del state["epoch_start_rng"]["loader"]
        else:
            state["epoch_start_rng"]["torch"] = "invalid"
        if sidecar:
            generation = "a" * 32
            filename = f"final_checkpoint.rank00000.{generation}.pth"
            checkpoint.update(
                rank_state_format="sidecar_v1",
                rank_state_generation=generation,
                rank_state_world_size=1,
                rank_state_files=[filename],
            )
            del checkpoint["state_by_rank"]
            torch.save(
                {
                    "format": "sidecar_v1",
                    "version": 1,
                    "generation": generation,
                    "rank": 0,
                    "world_size": 1,
                    "rank_state": state,
                },
                tmp_path / filename,
            )
        torch.save(checkpoint, path)
        before_rng = deepcopy(loop._capture_rng())
        before_training = (
            loop.start_epoch,
            loop.global_step,
            loop.batch_in_epoch,
            loop.epoch_microbatches_processed,
            deepcopy(loop.epoch_totals),
        )
        before_epoch_rng = deepcopy(loop.epoch_start_rng)

        def forbidden_restore(*args, **kwargs):
            pytest.fail("mutable state restored before replay validation")

        for component in (loop.model, loop.optimizer, loop.scheduler, loop.scaler):
            monkeypatch.setattr(component, "load_state_dict", forbidden_restore)
        monkeypatch.setattr(loop, "_restore_rng", forbidden_restore)
        with pytest.raises(ValueError):
            loop._load_checkpoint(str(path))
        assert (
            loop.start_epoch,
            loop.global_step,
            loop.batch_in_epoch,
            loop.epoch_microbatches_processed,
            loop.epoch_totals,
        ) == before_training
        assert_rng_equal(loop._capture_rng(), before_rng)
        assert_rng_equal(loop.epoch_start_rng, before_epoch_rng)
    finally:
        loop.close()


def test_checkpoint_generations_remain_readable_and_best_loss_ties_replace_best(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    samples = [{"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}]
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(samples),
        config=TrainingConfig({}, device="cpu", use_amp=False, save_dir=str(tmp_path)),
    )
    loop.config.distributed = True
    monkeypatch.setattr(training_loop.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        training_loop.dist, "broadcast_object_list", lambda values, src: None
    )
    monkeypatch.setattr(training_loop.dist, "all_reduce", lambda value, op: None)
    try:
        loop._save_checkpoint(0, 0.5, is_final=True)
        first = torch.load(tmp_path / "final_checkpoint.pth", weights_only=False)
        best = torch.load(tmp_path / "best_model.pth", weights_only=False)
        loop._save_checkpoint(1, 0.6, is_final=True)
        worse = torch.load(tmp_path / "final_checkpoint.pth", weights_only=False)
        unchanged_best = torch.load(tmp_path / "best_model.pth", weights_only=False)
        assert worse["best_loss"] == 0.5
        assert unchanged_best["rank_state_generation"] == best["rank_state_generation"]
        loop._save_checkpoint(2, 0.5, is_final=True)
        tied_best = torch.load(tmp_path / "best_model.pth", weights_only=False)
        assert tied_best["rank_state_generation"] != best["rank_state_generation"]
        assert tied_best["epoch"] == 2 and tied_best["best_loss"] == 0.5
        for checkpoint in (first, best, worse, tied_best):
            sidecar = torch.load(
                tmp_path / checkpoint["rank_state_files"][0], weights_only=False
            )
            assert sidecar["generation"] == checkpoint["rank_state_generation"]
    finally:
        loop.close()


def _distributed_checkpoint_failure_worker(rank: int, root: str, failure: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=(Path(root) / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        samples = [
            {"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}
        ] * 2
        loader = DataLoader(
            samples, sampler=DistributedSampler(samples, rank=rank, num_replicas=2)
        )
        loop = TrainingLoop(
            nn.Conv3d(2, 1, 1),
            loader,
            config=TrainingConfig(
                {}, distributed=True, device="cpu", use_amp=False, save_dir=root
            ),
        )
        try:
            loop._save_checkpoint(0, 0.5, is_final=True)
            original = (Path(root) / "final_checkpoint.pth").read_bytes()
            original_best = (Path(root) / "best_model.pth").read_bytes()
            save = torch.save

            def fail_save(payload: dict, stream: object) -> None:
                if (failure == "sidecar" and rank == 1 and "rank_state" in payload) or (
                    failure == "publication"
                    and rank == 0
                    and "model_state_dict" in payload
                ):
                    raise OSError("injected checkpoint write failure")
                save(payload, stream)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(torch, "save", fail_save)
                with pytest.raises(
                    RuntimeError, match="sidecar write failed|publication failed"
                ):
                    loop._save_checkpoint(1, 0.4, is_final=True)
            torch.distributed.barrier()
            assert (Path(root) / "final_checkpoint.pth").read_bytes() == original
            assert (Path(root) / "best_model.pth").read_bytes() == original_best
            assert not list(Path(root).glob("*.tmp"))
        finally:
            loop.close()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("failure", ["sidecar", "publication"])
def test_distributed_checkpoint_write_failure_reaches_all_ranks_without_main_publication(
    tmp_path: Path,
    failure: str,
) -> None:
    torch.multiprocessing.spawn(
        _distributed_checkpoint_failure_worker, args=(str(tmp_path), failure), nprocs=2
    )


def _distributed_resume_rejection_worker(rank: int, root: str, failure: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=(Path(root) / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        samples = [
            {"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}
        ] * 2
        loader = DataLoader(
            samples, sampler=DistributedSampler(samples, rank=rank, num_replicas=2)
        )
        loop = TrainingLoop(
            nn.Conv3d(2, 1, 1),
            loader,
            config=TrainingConfig(
                {},
                distributed=True,
                device="cpu",
                use_amp=False,
                scheduler="step",
                save_dir=root,
            ),
        )
        try:
            path = Path(root) / "final_checkpoint.pth"
            loop._save_checkpoint(0, 0.5, is_final=True)
            mismatch = failure in ("sidecar_generations", "inline_generations")
            if mismatch:
                if rank == 0:
                    (Path(root) / "first.pth").write_bytes(path.read_bytes())
                torch.distributed.barrier()
                with torch.no_grad():
                    for parameter in loop.model.parameters():
                        parameter.fill_(0.75)
                loop._save_checkpoint(0, 0.5, is_final=True)
                if rank == 0:
                    (Path(root) / "second.pth").write_bytes(path.read_bytes())
                    if failure == "inline_generations":
                        for name in ("first.pth", "second.pth"):
                            snapshot = Path(root) / name
                            checkpoint = torch.load(snapshot, weights_only=False)
                            checkpoint["state_by_rank"] = [
                                torch.load(Path(root) / filename, weights_only=False)[
                                    "rank_state"
                                ]
                                for filename in checkpoint["rank_state_files"]
                            ]
                            for key in list(checkpoint):
                                if key.startswith("rank_state_"):
                                    del checkpoint[key]
                            torch.save(checkpoint, snapshot)
                torch.distributed.barrier()
                path = Path(root) / ("first.pth" if rank == 0 else "second.pth")
            elif rank == 1:
                checkpoint = torch.load(path, weights_only=False)
                local_path = Path(root) / checkpoint["rank_state_files"][rank]
                if failure == "missing_sidecar":
                    local_path.unlink()
                elif failure == "unreadable_sidecar":
                    local_path.write_bytes(b"invalid checkpoint")
                elif failure == "invalid_sidecar":
                    sidecar = torch.load(local_path, weights_only=False)
                    sidecar["generation"] = "invalid"
                    torch.save(sidecar, local_path)
                elif failure == "invalid_local_state":
                    sidecar = torch.load(local_path, weights_only=False)
                    del sidecar["rank_state"]["rng"]
                    torch.save(sidecar, local_path)
                elif failure == "missing_main":
                    path = Path(root) / "missing.pth"
                elif failure == "unreadable_main":
                    path = Path(root) / "unreadable.pth"
                    path.write_bytes(b"invalid checkpoint")
            torch.distributed.barrier()
            before_rng = torch.get_rng_state().clone()

            def forbidden_restore(*args: object, **kwargs: object) -> None:
                pytest.fail("mutable state restored before collective resume rejection")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(loop.model.module, "load_state_dict", forbidden_restore)
                patch.setattr(loop.optimizer, "load_state_dict", forbidden_restore)
                patch.setattr(loop.scheduler, "load_state_dict", forbidden_restore)
                patch.setattr(loop, "_restore_rng", forbidden_restore)
                expected = (
                    "checkpoint publication identity mismatch across ranks; "
                    "mutable state was not restored"
                    if mismatch
                    else "checkpoint read or validation failed on at least one rank; "
                    "mutable state was not restored"
                )
                with pytest.raises(RuntimeError) as caught:
                    loop._load_checkpoint(str(path))
                assert str(caught.value) == expected
                if mismatch or rank == 0:
                    assert caught.value.__cause__ is None
                elif failure in ("missing_sidecar", "missing_main"):
                    assert isinstance(caught.value.__cause__, FileNotFoundError)
                elif failure in ("invalid_sidecar", "invalid_local_state"):
                    assert isinstance(caught.value.__cause__, ValueError)
                    assert "rank state" in str(caught.value.__cause__)
                else:
                    assert caught.value.__cause__ is not None
            torch.testing.assert_close(
                torch.get_rng_state(), before_rng, rtol=0, atol=0
            )
            reached = torch.tensor(1)
            torch.distributed.all_reduce(reached)
            assert reached.item() == 2
        finally:
            loop.close()
    finally:
        torch.distributed.destroy_process_group()


def _run_distributed_resume_rejection(root: Path, failure: str) -> None:
    context = torch.multiprocessing.spawn(
        _distributed_resume_rejection_worker,
        args=(str(root), failure),
        nprocs=2,
        join=False,
    )
    try:
        for _ in range(2):
            if context.join(timeout=60):
                return
        pytest.fail(
            "distributed resume workers did not finish within the bounded joins"
        )
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


@pytest.mark.parametrize(
    "failure",
    [
        "missing_sidecar",
        "unreadable_sidecar",
        "invalid_sidecar",
        "invalid_local_state",
        "missing_main",
        "unreadable_main",
    ],
)
def test_two_rank_resume_read_or_validation_failure_rejects_before_mutable_restore(
    tmp_path: Path,
    failure: str,
) -> None:
    _run_distributed_resume_rejection(tmp_path, failure)


@pytest.mark.parametrize("failure", ["sidecar_generations", "inline_generations"])
def test_two_rank_resume_different_valid_publications_reject_before_mutable_restore(
    tmp_path: Path,
    failure: str,
) -> None:
    _run_distributed_resume_rejection(tmp_path, failure)


@pytest.mark.parametrize("count,world_size,rank", [(7, 2, 0), (7, 2, 1), (2, 4, 3)])
def test_cycling_sampler_preserves_tensor_permutation_order_without_tolist(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    world_size: int,
    rank: int,
) -> None:
    sampler = CyclingDistributedSampler(
        range(count), rank=rank, contract=BatchContract(8, 1, world_size), seed=19
    )
    expected_by_epoch = []
    for epoch in (0, 1):
        permutation = torch.randperm(
            count, generator=torch.Generator().manual_seed(19 + epoch)
        )
        positions = list(range(rank, count, world_size)) or [rank % count]
        expected_by_epoch.append(
            [
                int(permutation[positions[index % len(positions)]])
                for index in range(len(sampler))
            ]
        )

    def forbidden_tolist(self) -> list:
        pytest.fail("cycling sampler materialized a full Python index list")

    monkeypatch.setattr(torch.Tensor, "tolist", forbidden_tolist)
    for epoch, expected in enumerate(expected_by_epoch):
        sampler.set_epoch(epoch)
        assert list(sampler) == expected
        assert list(sampler) == expected


class RandomizedDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 5

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        value = (
            index + random.random() + float(np.random.random()) + torch.rand(()).item()
        )
        return {
            "input": torch.full((2, 1, 1, 1), value),
            "target": torch.full((1, 1, 1, 1), 0.95),
        }


@pytest.mark.parametrize("cut", [3, 5])
def test_resume_matches_uninterrupted_shuffled_training(
    tmp_path: Path, cut: int
) -> None:
    def make_loader() -> DataLoader:
        return DataLoader(
            RandomizedDataset(),
            batch_size=1,
            shuffle=True,
            generator=torch.Generator().manual_seed(71),
            num_workers=0,
        )

    def make_model() -> nn.Module:
        model = nn.Sequential(
            nn.Conv3d(2, 4, 1), nn.Dropout(p=0.25), nn.Conv3d(4, 1, 1)
        )
        for parameter in model.parameters():
            nn.init.constant_(parameter, 0.1)
        return model

    common = {"device": "cpu", "use_amp": False, "num_epochs": 2, "scheduler": "step"}
    continuous = TrainingLoop(
        make_model(),
        make_loader(),
        config=TrainingConfig(
            {}, **common, steps=7, save_dir=str(tmp_path / "continuous")
        ),
    )
    try:
        continuous.train()
        expected_parameters = [
            parameter.detach().clone() for parameter in continuous.model.parameters()
        ]
        expected_rng = (random.random(), float(np.random.random()), torch.rand(4))
        expected_lr = continuous.optimizer.param_groups[0]["lr"]
    finally:
        continuous.close()

    interrupted = TrainingLoop(
        make_model(),
        make_loader(),
        config=TrainingConfig(
            {}, **common, steps=cut, save_dir=str(tmp_path / "interrupted")
        ),
    )
    try:
        interrupted.train()
        assert interrupted.global_step == cut
    finally:
        interrupted.close()

    resumed = TrainingLoop(
        make_model(),
        make_loader(),
        config=TrainingConfig(
            {},
            **common,
            steps=7,
            save_dir=str(tmp_path / "resumed"),
            resume_from=str(tmp_path / "interrupted" / "final_checkpoint.pth"),
        ),
    )
    try:
        assert resumed.start_epoch == (1 if cut == 5 else 0)
        resumed.train()
        assert resumed.global_step == 7
        for actual, expected in zip(resumed.model.parameters(), expected_parameters):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert resumed.optimizer.param_groups[0]["lr"] == expected_lr
        assert random.random() == expected_rng[0]
        assert float(np.random.random()) == expected_rng[1]
        torch.testing.assert_close(torch.rand(4), expected_rng[2], rtol=0, atol=0)
    finally:
        resumed.close()


@pytest.mark.parametrize("cut", [1, 5])
def test_persistent_worker_resume_is_rejected_before_restoring_state(
    tmp_path: Path, cut: int
) -> None:
    loader = DataLoader(
        RandomizedDataset(),
        batch_size=1,
        num_workers=1,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(71),
    )
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        loader,
        config=TrainingConfig(
            {},
            device="cpu",
            use_amp=False,
            scheduler="step",
            num_epochs=2,
            steps=cut,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.train()
        with torch.no_grad():
            loop.model.weight.add_(1)
        loop.optimizer.param_groups[0]["lr"] = 0.5
        loop.scheduler.step()
        before_model = deepcopy(loop.model.state_dict())
        before_optimizer = deepcopy(loop.optimizer.state_dict())
        before_scheduler = deepcopy(loop.scheduler.state_dict())
        before_rng = loop._capture_rng()
        with pytest.raises(ValueError, match="non-persistent"):
            loop._load_checkpoint(str(tmp_path / "final_checkpoint.pth"))
        for key, value in before_model.items():
            torch.testing.assert_close(
                loop.model.state_dict()[key], value, rtol=0, atol=0
            )
        assert (
            loop.optimizer.state_dict()["param_groups"]
            == before_optimizer["param_groups"]
        )
        assert loop.scheduler.state_dict() == before_scheduler
        assert_rng_equal(loop._capture_rng(), before_rng)
    finally:
        loop.close()


@pytest.mark.parametrize("cut", [1, 5])
@pytest.mark.parametrize(
    "change,value",
    [
        ("optimizer", "sgd"),
        ("learning_rate", 0.01),
        ("weight_decay", 0.1),
        ("scheduler", "cosine"),
        ("use_amp", True),
        ("amp_init_scale", 1024.0),
        ("loss_config", {"type": "dice"}),
        ("gradient_clip_value", 0.2),
        ("seed", 13),
    ],
)
def test_trajectory_mismatch_rejected_before_restoring_state(
    tmp_path: Path,
    cut: int,
    change: str,
    value: str | float | bool | dict[str, str],
) -> None:
    loader = DataLoader(
        RandomizedDataset(), batch_size=1, generator=torch.Generator().manual_seed(71)
    )
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        loader,
        config=TrainingConfig(
            {},
            device="cpu",
            use_amp=False,
            scheduler="step",
            num_epochs=2,
            steps=cut,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.train()
        with torch.no_grad():
            loop.model.weight.add_(1)
        loop.optimizer.param_groups[0]["lr"] = 0.5
        loop.scheduler.step()
        before_model = deepcopy(loop.model.state_dict())
        before_optimizer = deepcopy(loop.optimizer.state_dict())
        before_scheduler = deepcopy(loop.scheduler.state_dict())
        before_rng = loop._capture_rng()
        setattr(loop.config, change, value)
        with pytest.raises(ValueError, match="trajectory"):
            loop._load_checkpoint(str(tmp_path / "final_checkpoint.pth"))
        for key, tensor in before_model.items():
            torch.testing.assert_close(
                loop.model.state_dict()[key], tensor, rtol=0, atol=0
            )
        assert (
            loop.optimizer.state_dict()["param_groups"]
            == before_optimizer["param_groups"]
        )
        assert loop.scheduler.state_dict() == before_scheduler
        assert_rng_equal(loop._capture_rng(), before_rng)
    finally:
        loop.close()


@pytest.mark.parametrize("cut", [1, 5])
def test_replay_configuration_mismatch_rejected_at_update_or_epoch_boundary(
    tmp_path: Path, cut: int
) -> None:
    loader = DataLoader(
        RandomizedDataset(), batch_size=1, generator=torch.Generator().manual_seed(71)
    )
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        loader,
        config=TrainingConfig(
            {},
            device="cpu",
            use_amp=False,
            num_epochs=2,
            steps=cut,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.train()
        path = tmp_path / "final_checkpoint.pth"
        loop.train_loader = DataLoader(
            RandomizedDataset(),
            batch_size=1,
            generator=torch.Generator().manual_seed(72),
        )
        with pytest.raises(ValueError, match="replay configuration"):
            loop._load_checkpoint(str(path))
    finally:
        loop.close()


def test_synthetic_dataset_change_rejected_at_epoch_boundary(tmp_path: Path) -> None:
    dataset = SyntheticDataset(
        num_samples=2,
        volume_size=(3, 3, 3),
        fov_size=(3, 3, 3),
        center_crop_size=(3, 3, 3),
        noise_level=0.1,
    )
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        DataLoader(dataset),
        config=TrainingConfig(
            {},
            device="cpu",
            use_amp=False,
            num_epochs=2,
            steps=2,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.train()
        dataset.noise_level = 0.2
        with pytest.raises(ValueError, match="replay configuration"):
            loop._load_checkpoint(str(tmp_path / "final_checkpoint.pth"))
    finally:
        loop.close()


def test_epoch_boundary_resume_restores_validation_generator(tmp_path: Path) -> None:
    def make_loop(
        directory: str, steps: int, resume: str | None = None
    ) -> TrainingLoop:
        loader = DataLoader(
            RandomizedDataset(),
            batch_size=1,
            generator=torch.Generator().manual_seed(71),
        )
        validation = DataLoader(
            RandomizedDataset(),
            batch_size=2,
            generator=torch.Generator().manual_seed(72),
        )
        model = nn.Conv3d(2, 1, 1)
        nn.init.constant_(model.weight, 0.1)
        nn.init.zeros_(model.bias)
        return TrainingLoop(
            model,
            loader,
            validation,
            TrainingConfig(
                {},
                device="cpu",
                use_amp=False,
                num_epochs=2,
                val_interval=1,
                steps=steps,
                save_dir=str(tmp_path / directory),
                resume_from=resume,
            ),
        )

    continuous = make_loop("continuous", 10)
    try:
        continuous.train()
        expected = continuous.val_loader.generator.get_state().clone()
        expected_metrics = continuous.val_metrics.copy()
    finally:
        continuous.close()
    interrupted = make_loop("interrupted", 5)
    try:
        interrupted.train()
    finally:
        interrupted.close()
    resumed = make_loop(
        "resumed", 10, str(tmp_path / "interrupted" / "final_checkpoint.pth")
    )
    try:
        resumed.train()
        torch.testing.assert_close(
            resumed.val_loader.generator.get_state(), expected, rtol=0, atol=0
        )
        assert resumed.val_metrics == pytest.approx(expected_metrics)
    finally:
        resumed.close()


def test_direct_batch_cpu_step_changes_parameters_and_checkpoint_resumes(
    tmp_path: Path,
) -> None:
    batch = {"input": torch.ones(2, 3, 3, 3), "target": torch.full((1, 3, 3, 3), 0.95)}
    loader = DataLoader(
        [batch], batch_size=1, generator=torch.Generator().manual_seed(12)
    )
    model = nn.Conv3d(2, 1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    before = model.weight.detach().clone()
    config = TrainingConfig(
        {},
        device="cpu",
        use_amp=False,
        num_epochs=1,
        scheduler="step",
        save_dir=str(tmp_path),
    )
    loop = TrainingLoop(model, loader, config=config)
    try:
        loop.train()
        assert loop.global_step == 1
        assert not torch.equal(before, model.weight)
        expected_rng = torch.rand(4)
        expected_lr = loop.optimizer.param_groups[0]["lr"]
    finally:
        loop.close()
    resume = TrainingConfig(
        {},
        device="cpu",
        use_amp=False,
        num_epochs=2,
        scheduler="step",
        save_dir=str(tmp_path),
        resume_from=str(tmp_path / "final_checkpoint.pth"),
    )
    restored = TrainingLoop(nn.Conv3d(2, 1, 1), loader, config=resume)
    try:
        torch.testing.assert_close(restored.model.weight, model.weight)
        torch.testing.assert_close(torch.rand(4), expected_rng)
        assert restored.global_step == 1
        assert restored.start_epoch == 1
        assert restored.optimizer.param_groups[0]["lr"] == expected_lr
    finally:
        restored.close()


def test_paper_config_constructs_full_fov_baseline() -> None:
    config = load_config(str(Path(__file__).parents[1] / "configs" / "ffn_paper.yaml"))
    model = create_model(config, "baseline")
    assert model.get_config()["input_channels"] == 2
    assert model.get_config()["block_channels"] == [32]
    assert len(model.blocks) == 11
    assert model.center_crop_size == 33


def _distributed_accumulation_worker(rank: int, root: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=(Path(root) / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        samples = [
            {
                "input": torch.tensor([8.0, (index + 1) / 10]).reshape(2, 1, 1, 1),
                "target": torch.ones(1, 1, 1, 1),
            }
            for index in range(7)
        ]
        contract = BatchContract(7, 2, 2)
        sampler = CyclingDistributedSampler(
            samples, rank=rank, contract=contract, seed=19
        )
        loader = DataLoader(
            samples, batch_sampler=UpdateBatchSampler(sampler, contract)
        )
        model = nn.Conv3d(2, 1, 1, bias=False)
        nn.init.zeros_(model.weight)
        loop = TrainingLoop(
            model,
            loader,
            config=TrainingConfig(
                {},
                distributed=True,
                device="cpu",
                use_amp=False,
                optimizer="sgd",
                learning_rate=1,
                gradient_clip_value=0.3,
                num_epochs=1,
                save_dir=root,
            ),
        )
        try:
            loop.train()
            torch.testing.assert_close(model.weight.flatten(), torch.tensor([0.3, 0.2]))
            assert loop.global_step == 1
        finally:
            loop.close()
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_accumulation_matches_global_sample_mean_and_clips_once(
    tmp_path: Path,
) -> None:
    torch.multiprocessing.spawn(
        _distributed_accumulation_worker, args=(str(tmp_path),), nprocs=2
    )


@pytest.mark.parametrize("recurrent_passes", [1, 2])
def test_skipped_scaled_step_never_advances_or_writes_partial_checkpoint(
    tmp_path: Path, recurrent_passes: int
) -> None:
    class SkippingScaler:
        def __init__(self) -> None:
            self.current_scale = 8.0

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
            return None

        def get_scale(self) -> float:
            return self.current_scale

        def step(self, optimizer: torch.optim.Optimizer) -> None:
            return None

        def update(self) -> None:
            self.current_scale /= 2

    sample = {"input": torch.ones(2, 1, 1, 1), "target": torch.ones(1, 1, 1, 1)}
    contract = BatchContract(3, 2, 1)
    dataset = RetainedDataset(3) if recurrent_passes > 1 else [sample] * 3
    sampler = CyclingDistributedSampler(dataset, rank=0, contract=contract, seed=1)
    loader = DataLoader(dataset, batch_sampler=UpdateBatchSampler(sampler, contract))
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        loader,
        config=TrainingConfig(
            {},
            recurrent_passes=recurrent_passes,
            device="cpu",
            use_amp=False,
            save_dir=str(tmp_path),
        ),
    )
    loop.scaler = SkippingScaler()
    try:
        with pytest.raises(RuntimeError, match="skipped optimizer"):
            loop.train()
        assert loop.global_step == 0
        assert loop.batch_in_epoch == (2 if recurrent_passes > 1 else 0)
        if recurrent_passes > 1:
            assert loop.active_cohort.completed_passes == 0
        with pytest.raises(ValueError, match="complete update"):
            loop._save_checkpoint(0, 0.0)
        assert not (tmp_path / "final_checkpoint.pth").exists()
    finally:
        loop.close()


def test_accumulation_mid_epoch_resume_replays_and_checks_contract(
    tmp_path: Path,
) -> None:
    def make_loader(microbatch: int) -> DataLoader:
        dataset = RandomizedDataset()
        contract = BatchContract(3, microbatch, 1)
        sampler = CyclingDistributedSampler(dataset, rank=0, contract=contract, seed=71)
        return DataLoader(
            dataset,
            batch_sampler=UpdateBatchSampler(sampler, contract),
            generator=torch.Generator().manual_seed(71),
        )

    def make_model() -> nn.Module:
        model = nn.Sequential(
            nn.Conv3d(2, 4, 1), nn.Dropout(p=0.25), nn.Conv3d(4, 1, 1)
        )
        for parameter in model.parameters():
            nn.init.constant_(parameter, 0.1)
        return model

    common = {"device": "cpu", "use_amp": False, "num_epochs": 2}
    continuous = TrainingLoop(
        make_model(),
        make_loader(2),
        config=TrainingConfig(
            {}, **common, steps=3, save_dir=str(tmp_path / "continuous")
        ),
    )
    try:
        continuous.train()
        expected = [
            parameter.detach().clone() for parameter in continuous.model.parameters()
        ]
    finally:
        continuous.close()
    interrupted = TrainingLoop(
        make_model(),
        make_loader(2),
        config=TrainingConfig(
            {}, **common, steps=1, save_dir=str(tmp_path / "interrupted")
        ),
    )
    try:
        interrupted.train()
        assert interrupted.global_step == 1 and interrupted.batch_in_epoch == 2
    finally:
        interrupted.close()
    checkpoint = str(tmp_path / "interrupted" / "final_checkpoint.pth")
    with pytest.raises(ValueError, match="batch contract"):
        TrainingLoop(
            make_model(),
            make_loader(3),
            config=TrainingConfig(
                {},
                **common,
                steps=3,
                save_dir=str(tmp_path / "incompatible"),
                resume_from=checkpoint,
            ),
        )
    resumed = TrainingLoop(
        make_model(),
        make_loader(2),
        config=TrainingConfig(
            {},
            **common,
            steps=3,
            save_dir=str(tmp_path / "resumed"),
            resume_from=checkpoint,
        ),
    )
    try:
        resumed.train()
        assert resumed.global_step == 3
        for actual, target in zip(resumed.model.parameters(), expected):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
    finally:
        resumed.close()


class RetainedDataset(FIB25Dataset):
    def __init__(self, count: int = 6, shape: tuple[int, int, int] = (5, 5, 5)) -> None:
        self.count = count
        self.shape = shape
        self.accesses: list[int] = []

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        self.accesses.append(index)
        return {
            "image": torch.full((1, *self.shape), index / 10),
            "target": torch.full((1, *self.shape), 0.2),
            "pom_logits": torch.full((1, *self.shape), 0.4),
        }


def retained_loader(dataset: RetainedDataset, seed: int = 71) -> DataLoader:
    contract = BatchContract(3, 2, 1)
    sampler = CyclingDistributedSampler(dataset, rank=0, contract=contract, seed=seed)
    return DataLoader(
        dataset,
        batch_sampler=UpdateBatchSampler(sampler, contract),
        generator=torch.Generator().manual_seed(seed),
    )


@pytest.mark.parametrize(
    "shape,output_shape", [((5, 5, 5), (1, 1, 1)), ((5, 7, 9), (1, 3, 3))]
)
def test_two_pass_recurrence_rebuilds_mask_and_isolates_graphs(
    tmp_path: Path,
    shape: tuple[int, int, int],
    output_shape: tuple[int, int, int],
) -> None:
    dataset = RetainedDataset(3, shape)
    conv = nn.Conv3d(2, 1, 1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 1, 0, 0, 0] = 0.3
    model = nn.Sequential(conv, nn.AvgPool3d((3, 1, 1) if shape != (5, 5, 5) else 3))
    inputs: list[torch.Tensor] = []
    hook = model.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach().clone())
    )
    loop = TrainingLoop(
        model,
        retained_loader(dataset),
        config=TrainingConfig(
            {},
            recurrent_passes=2,
            device="cpu",
            use_amp=False,
            fov_size=3,
            optimizer="sgd",
            learning_rate=0,
            gradient_clip_value=0,
            num_epochs=1,
            save_dir=str(tmp_path),
        ),
    )
    try:
        metrics = loop._train_epoch(0)
        first_mask = torch.sigmoid(torch.tensor(0.4))
        first_logit = 0.4 + 0.3 * first_mask
        second_mask = torch.sigmoid(first_logit)
        input_shape = (3, 3, 3)
        mask = torch.full((1, 1, *input_shape), first_mask.item())
        region = tuple(
            slice((outer - inner) // 2, (outer - inner) // 2 + inner)
            for outer, inner in zip(input_shape, output_shape)
        )
        mask[(slice(None), slice(None), *region)] = second_mask
        torch.testing.assert_close(
            inputs[0][:, 1:2], torch.full((2, 1, 3, 3, 3), first_mask.item())
        )
        torch.testing.assert_close(inputs[2][:, 1:2], mask.expand(2, -1, -1, -1, -1))
        torch.testing.assert_close(inputs[0][:, 0], inputs[2][:, 0])
        average_mask = mask.mean()
        second_logit = first_logit + 0.3 * average_mask
        expected_grad = (torch.sigmoid(second_logit) - 0.2) * average_mask
        torch.testing.assert_close(conv.weight.grad[0, 1, 0, 0, 0], expected_grad)
        expected_loss = (
            nn.functional.binary_cross_entropy_with_logits(
                first_logit, torch.tensor(0.2)
            )
            + nn.functional.binary_cross_entropy_with_logits(
                second_logit, torch.tensor(0.2)
            )
        ) / 2
        assert metrics["loss"] == pytest.approx(expected_loss.item())
        assert len(dataset.accesses) == 3 and loop.global_step == 2
        assert loop.active_cohort is None and loop.batch_in_epoch == 0
    finally:
        hook.remove()
        loop.close()


def test_retained_occurrences_own_storage_and_preserve_microbatch_partition() -> None:
    batch = {
        "image": torch.ones(2, 1, 3, 3, 3, requires_grad=True),
        "target": torch.zeros(2, 1, 3, 3, 3),
        "pom_logits": torch.ones(2, 1, 5, 5, 5, requires_grad=True),
    }
    tail = {key: tensor[:1] for key, tensor in batch.items()}
    cohort = _Cohort.acquire([batch, tail], 6)
    cohort.microbatches[0]["pom_logits"][0].fill_(9)
    torch.testing.assert_close(
        cohort.microbatches[0]["pom_logits"][1], torch.ones(1, 5, 5, 5)
    )
    torch.testing.assert_close(
        cohort.microbatches[1]["pom_logits"], torch.ones(1, 1, 5, 5, 5)
    )
    torch.testing.assert_close(batch["pom_logits"], torch.ones(2, 1, 5, 5, 5))
    assert cohort.occurrence_ordinals == [6, 7, 8]
    assert cohort.checkpoint()["microbatch_partition"] == [2, 1]
    assert all(
        tensor.grad_fn is None and not tensor.requires_grad
        for retained in cohort.microbatches
        for tensor in retained.values()
    )


def test_last_cohort_remains_active_until_all_passes_and_replaces_center_only(
    tmp_path: Path,
) -> None:
    conv = nn.Conv3d(2, 1, 1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 1, 0, 0, 0] = 0.3
    loop = TrainingLoop(
        nn.Sequential(conv, nn.AvgPool3d(3)),
        retained_loader(RetainedDataset(3)),
        config=TrainingConfig(
            {},
            recurrent_passes=2,
            device="cpu",
            use_amp=False,
            steps=1,
            fov_size=3,
            num_epochs=1,
            save_dir=str(tmp_path),
        ),
    )
    try:
        loop.train()
        assert loop.batch_in_epoch == len(loop.train_loader) == 2
        assert loop.active_cohort.completed_passes == 1
        expected = torch.full((2, 1, 5, 5, 5), 0.4)
        expected[:, :, 2:3, 2:3, 2:3] = 0.4 + 0.3 * torch.sigmoid(torch.tensor(0.4))
        torch.testing.assert_close(
            loop.active_cohort.microbatches[0]["pom_logits"], expected
        )
        checkpoint = torch.load(tmp_path / "final_checkpoint.pth", weights_only=False)
        assert checkpoint["state_by_rank"][0]["epoch_microbatches_processed"] == 2
        assert checkpoint["epoch"] == 0 and checkpoint["batch_in_epoch"] == 2
    finally:
        loop.close()


def test_step_checkpoint_retains_active_recurrent_cohort(tmp_path: Path) -> None:
    config = dict(
        recurrent_passes=2,
        device="cpu",
        use_amp=False,
        fov_size=3,
        num_epochs=1,
        save_step_interval=1,
    )
    loop = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        retained_loader(RetainedDataset(3)),
        config=TrainingConfig(
            {}, **config, steps=2, save_dir=str(tmp_path / "original")
        ),
    )
    try:
        loop.train()
        expected = [parameter.detach().clone() for parameter in loop.model.parameters()]
    finally:
        loop.close()
    checkpoint = tmp_path / "original" / "checkpoint_step_1.pth"
    saved = torch.load(checkpoint, weights_only=False)
    assert saved["state_by_rank"][0]["active_cohort"]["completed_passes"] == 1
    dataset = RetainedDataset(3)
    resumed = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        retained_loader(dataset),
        config=TrainingConfig(
            {},
            **config,
            steps=2,
            save_dir=str(tmp_path / "resumed"),
            resume_from=str(checkpoint),
        ),
    )
    try:
        resumed.train()
        assert dataset.accesses == []
        for actual, target in zip(resumed.model.parameters(), expected):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
    finally:
        resumed.close()


def test_sampler_offset_skips_indices_without_dataset_access_and_keeps_length() -> None:
    dataset = RetainedDataset(9)
    loader = retained_loader(dataset)
    batches = list(loader.batch_sampler)
    loader.batch_sampler.set_start_update(2)
    assert list(loader.batch_sampler) == batches[4:]
    assert len(loader) == 6 and dataset.accesses == []
    loader.batch_sampler.set_start_update(3)
    assert list(loader) == [] and dataset.accesses == []
    for offset in (-1, 4, True, 1.5):
        with pytest.raises(ValueError, match="start update"):
            loader.batch_sampler.set_start_update(offset)


@pytest.mark.parametrize("cut", [1, 2, 3, 4])
@pytest.mark.parametrize("sidecars", [False, True])
def test_retained_checkpoint_resume_matches_training_without_replaying_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cut: int,
    sidecars: bool,
) -> None:
    def model() -> nn.Module:
        result = nn.Sequential(nn.Conv3d(2, 2, 1), nn.Dropout(0.25), nn.Conv3d(2, 1, 1))
        for parameter in result.parameters():
            nn.init.constant_(parameter, 0.1)
        return result

    common = dict(
        recurrent_passes=2,
        device="cpu",
        use_amp=False,
        num_epochs=1,
        fov_size=3,
        scheduler="step",
    )
    continuous = TrainingLoop(
        model(),
        retained_loader(RetainedDataset()),
        config=TrainingConfig(
            {}, **common, steps=4, save_dir=str(tmp_path / "continuous")
        ),
    )
    try:
        continuous.train()
        expected = [
            parameter.detach().clone() for parameter in continuous.model.parameters()
        ]
        expected_optimizer = deepcopy(continuous.optimizer.state_dict())
        expected_rng = continuous._capture_rng()
    finally:
        continuous.close()
    interrupted = TrainingLoop(
        model(),
        retained_loader(RetainedDataset()),
        config=TrainingConfig(
            {}, **common, steps=cut, save_dir=str(tmp_path / "interrupted")
        ),
    )
    if sidecars:
        interrupted.config.distributed = True
        monkeypatch.setattr(training_loop.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(
            training_loop.dist, "broadcast_object_list", lambda values, src: None
        )
        monkeypatch.setattr(training_loop.dist, "all_reduce", lambda value, op: None)
    try:
        interrupted.train()
    finally:
        interrupted.close()
    dataset = RetainedDataset()
    resumed = TrainingLoop(
        model(),
        retained_loader(dataset),
        config=TrainingConfig(
            {},
            **common,
            steps=4,
            save_dir=str(tmp_path / "resumed"),
            resume_from=str(tmp_path / "interrupted" / "final_checkpoint.pth"),
        ),
    )
    accesses_at_update: list[int] = []
    step = resumed.optimizer.step

    def observed_step(*args, **kwargs):
        accesses_at_update.append(len(dataset.accesses))
        return step(*args, **kwargs)

    resumed.optimizer.step = observed_step
    try:
        resumed.train()
        for actual, target in zip(resumed.model.parameters(), expected):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
        actual_optimizer = resumed.optimizer.state_dict()
        for key, state in expected_optimizer["state"].items():
            for field, value in state.items():
                torch.testing.assert_close(
                    actual_optimizer["state"][key][field], value, rtol=0, atol=0
                )
        assert actual_optimizer["param_groups"] == expected_optimizer["param_groups"]
        torch.testing.assert_close(
            resumed._capture_rng()["torch"], expected_rng["torch"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            resumed._capture_rng()["loader"], expected_rng["loader"], rtol=0, atol=0
        )
        assert len(dataset.accesses) == (3 if cut <= 2 else 0)
        if cut in (1, 3):
            assert accesses_at_update[0] == 0
        assert resumed.global_step == 4 and resumed.active_cohort is None
    finally:
        resumed.close()


@pytest.mark.parametrize(
    "change",
    [
        "seed",
        "passes",
        "missing_pom",
        "partition",
        "ordinals",
        "completed",
        "cursor",
        "length",
        "descriptor",
        "missing_cohort",
        "dataset",
        "workers",
    ],
)
@pytest.mark.parametrize("sidecars", [False, True])
def test_recurrence_resume_rejects_incompatibility_before_mutable_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    sidecars: bool,
) -> None:
    config = dict(
        recurrent_passes=2, device="cpu", use_amp=False, num_epochs=1, fov_size=3
    )
    interrupted = TrainingLoop(
        nn.Conv3d(2, 1, 1),
        retained_loader(RetainedDataset()),
        config=TrainingConfig(
            {}, **config, steps=1, save_dir=str(tmp_path / "interrupted")
        ),
    )
    if sidecars:
        interrupted.config.distributed = True
        monkeypatch.setattr(training_loop.dist, "get_world_size", lambda: 1)
        monkeypatch.setattr(
            training_loop.dist, "broadcast_object_list", lambda values, src: None
        )
        monkeypatch.setattr(training_loop.dist, "all_reduce", lambda value, op: None)
    try:
        interrupted.train()
    finally:
        interrupted.close()
    checkpoint = torch.load(
        tmp_path / "interrupted" / "final_checkpoint.pth", weights_only=False
    )
    if sidecars:
        sidecar = torch.load(
            tmp_path / "interrupted" / checkpoint["rank_state_files"][0],
            weights_only=False,
        )
        state = sidecar["rank_state"]
    else:
        state = checkpoint["state_by_rank"][0]
    if change == "missing_pom":
        del state["active_cohort"]["microbatches"][0]["pom_logits"]
    elif change == "partition":
        state["active_cohort"]["microbatch_partition"] = [1, 2]
    elif change == "ordinals":
        state["active_cohort"]["occurrence_ordinals"] = [0, 0, 1]
    elif change == "completed":
        state["active_cohort"]["completed_passes"] = 2
    elif change == "cursor":
        state["sampler_update_cursor"] = 0
    elif change == "length":
        checkpoint["batches_per_epoch"] += 1
    elif change == "descriptor":
        del checkpoint["recurrence"]
    elif change == "missing_cohort":
        del state["active_cohort"]
    elif change == "dataset":
        state["replay_configuration"]["dataset"]["raw_scale"] = 7
    elif change == "workers":
        state["replay_configuration"]["loader"]["num_workers"] = 1
    path = tmp_path / "changed.pth"
    torch.save(checkpoint, path)
    if sidecars:
        torch.save(sidecar, tmp_path / checkpoint["rank_state_files"][0])
    model = nn.Conv3d(2, 1, 1)

    def forbidden_restore(*args, **kwargs):
        pytest.fail("mutable state restored before checkpoint validation")

    monkeypatch.setattr(model, "load_state_dict", forbidden_restore)
    monkeypatch.setattr(torch.optim.Adam, "load_state_dict", forbidden_restore)
    monkeypatch.setattr(TrainingLoop, "_restore_rng", forbidden_restore)
    config["recurrent_passes"] = 3 if change == "passes" else 2
    with pytest.raises(ValueError):
        TrainingLoop(
            model,
            retained_loader(RetainedDataset(), seed=72 if change == "seed" else 71),
            config=TrainingConfig(
                {}, **config, save_dir=str(tmp_path / "rejected"), resume_from=str(path)
            ),
        )


def _distributed_recurrence_worker(rank: int, root: str) -> None:
    torch.distributed.init_process_group(
        "gloo",
        init_method=(Path(root) / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        dataset = RetainedDataset(7, (1, 1, 1))
        contract = BatchContract(7, 2, 2)
        sampler = CyclingDistributedSampler(
            dataset, rank=rank, contract=contract, seed=19
        )
        loader = DataLoader(
            dataset, batch_sampler=UpdateBatchSampler(sampler, contract)
        )
        model = nn.Conv3d(2, 1, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()
            model.weight[0, 1, 0, 0, 0] = 0.3
        loop = TrainingLoop(
            model,
            loader,
            config=TrainingConfig(
                {},
                recurrent_passes=2,
                distributed=True,
                device="cpu",
                use_amp=False,
                optimizer="sgd",
                learning_rate=0.1,
                gradient_clip_value=0,
                num_epochs=1,
                save_dir=root,
            ),
        )
        try:
            loop.train()
            first_mask = torch.sigmoid(torch.tensor(0.4))
            first_logit = 0.4 + 0.3 * first_mask
            second_mask = torch.sigmoid(first_logit)
            first_error = torch.sigmoid(first_logit) - 0.2
            first_grad = torch.stack((first_error * 0.3, first_error * first_mask))
            first_weights = torch.tensor([0.0, 0.3]) - 0.1 * first_grad
            images = torch.arange(7) / 10
            second_logits = (
                first_logit + first_weights[0] * images + first_weights[1] * second_mask
            )
            errors = torch.sigmoid(second_logits) - 0.2
            second_grad = torch.stack(
                ((errors * images).mean(), (errors * second_mask).mean())
            )
            torch.testing.assert_close(model.weight.grad.flatten(), second_grad)
            torch.testing.assert_close(
                model.weight.flatten(),
                first_weights - 0.1 * (0.9 * first_grad + second_grad),
            )
            assert len(dataset.accesses) == (4 if rank == 0 else 3)
            assert loop.global_step == 2
        finally:
            loop.close()
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_recurrence_unequal_quotas_matches_global_mean_each_pass(
    tmp_path: Path,
) -> None:
    torch.multiprocessing.spawn(
        _distributed_recurrence_worker, args=(str(tmp_path),), nprocs=2
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not hasattr(torch, "xpu") or not torch.xpu.is_available(), reason="XPU unavailable"
)
def test_xpu_amp_one_step(tmp_path: Path) -> None:
    batch = {"input": torch.ones(2, 3, 3, 3), "target": torch.ones(1, 3, 3, 3)}
    model = nn.Conv3d(2, 1, 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    before = model.weight.detach().clone()
    loop = TrainingLoop(
        model,
        DataLoader([batch], batch_size=1),
        config=TrainingConfig(
            {}, device="xpu", use_amp=True, num_epochs=1, save_dir=str(tmp_path)
        ),
    )
    try:
        loop.train()
        assert loop.global_step == 1
        assert not torch.equal(before, model.weight.cpu())
    finally:
        loop.close()
