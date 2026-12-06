import os
import socket

import torch
import torch.distributed as dist


def main() -> None:
    rank = int(os.environ["PALS_RANKID"])
    local_rank = int(os.environ["PALS_LOCAL_RANKID"])
    world_size = int(os.environ["PALS_NRANKS"])
    os.environ.setdefault("MASTER_ADDR", socket.gethostname())
    os.environ.setdefault("MASTER_PORT", "29500")
    device_count = torch.xpu.device_count()
    print(
        f"XPU_DISCOVERY rank={rank} local_rank={local_rank} "
        f"affinity={os.environ.get('ZE_AFFINITY_MASK', 'unset')} "
        f"device_count={device_count} host={socket.gethostname()}",
        flush=True,
    )
    if device_count < 1:
        raise RuntimeError(
            f"No XPU devices visible on rank {rank} "
            f"(local_rank={local_rank}, "
            f"ZE_AFFINITY_MASK={os.environ.get('ZE_AFFINITY_MASK', 'unset')})"
        )
    device = torch.device("xpu", 0 if device_count == 1 else local_rank)
    torch.xpu.set_device(device)
    dist.init_process_group(
        backend="xccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )
    try:
        value = torch.tensor([rank + 1.0], device=device)
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        torch.xpu.synchronize()
        expected = world_size * (world_size + 1) / 2
        assert value.item() == expected, (rank, value.item(), expected)
        if rank == 0:
            print(
                f"XCCL_SMOKE=PASS host={socket.gethostname()} "
                f"world_size={world_size} sum={value.item()}",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
