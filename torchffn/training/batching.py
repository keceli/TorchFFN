"""Exact global-batch contracts and update-aligned sample batches."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

import torch
from torch.utils.data import DistributedSampler


@dataclass(frozen=True, slots=True)
class BatchContract:
    global_batch_size: int
    microbatch_size: int
    world_size: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in
               (self.global_batch_size, self.microbatch_size, self.world_size)):
            raise ValueError("global batch, microbatch and world size must be positive integers")
        smallest = self.global_batch_size // self.world_size
        largest = smallest + (self.global_batch_size % self.world_size != 0)
        if smallest == 0:
            raise ValueError("global batch must give every rank at least one sample")
        if (smallest - 1) // self.microbatch_size != (largest - 1) // self.microbatch_size:
            raise ValueError("all ranks must have equal nonempty microbatch rounds")

    def quota(self, rank: int) -> int:
        base, remainder = divmod(self.global_batch_size, self.world_size)
        return base + (rank < remainder)

    @property
    def rounds(self) -> int:
        return (self.quota(0) + self.microbatch_size - 1) // self.microbatch_size

    def checkpoint(self) -> dict:
        return {'mode': 'accumulation', 'global_batch_size': self.global_batch_size,
                'microbatch_size': self.microbatch_size, 'world_size': self.world_size,
                'quota_policy': 'floor_remainder_rank_order', 'rounds': self.rounds}


class CyclingDistributedSampler(DistributedSampler):
    """Cycle deterministic rank-strided shards to fill complete global updates."""

    def __init__(self, dataset, *, rank: int, contract: BatchContract, seed: int) -> None:
        if not len(dataset):
            raise ValueError("training dataset must not be empty")
        super().__init__(dataset, num_replicas=contract.world_size, rank=rank, seed=seed)
        updates = (len(dataset) + contract.global_batch_size - 1) // contract.global_batch_size
        self.num_samples = updates * contract.quota(rank)
        self.total_size = updates * contract.global_batch_size

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.dataset), generator=generator)
        shard = indices[self.rank::self.num_replicas]
        if len(shard) == 0:
            offset = self.rank % len(indices)
            shard = indices[offset:offset + 1]
        for index in range(self.num_samples):
            yield int(shard[index % len(shard)])


class UpdateBatchSampler:
    """Preserve each rank's update boundary, including its final short microbatch."""

    def __init__(self, sampler: DistributedSampler, contract: BatchContract) -> None:
        self.sampler = sampler
        self.contract = contract
        self.quota = contract.quota(sampler.rank)
        self.updates = len(sampler) // self.quota
        self.start_update = 0
        if self.updates * self.quota != len(sampler):
            raise ValueError("sampler length must contain complete rank quotas")

    def __iter__(self) -> Iterator[list[int]]:
        indices = iter(self.sampler)
        skipped = sum(1 for _ in islice(indices, self.start_update * self.quota))
        if skipped != self.start_update * self.quota:
            raise ValueError("sampler ended before the requested update offset")
        for _ in range(self.start_update, self.updates):
            remaining = self.quota
            while remaining:
                count = min(remaining, self.contract.microbatch_size)
                batch = list(islice(indices, count))
                if len(batch) != count:
                    raise ValueError("sampler ended before a complete update")
                yield batch
                remaining -= count

    def set_start_update(self, update_index: int) -> None:
        """Skip complete rank quotas using indices only; retain full epoch length."""
        if type(update_index) is not int or not 0 <= update_index <= self.updates:
            raise ValueError("start update must be an integer within the epoch")
        self.start_update = update_index

    def __len__(self) -> int:
        return self.updates * self.contract.rounds
