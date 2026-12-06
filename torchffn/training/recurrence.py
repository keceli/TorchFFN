"""Private retained-cohort ownership and checkpoint compatibility contracts."""

from dataclasses import dataclass
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

import torch
import numpy as np
from numpy.typing import NDArray
from torch.utils.data import DataLoader, DistributedSampler

from .batching import BatchContract


class _RetainedBatch(TypedDict):
    image: torch.Tensor
    target: torch.Tensor
    pom_logits: torch.Tensor


class _CohortState(TypedDict):
    occurrence_ordinals: list[int]
    microbatch_partition: list[int]
    microbatches: list[_RetainedBatch]
    completed_passes: int


@dataclass(slots=True)
class _Cohort:
    """Own mutable, detached CPU POMs; images and targets remain immutable."""

    microbatches: list[_RetainedBatch]
    occurrence_ordinals: list[int]
    completed_passes: int = 0

    @classmethod
    def acquire(cls, batches: list[_RetainedBatch], first_ordinal: int) -> "_Cohort":
        retained = []
        for batch in batches:
            if any(key not in batch for key in ('image', 'target', 'pom_logits')):
                raise ValueError("recurrence requires image, target and full POM logits")
            retained.append(_RetainedBatch(**{
                key: batch[key].detach().cpu().clone()
                for key in ('image', 'target', 'pom_logits')
            }))
        count = sum(batch['image'].shape[0] for batch in retained)
        return cls(retained, list(range(first_ordinal, first_ordinal + count)))

    def checkpoint(self) -> _CohortState:
        return {'occurrence_ordinals': self.occurrence_ordinals,
                'microbatch_partition': [batch['image'].shape[0] for batch in self.microbatches],
                'microbatches': self.microbatches, 'completed_passes': self.completed_passes}

    @classmethod
    def restore(cls, state: _CohortState, contract: BatchContract, rank: int) -> "_Cohort":
        """Parse retained data before the trainer restores any mutable state."""
        required = ('occurrence_ordinals', 'microbatch_partition', 'microbatches', 'completed_passes')
        if not isinstance(state, dict) or any(key not in state for key in required):
            raise ValueError("invalid active cohort state")
        quota = contract.quota(rank)
        partition = [min(contract.microbatch_size, quota - offset)
                     for offset in range(0, quota, contract.microbatch_size)]
        if (not isinstance(state['microbatch_partition'], list) or
                any(type(count) is not int for count in state['microbatch_partition']) or
                state['microbatch_partition'] != partition or
                not isinstance(state['microbatches'], list) or len(state['microbatches']) != len(partition)):
            raise ValueError("invalid active cohort microbatch partition")
        ordinals = state['occurrence_ordinals']
        if (not isinstance(ordinals, list) or len(ordinals) != quota or
                any(type(value) is not int or value < 0 for value in ordinals) or
                ordinals != list(range(ordinals[0], ordinals[0] + quota))):
            raise ValueError("invalid active cohort occurrence ordinals")
        for batch, count in zip(state['microbatches'], partition):
            if not isinstance(batch, dict) or any(key not in batch for key in ('image', 'target', 'pom_logits')):
                raise ValueError("active cohort is missing images, targets or POMs")
            for key in ('image', 'target', 'pom_logits'):
                tensor = batch[key]
                if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 5 or
                        tensor.shape[:2] != (count, 1) or tensor.device.type != 'cpu' or
                        tensor.requires_grad or tensor.grad_fn is not None or
                        not tensor.is_floating_point() or any(size <= 0 for size in tensor.shape)):
                    raise ValueError("active cohort tensors must be detached floating CPU volumes")
            if any(target > image or image > pom for target, image, pom in
                   zip(batch['target'].shape[-3:], batch['image'].shape[-3:], batch['pom_logits'].shape[-3:])):
                raise ValueError("invalid active cohort geometry")
        cohort = cls.acquire(state['microbatches'], ordinals[0])
        cohort.completed_passes = state['completed_passes']
        return cohort


def _recurrence_descriptor(passes: int, fov_size: int) -> dict:
    return {'version': 1, 'recurrent_passes': passes, 'fov_size': fov_size,
            'mode': 'bounded_centered', 'pom_write': 'replace_cumulative_logits',
            'initialization': 'full_soft_gt', 'retention': 'rank_occurrences_cpu'}


def _sampler_groups_digest(groups: Sequence[NDArray[np.generic]] | None) -> str | None:
    if groups is None:
        return None
    digest = sha256()
    digest.update(len(groups).to_bytes(8, 'little'))
    for class_id, group in enumerate(groups):
        dtype = group.dtype.str.encode('ascii')
        digest.update(class_id.to_bytes(8, 'little'))
        digest.update(len(dtype).to_bytes(8, 'little'))
        digest.update(dtype)
        digest.update(group.ndim.to_bytes(8, 'little'))
        for size in group.shape:
            digest.update(size.to_bytes(8, 'little'))
        for start in range(0, group.size, 65536):
            digest.update(group.flat[start:start + 65536].tobytes(order='C'))
    return digest.hexdigest()


def _replay_configuration(loader: DataLoader, sampler: DistributedSampler) -> dict:
    """Describe index generation, dataset identity and loader execution without reads."""
    dataset = loader.dataset
    identity = {'type': f'{type(dataset).__module__}.{type(dataset).__qualname__}',
                'length': len(dataset)}
    for name in ('raw_path', 'label_path'):
        path = getattr(dataset, name, None)
        if path is not None:
            path = Path(path).resolve()
            stat = path.stat()
            identity[name] = (str(path), stat.st_size, stat.st_mtime_ns)
    for name in ('raw_key', 'label_key', 'raw_axes', 'label_axes', 'start', 'grid_shape',
                 'patch_size', 'fov_size', 'center_crop_size', 'raw_offset', 'raw_scale', 'seed'):
        if hasattr(dataset, name):
            identity[name] = getattr(dataset, name)
    groups = getattr(sampler, 'groups', None)
    return {'dataset': identity,
            'sampler': {'type': f'{type(sampler).__module__}.{type(sampler).__qualname__}',
                        'seed': getattr(sampler, 'seed', None), 'length': len(sampler),
                        'shuffle': getattr(sampler, 'shuffle', None),
                        'drop_last': getattr(sampler, 'drop_last', None),
                        'rank': getattr(sampler, 'rank', None),
                        'world_size': getattr(sampler, 'num_replicas', None),
                         'groups': _sampler_groups_digest(groups)},
            'loader': {'num_workers': loader.num_workers, 'persistent_workers': loader.persistent_workers,
                       'prefetch_factor': loader.prefetch_factor, 'drop_last': loader.drop_last,
                       'batch_size': loader.batch_size, 'pin_memory': loader.pin_memory,
                       'timeout': loader.timeout,
                       'generator_seed': loader.generator.initial_seed() if loader.generator is not None else None,
                       'collate': f'{loader.collate_fn.__module__}.{loader.collate_fn.__qualname__}'}}
