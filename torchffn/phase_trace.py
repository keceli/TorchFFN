"""Opt-in rank-local wall and monotonic phase measurements."""

import json
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from collections.abc import Iterator

import torch
import torch.distributed as dist


def enabled() -> bool:
    return os.environ.get('FFN_PHASE_TRACE') == '1'


def stamp() -> tuple[float, float]:
    return time.time(), time.monotonic()


def emit(phase: str, start: tuple[float, float], end: tuple[float, float], **fields: int | float | str | bool) -> None:
    if not enabled():
        return
    if dist.is_initialized():
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank = int(os.environ.get('RANK', os.environ.get('PALS_RANKID', os.environ.get('PMIX_RANK', '0'))))
        world_size = int(os.environ.get('WORLD_SIZE', os.environ.get('PALS_NRANKS', '1')))
    record = {'rank': rank, 'world_size': world_size, 'phase': phase,
              'start_wall_s': start[0], 'end_wall_s': end[0], 'duration_s': end[1] - start[1]}
    record.update(fields)
    sys.stdout.write('FFN_PHASE ' + json.dumps(record, separators=(',', ':')) + '\n')
    sys.stdout.flush()


@contextmanager
def _measure(phase: str, device: torch.device | None, fields: dict[str, int | float | str | bool]) -> Iterator[None]:
    if device is not None and device.type in ('cuda', 'xpu'):
        getattr(torch, device.type).synchronize(device)
    start = stamp()
    try:
        yield
    finally:
        if device is not None and device.type in ('cuda', 'xpu'):
            getattr(torch, device.type).synchronize(device)
        emit(phase, start, stamp(), **fields)


def phase(name: str, device: torch.device | None = None, **fields: int | float | str | bool):
    return _measure(name, device, fields) if enabled() else nullcontext()


class UpdateTrace:
    """Accumulate microbatch timings into one record per phase and update."""

    def __init__(self, epoch: int, step: int, device: torch.device) -> None:
        self.start = stamp()
        self.device = device
        self.fields = {'epoch': epoch, 'step': step}
        self.parts: dict[str, list[float]] = {}

    @contextmanager
    def phase(self, name: str, synchronize: bool = False) -> Iterator[None]:
        if synchronize and self.device.type in ('cuda', 'xpu'):
            getattr(torch, self.device.type).synchronize(self.device)
        start = stamp()
        try:
            yield
        finally:
            if synchronize and self.device.type in ('cuda', 'xpu'):
                getattr(torch, self.device.type).synchronize(self.device)
            end = stamp()
            if name not in self.parts:
                self.parts[name] = [start[0], end[0], end[1] - start[1], 1]
            else:
                part = self.parts[name]
                part[1] = end[0]
                part[2] += end[1] - start[1]
                part[3] += 1

    def finish(self) -> None:
        end = stamp()
        for name, (first, last, duration, count) in self.parts.items():
            emit(name, (first, 0.0), (last, duration), **self.fields, microbatches=int(count))
        emit('update', self.start, end, **self.fields)
