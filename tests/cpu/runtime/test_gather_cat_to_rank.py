"""``gather_cat_to_rank`` on a real gloo subgroup: bit exact on the destination, and a window inside the destination's
own span skips its reduce on every rank."""

import datetime

import pytest
import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d as c10d

from halo.runtime import collectives
from halo.runtime.collectives import gather_cat_to_rank
from tests.common.collective_recorder import rebind_everywhere
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 4
PG_TIMEOUT = datetime.timedelta(seconds=90)
_MEMBERS = [1, 2, 3]
_ROWS, _COLS = 5, 3  # 60 bytes of float32 per rank
_WINDOW = 16  # three whole windows inside every rank's span, windows across each boundary and a short tail


def _shard(rank: int) -> torch.Tensor:
    return torch.arange(_ROWS * _COLS, dtype=torch.float32).view(_ROWS, _COLS) * (rank + 1) - rank


def _skips_worker(rank: int, dst: int, receive: bool) -> None:
    collectives._GATHER_WINDOW_BYTES = _WINDOW
    group = dist.new_group(_MEMBERS)
    if rank not in _MEMBERS:
        return
    rounds: list[int] = []
    reduce = c10d.reduce

    def recording_reduce(tensor, *args, **kwargs):
        rounds.append(tensor.numel())
        return reduce(tensor, *args, **kwargs)

    with rebind_everywhere({reduce: recording_reduce}):
        gathered = gather_cat_to_rank(_shard(rank), group, len(_MEMBERS), dst=dst, receive=receive)

    if rank == dst and receive:
        assert torch.equal(gathered, torch.cat([_shard(member) for member in _MEMBERS])), gathered
    else:
        assert gathered is None
    span = _ROWS * _COLS * 4
    total, held = span * len(_MEMBERS), _MEMBERS.index(dst) * span
    windows = [(start, min(start + _WINDOW, total)) for start in range(0, total, _WINDOW)]
    reduced = [start for start, stop in windows if not held <= start < stop <= held + span]
    assert len(rounds) == len(reduced) < total // _WINDOW, (rounds, reduced)


@pytest.mark.parametrize("dst", [1, 3], ids=["dst-first-in-group", "dst-last-in-group"])
def test_the_gather_is_exact_and_skips_the_windows_only_the_destination_holds(dst):
    run_gloo_ranks(_skips_worker, WORLD_SIZE, dst, True, pg_timeout=PG_TIMEOUT)


def test_a_discarded_gather_skips_the_same_windows_in_step():
    run_gloo_ranks(_skips_worker, WORLD_SIZE, 2, False, pg_timeout=PG_TIMEOUT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
