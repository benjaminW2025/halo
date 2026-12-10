"""DTensor-agnostic tensor access; full-tensor reads and writes are mesh COLLECTIVES."""

import itertools
import math
from collections.abc import Iterable, Sequence

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor


def materialize_dtensor(data: torch.Tensor | None) -> torch.Tensor | None:
    """A DTensor's full tensor, autograd-aware (COLLECTIVE over its mesh); others pass through."""
    if isinstance(data, DTensor):
        return data.full_tensor()
    return data


def copy_full_tensor(target: torch.Tensor, value: torch.Tensor, *, src_data_rank: int | None = 0) -> None:
    """Copy whole ``value`` into live ``target``. A DTensor broadcasts mesh rank 0's copy (COLLECTIVE, same key order
    on every rank); ``src_data_rank=None`` shards each rank's own whole copy, collective-free."""
    data = target.data if isinstance(target, torch.nn.Parameter) else target
    value = value.to(data.dtype)
    if isinstance(data, DTensor):
        value = distribute_tensor(value, data.device_mesh, data.placements, src_data_rank=src_data_rank)
    data.copy_(value)


def to_local(tensor: torch.Tensor) -> torch.Tensor:
    """This rank's shard of a DTensor, no collective; plain tensors pass through."""
    if isinstance(tensor, DTensor):
        return tensor._local_tensor
    return tensor


def local_numel(param: torch.Tensor) -> int:
    """Elements on this rank; ``DTensor.numel()`` is global, an FSDP-ignored EP expert tensor already per-rank."""
    return to_local(param).numel()


def full_cpu_tensor(param_data: torch.Tensor) -> torch.Tensor:
    """The full tensor on CPU, detached: a DTensor through ``full_tensor()`` (COLLECTIVE over its mesh)."""
    if isinstance(param_data, DTensor):
        return param_data.full_tensor().cpu()
    return param_data.detach().cpu()


def _row_sharded_mesh_dim(data: DTensor) -> int | None:
    """The mesh dimension that shards ``data``'s rows when every other mesh dimension replicates it, the layout of an
    FSDP2 or HSDP parameter; ``None`` for any other layout. ``_StridedShard`` subclasses ``Shard``, hence the exact
    type."""
    sharding = [dim for dim, placement in enumerate(data.placements) if type(placement) is Shard]
    if len(sharding) != 1 or data.placements[sharding[0]].dim != 0:
        return None
    others = [placement for dim, placement in enumerate(data.placements) if dim != sharding[0]]
    return sharding[0] if all(type(placement) is Replicate for placement in others) else None


@torch.no_grad()
def _gather_row_shards(tensors: Sequence[DTensor], mesh: DeviceMesh, mesh_dim: int) -> list[torch.Tensor]:
    """COLLECTIVE over ``mesh_dim``: one all-gather of every tensor's rows. Each rank's shard is padded to the
    ``ceil(rows / ranks)`` rows ``Shard(0)`` gives a full rank, so trimming the stacked rows to the global count
    restores the tensor exactly."""
    ranks = mesh.size(mesh_dim)
    widths = [-(-tensor.shape[0] // ranks) * math.prod(tensor.shape[1:]) for tensor in tensors]
    local = [to_local(tensor) for tensor in tensors]
    starts = list(itertools.accumulate(widths, initial=0))
    send = torch.zeros(starts[-1], dtype=tensors[0].dtype, device=local[0].device)
    for shard, start in zip(local, starts, strict=False):
        send[start : start + shard.numel()].copy_(shard.reshape(-1))
    received = torch.empty(ranks * send.numel(), dtype=send.dtype, device=send.device)
    dist.all_gather_into_tensor(received, send, group=mesh.get_group(mesh_dim))
    by_rank = received.view(ranks, -1)
    # Contiguous before the trim: a reshape of the strided rank columns can keep an odd stride on a size-1 dimension,
    # which no byte view of the result takes.
    return [
        by_rank[:, start : start + width].contiguous().view(-1)[: tensor.numel()].view(tensor.shape)
        for tensor, start, width in zip(tensors, starts, widths, strict=False)
    ]


def gather_full_tensor_batch(tensors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """COLLECTIVE, called with the same layouts in the same order on every rank: each tensor's full tensor on its own
    device, bit-identical to :func:`materialize_dtensor`. The row-sharded ones (FSDP2, HSDP) of one mesh dimension and
    dtype share a single all-gather, as each ``full_tensor()`` costs about half a millisecond of host dispatch; any
    other DTensor layout gathers on its own, and a plain tensor passes through."""
    full: list[torch.Tensor | None] = [None] * len(tensors)
    batches: dict[tuple[DeviceMesh, int, torch.dtype], list[int]] = {}
    for index, tensor in enumerate(tensors):
        mesh_dim = _row_sharded_mesh_dim(tensor) if isinstance(tensor, DTensor) else None
        if mesh_dim is None:
            full[index] = materialize_dtensor(tensor)
        else:
            batches.setdefault((tensor.device_mesh, mesh_dim, tensor.dtype), []).append(index)
    for (mesh, mesh_dim, _dtype), indices in batches.items():
        gathered = _gather_row_shards([tensors[i] for i in indices], mesh, mesh_dim)
        for index, tensor in zip(indices, gathered, strict=True):
            full[index] = tensor
    return full


def gather_full_tensors(items: Iterable[tuple[str, torch.Tensor]], *, retain: bool) -> dict[str, torch.Tensor]:
    """COLLECTIVE: gather every item on every rank, keeping host copies only where ``retain``. Gating the gather itself
    on ``retain`` would hang a gathered save."""
    resolved: dict[str, torch.Tensor] = {}
    for name, tensor in items:
        if retain:
            resolved[name] = full_cpu_tensor(tensor)
        else:
            materialize_dtensor(tensor)
        # Free it before ``items`` yields the next, or a derived item (a LoRA fold) lives beside its successor.
        del tensor
    return resolved
