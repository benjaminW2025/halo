#!/usr/bin/env python
"""``gather_full_tensor_batch`` returns every tensor bit for bit as ``full_tensor()`` does, in one all-gather per row-
sharded mesh dimension and dtype, and the dense weight push built on it sends what the one-at-a-time gather sent."""

import datetime
import json
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.runtime import dtensor as runtime_dtensor
from halo.runtime.dtensor import gather_full_tensor_batch, materialize_dtensor
from halo.trainers.grpo.rollout import weight_push
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model
from tests.common.weight_sync import RecordingSender

WORLD = 4
HSDP_MESH = (2, 2)
PG_TIMEOUT = datetime.timedelta(seconds=120)
# (shape, dtype, layout): 7 and 5 rows leave the last rank short, 3 rows leave it none, 1 row leaves three ranks none.
HELPER_CASES = (
    ((7, 3), torch.float32, "fsdp"),
    ((3, 5), torch.bfloat16, "fsdp"),
    ((1,), torch.float32, "fsdp"),
    ((8, 2, 2), torch.bfloat16, "fsdp"),
    ((5,), torch.int64, "fsdp"),
    ((6, 4), torch.float32, "hsdp"),
    ((5, 3), torch.bfloat16, "hsdp"),
    ((4, 8), torch.float32, "columns"),
    ((2, 2), torch.float32, "plain"),
)
# One all-gather each: fsdp fp32, fsdp bf16, fsdp int64, hsdp fp32, hsdp bf16.
ROW_SHARDED_GROUPS = 5


def _global(shape: tuple[int, ...], dtype: torch.dtype, index: int) -> torch.Tensor:
    """Distinct values per element and case, identical on every rank."""
    values = torch.arange(torch.Size(shape).numel(), dtype=torch.float64).reshape(shape) + 1000.0 * index
    return values.to(dtype)


def _raw(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(-1).view(torch.uint8)


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(_raw(a), _raw(b))


def _counting_all_gathers():
    real = dist.all_gather_into_tensor
    calls = {"n": 0}

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    return calls, patch.object(runtime_dtensor.dist, "all_gather_into_tensor", counted)


def _helper_case() -> dict:
    flat = init_device_mesh("cpu", (WORLD,))
    hsdp = init_device_mesh("cpu", HSDP_MESH, mesh_dim_names=("dp_replicate", "dp_shard"))
    layouts = {
        "fsdp": (flat, [Shard(0)]),
        "hsdp": (hsdp, [Replicate(), Shard(0)]),
        "columns": (flat, [Shard(1)]),
    }
    originals, inputs = [], []
    for index, (shape, dtype, layout) in enumerate(HELPER_CASES):
        whole = _global(shape, dtype, index)
        originals.append(whole)
        if layout == "plain":
            inputs.append(whole.clone())
        else:
            mesh, placements = layouts[layout]
            inputs.append(distribute_tensor(whole, mesh, placements, src_data_rank=None))
    calls, counting = _counting_all_gathers()
    with counting:
        batched = gather_full_tensor_batch(inputs)
    one_at_a_time = [materialize_dtensor(tensor) for tensor in inputs]
    return {
        "matches_original": [_bytes_equal(a, b) for a, b in zip(batched, originals, strict=True)],
        "matches_full_tensor": [_bytes_equal(a, b) for a, b in zip(batched, one_at_a_time, strict=True)],
        "row_sharded_all_gathers": calls["n"],
    }


def _sharded_tiny_model(mesh):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).to(torch.bfloat16)
    # An fp32-pinned norm takes its own shard group and must keep its dtype on the wire.
    model.model.layers[0].input_layernorm.float()
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet())
    return model


def _pushed(model, gather) -> list[tuple[str, str, list[int], list[int]]]:
    sender = RecordingSender(keep_values=True)
    with patch.object(weight_push, "gather_full_tensor_batch", gather):
        weight_push.gather_and_send_weights(model, sender if dist.get_rank() == 0 else None)
    if dist.get_rank() != 0:
        return []
    return [
        (param.name, str(param.value.dtype), list(param.value.shape), _raw(param.value).tolist())
        for param in sender.params
    ]


def _push_case() -> dict:
    mesh = init_device_mesh("cpu", (WORLD,))
    model = _sharded_tiny_model(mesh)
    sharded = sum(1 for _, param in model.named_parameters() if isinstance(param.data, DTensor))
    calls, counting = _counting_all_gathers()
    with counting:
        batched = _pushed(model, gather_full_tensor_batch)
    one_at_a_time = _pushed(model, lambda tensors: [materialize_dtensor(tensor) for tensor in tensors])
    return {
        "same_push": batched == one_at_a_time,
        "pushed": len(batched),
        "fp32_sent": [name for name, dtype, _, _ in batched if dtype == "torch.float32"],
        "sharded_params": sharded,
        "all_gathers": calls["n"],
    }


def _worker(rank: int, out: str) -> None:
    results = {"helper": _helper_case(), "push": _push_case()}
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> list[dict]:
    out = str(tmp_path_factory.mktemp("gather_batch") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def test_every_layout_gathers_bit_for_bit_as_full_tensor(runs):
    for rank, result in enumerate(runs):
        helper = result["helper"]
        cases = [f"{shape}/{dtype}/{layout}" for shape, dtype, layout in HELPER_CASES]
        wrong = [case for case, ok in zip(cases, helper["matches_original"], strict=True) if not ok]
        assert not wrong, (rank, wrong)
        assert all(helper["matches_full_tensor"]), rank


def test_row_sharded_tensors_share_one_all_gather_per_mesh_dimension_and_dtype(runs):
    for result in runs:
        assert result["helper"]["row_sharded_all_gathers"] == ROW_SHARDED_GROUPS


def test_the_dense_push_sends_what_the_one_at_a_time_gather_sent(runs):
    push = runs[0]["push"]
    assert push["same_push"]
    assert push["pushed"] > 0
    assert any("input_layernorm" in name for name in push["fp32_sent"]), push["fp32_sent"]


def test_the_dense_push_gathers_in_far_fewer_collectives_than_sharded_params(runs):
    for result in runs:
        push = result["push"]
        assert push["sharded_params"] > 10
        assert push["all_gathers"] < push["sharded_params"] / 4, push


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
