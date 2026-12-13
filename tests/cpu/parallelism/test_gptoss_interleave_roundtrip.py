#!/usr/bin/env python
"""GptOss's interleaved expert layout: the split and the re-interleave are inverses, on CPU since both call sites
are GPU-only."""

from __future__ import annotations

import pytest
import torch

from halo.models.moe.expert_layout import interleave_gate_up, split_interleaved_gate_up, to_hub_expert_tensors
from halo.models.moe.family_specs import GPT_OSS

E, H, M = 3, 5, 4  # experts, hidden, intermediate


@pytest.mark.parametrize("shape", [(E, H, M), (E, M), (M,)], ids=["weights", "biases", "flat"])
def test_split_is_the_inverse_of_interleave(shape):
    gate = torch.randn(*shape)
    up = torch.randn(*shape)
    recovered_gate, recovered_up = split_interleaved_gate_up(interleave_gate_up(gate, up))
    assert torch.equal(recovered_gate, gate)
    assert torch.equal(recovered_up, up)


def test_the_layout_is_interleaved_not_concatenated():
    """Block concatenation round-trips against its own inverse and is still the wrong bytes for vLLM's loader."""
    gate = torch.tensor([[1.0, 2.0]])
    up = torch.tensor([[10.0, 20.0]])
    assert torch.equal(interleave_gate_up(gate, up), torch.tensor([[1.0, 10.0, 2.0, 20.0]]))


def test_the_split_reads_the_halves_the_checkpoint_wrote():
    """Swapped parity trains the up projection through the gate's activation."""
    fused = torch.tensor([[1.0, 10.0, 2.0, 20.0, 3.0, 30.0]])
    gate, up = split_interleaved_gate_up(fused)
    assert torch.equal(gate, torch.tensor([[1.0, 2.0, 3.0]]))
    assert torch.equal(up, torch.tensor([[10.0, 20.0, 30.0]]))


def test_a_placed_bank_is_built_in_place_with_the_same_bytes():
    """The push builds the hub's gate/up bank where the wire carries it; the bytes must be the fresh build's."""
    gate, up, down = torch.randn(E, H, M), torch.randn(E, H, M), torch.randn(E, M, H)
    banks = {"gate_proj_gmm": gate, "up_proj_gmm": up, "down_proj": down}
    fresh = to_hub_expert_tensors(GPT_OSS.expert_layout, banks, device="cpu")
    asked = []
    out = torch.full((E, H, 2 * M), float("nan"))

    def place(key, shape, dtype):
        asked.append((key, tuple(shape), dtype))
        return out

    placed = to_hub_expert_tensors(GPT_OSS.expert_layout, banks, device="cpu", place=place)

    key = next(key for key in fresh if key.endswith("gate_up_proj"))
    assert asked == [(key, (E, H, 2 * M), gate.dtype)]
    assert placed[key].data_ptr() == out.data_ptr(), "the bank was built anew instead of in its place"
    assert all(torch.equal(placed[name], fresh[name]) for name in fresh)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
