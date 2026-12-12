#!/usr/bin/env python
"""The push copies only what it must: a tensor the push made for itself goes to the client as owned (no snapshot), a
tensor on a live weight's storage never does, and a packed buffer of one tensor is that tensor's bytes."""

import pytest
import torch

from halo.trainers.grpo.rollout.weight_push import gather_and_send_weights
from halo.weight_sync.transport.packed_broadcast import pack_tensors
from tests.common.weight_sync import RecordingSender, ep_model, gathering_on_the_host


class _OwnershipSender(RecordingSender):
    def __init__(self):
        super().__init__(keep_values=True)
        self.owned: dict[str, bool] = {}
        self.storage: dict[str, int] = {}

    def update_named_param(self, name, data, *, owned=False):
        self.owned[name] = owned
        self.storage[name] = data.untyped_storage().data_ptr()
        super().update_named_param(name, data, owned=owned)


@pytest.mark.parametrize("family", ["gpt_oss", "qwen3_moe"])
def test_no_tensor_on_a_live_weight_goes_out_as_owned(family):
    """An owned tensor is buffered by reference with no snapshot, so one aliasing a live weight would let the next
    optimizer step rewrite what the engine is still to receive."""
    model = ep_model(family)
    live = {t.untyped_storage().data_ptr() for t in [*model.parameters(), *model.buffers()]}
    sender = _OwnershipSender()
    with gathering_on_the_host():
        gather_and_send_weights(model, sender)

    aliasing_owned = [name for name, owned in sender.owned.items() if owned and sender.storage[name] in live]
    assert not aliasing_owned, f"taken as owned while on a live weight's storage: {aliasing_owned}"
    assert any(not owned for owned in sender.owned.values()), "no live weight was pushed: the test is vacuous"


def test_a_converted_expert_bank_goes_out_as_owned():
    """gpt-oss's hub layout interleaves gate and up into a bank the push makes, which needs no snapshot."""
    model = ep_model("gpt_oss")
    sender = _OwnershipSender()
    with gathering_on_the_host():
        gather_and_send_weights(model, sender)

    gate_up = [name for name in sender.owned if name.endswith("experts.gate_up_proj")]
    assert gate_up, f"no gate_up bank pushed: {sorted(sender.owned)[:8]}"
    assert all(sender.owned[name] for name in gate_up)


def test_a_buffer_of_one_tensor_is_its_bytes_and_several_are_concatenated():
    alone = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    [buffer] = pack_tensors([alone], buffer_size_bytes=8)
    assert buffer.untyped_storage().data_ptr() == alone.untyped_storage().data_ptr(), "the lone tensor was copied"
    assert torch.equal(buffer, alone.view(torch.uint8).view(-1))

    first, second = torch.ones(2, dtype=torch.float32), torch.full((3,), 2.0, dtype=torch.float32)
    [joined] = pack_tensors([first, second], buffer_size_bytes=1 << 20)
    assert torch.equal(joined, torch.cat([first.view(torch.uint8), second.view(torch.uint8)]))

    strided = torch.arange(16, dtype=torch.float32).reshape(4, 4).t()
    [copied] = pack_tensors([strided], buffer_size_bytes=8)
    assert torch.equal(copied, strided.contiguous().view(torch.uint8).view(-1)), "a strided tensor's bytes changed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
