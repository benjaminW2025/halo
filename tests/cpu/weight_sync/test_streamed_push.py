"""A push after the first is declared ahead from the one before it: one request per server, streamed in the packed
buffers the engine's receiver cuts, carrying the same bytes the chunked push would."""

import pytest
import torch

from halo.weight_sync.chunking import ManifestEntry, plan_wire_buffers
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool
from halo.weight_sync.transport.packed_broadcast import PACKED_NUM_BUFFERS, pack_tensors
from tests.common.weight_sync import ServerlessSGLangClient, Wire, offline_client, push

_BUFFER = 1000
# Irregular byte sizes: buffers close past the budget, one tensor is larger than a buffer on its own.
_SIZES = [400, 400, 400, 96, 1200, 40, 700, 300, 12]


def _tensors(seed: int) -> list[tuple[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    return [
        (f"w{index}", torch.randint(-128, 127, (size // 4, 2), generator=generator, dtype=torch.int16))
        for index, size in enumerate(_SIZES)
    ]


def _pool(monkeypatch, wires: list[Wire], client_cls=VLLMWeightSyncClient) -> WeightSyncPool:
    monkeypatch.setattr("halo.weight_sync.streamed_push.PACKED_BUFFER_BYTES", _BUFFER)
    monkeypatch.setattr("halo.weight_sync.pool.WEIGHT_SYNC_CHUNK_BYTES", _BUFFER)
    configs = [{"url": f"http://server{i}:8000", "group_port": 51216 + i} for i in range(len(wires))]
    pool = WeightSyncPool(server_configs=configs, connection_timeout=0.0, client_cls=client_cls, base_group_port=51216)
    clients = []
    for wire, config in zip(wires, configs, strict=True):
        client = wire.attach(offline_client(client_cls)) if client_cls is VLLMWeightSyncClient else wire.client
        client.base_url = config["url"]
        clients.append(client)
    pool._clients = clients
    pool._device = torch.device("cpu")
    pool._initialized = True
    return pool


def _push(pool: WeightSyncPool, tensors: list[tuple[str, torch.Tensor]]) -> None:
    for name, tensor in tensors:
        pool.update_named_param(name, tensor)
    pool.finish_weight_update()


def test_a_lone_clients_second_push_streams_too(monkeypatch):
    """Online GRPO pushes through one client of its own, with no pool around it."""
    monkeypatch.setattr("halo.weight_sync.streamed_push.PACKED_BUFFER_BYTES", _BUFFER)
    monkeypatch.setattr("halo.weight_sync.clients.base.WEIGHT_SYNC_CHUNK_BYTES", _BUFFER)
    wire = Wire()
    client = wire.attach(offline_client(VLLMWeightSyncClient))
    push(client, _tensors(0))
    assert wire.streamed == [] and len(wire.chunks) > 1
    assert client._pushes.streams_next_push

    second = _tensors(1)
    push(client, second)

    assert len(wire.streamed) == 1 and len(wire.streamed[0].buffers) > 1
    for (name, got), (_, sent) in zip(wire.chunks[-1], second, strict=True):
        assert torch.equal(got, sent), f"{name} arrived changed"
    assert (wire.opened, wire.closed) == (2, 2) and client._unusable_reason is None


def test_a_tensor_built_in_its_wire_slot_goes_out_without_a_copy(monkeypatch):
    """gpt-oss's interleaved gate/up bank is built where the wire carries it, so the push holds no second copy."""
    wire = Wire()
    pool = _pool(monkeypatch, [wire])
    _push(pool, _tensors(0))
    second = _tensors(1)
    pool.update_named_param(*second[0])
    name, tensor = second[1]
    place = pool.wire_slot(name, tensor.shape, tensor.dtype)
    assert place is not None and place.shape == tensor.shape
    place.copy_(tensor)

    copies = []
    real_copy = torch.Tensor.copy_

    def counting_copy(self, source, *args, **kwargs):
        copies.append(source.data_ptr())
        return real_copy(self, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", counting_copy)
    pool.update_named_param(name, place)
    assert copies == [], "the push copied a tensor already in its place on the wire"
    monkeypatch.setattr(torch.Tensor, "copy_", real_copy)
    for rest in second[2:]:
        pool.update_named_param(*rest)
    pool.finish_weight_update()

    for (got_name, got), (_, sent) in zip(wire.chunks[-1], second, strict=True):
        assert torch.equal(got, sent), f"{got_name} arrived changed"


def test_no_slot_is_handed_out_over_a_buffer_still_to_be_sent(monkeypatch):
    """A slot carries one buffer at a time: a tensor of a buffer past the slots in flight would overwrite an unsent
    one."""
    wire = Wire()
    pool = _pool(monkeypatch, [wire])
    _push(pool, _tensors(0))
    second = _tensors(1)
    entries = [ManifestEntry.of(name, tensor) for name, tensor in second]
    buffers = plan_wire_buffers(entries, _BUFFER)
    assert len(buffers) > PACKED_NUM_BUFFERS, "the push must outrun its slots, or the refusal is vacuous"
    far_name, far = second[buffers[PACKED_NUM_BUFFERS].start]
    assert pool.wire_slot(far_name, far.shape, far.dtype) is None, "nothing is open before the first tensor"
    pool.update_named_param(*second[0])

    assert pool.wire_slot(far_name, far.shape, far.dtype) is None
    near_name, near = second[buffers[1].start]
    assert pool.wire_slot(near_name, near.shape, near.dtype) is not None
    assert pool.wire_slot(near_name, near.shape, torch.float32) is None, "a slot of another dtype or shape"


def test_the_wire_plan_cuts_where_the_packed_producer_does():
    """The receiver cuts its buffers from the declared names alone, so a plan cut elsewhere would unpack shifted
    bytes into every tensor after the first misplaced cut."""
    tensors = [tensor for _, tensor in _tensors(0)]
    entries = [ManifestEntry.of(f"w{index}", tensor) for index, tensor in enumerate(tensors)]

    planned = [sum(entries[index].nbytes for index in buffer) for buffer in plan_wire_buffers(entries, _BUFFER)]

    assert planned == [buffer.numel() for buffer in pack_tensors(tensors, _BUFFER)]
    assert len(planned) > 2


def test_a_second_push_goes_as_one_request_per_server_with_the_pushed_bytes(monkeypatch):
    wires = [Wire(), Wire()]
    pool = _pool(monkeypatch, wires)
    _push(pool, _tensors(0))
    chunked = [len(wire.chunks) for wire in wires]
    assert all(count > 1 for count in chunked), "the first push must go chunked, as nothing declares it ahead"

    second = _tensors(1)
    _push(pool, second)

    for wire, before in zip(wires, chunked, strict=True):
        assert len(wire.chunks) == before + 1, "the second push was not one request"
        planned = plan_wire_buffers([ManifestEntry.of(name, tensor) for name, tensor in second], _BUFFER)
        assert len(wire.streamed) == 1 and len(wire.streamed[0].buffers) == len(planned)
        received = wire.chunks[-1]
        assert [name for name, _ in received] == [name for name, _ in second]
        for (name, got), (_, sent) in zip(received, second, strict=True):
            assert torch.equal(got, sent), f"{name} arrived changed"
        assert (wire.opened, wire.closed) == (2, 2)
    assert all(client._unusable_reason is None for client in pool._clients)


def test_a_tensor_the_manifest_does_not_hold_fails_the_push_and_leaves_the_servers_unusable(monkeypatch):
    """Past the declare every engine waits in its receive for bytes that will never match, so no close can restore
    it: the push raises and the servers stay paused, as after a failed chunk."""
    wires = [Wire()]
    pool = _pool(monkeypatch, wires)
    _push(pool, _tensors(0))
    stray = _tensors(1)
    stray[3] = ("w3", torch.zeros(7, dtype=torch.int16))

    with pytest.raises(RuntimeError, match="manifest declared 'w3'"):
        for name, tensor in stray:
            pool.update_named_param(name, tensor)
    pool.abort_weight_update()

    assert "RESTART" in (pool._clients[0]._unusable_reason or "")


def test_a_push_that_starts_off_the_manifest_goes_chunked_and_records_its_own(monkeypatch):
    """Nothing is declared before the first tensor, so a push of other tensors is still safe to send chunked."""
    wires = [Wire()]
    pool = _pool(monkeypatch, wires)
    _push(pool, _tensors(0))
    other = [(f"other{index}", tensor) for index, (_, tensor) in enumerate(_tensors(1))]
    before = len(wires[0].chunks)

    _push(pool, other)
    assert wires[0].streamed == [] and len(wires[0].chunks) > before + 1, "the push off the manifest was declared"
    _push(pool, other)

    assert len(wires[0].streamed) == 1, "the push did not record its own manifest"
    assert [name for name, _ in wires[0].chunks[-1]] == [name for name, _ in other]
    assert pool._clients[0]._unusable_reason is None


def test_a_push_that_ends_short_of_its_manifest_raises_at_the_close(monkeypatch):
    wires = [Wire()]
    pool = _pool(monkeypatch, wires)
    _push(pool, _tensors(0))

    for name, tensor in _tensors(1)[:-1]:
        pool.update_named_param(name, tensor)
    with pytest.raises(RuntimeError, match=r"ended after 8 of the 9 tensors .* first missing 'w8'"):
        pool.finish_weight_update()


def test_an_engine_that_refused_its_request_fails_the_push_before_the_next_broadcast(monkeypatch):
    """A broadcast no peer receives blocks until its deadline, minutes away."""
    wires = [Wire()]
    pool = _pool(monkeypatch, wires)
    _push(pool, _tensors(0))
    tensors = _tensors(1)
    pool.update_named_param(*tensors[0])
    wires[0].streamed[-1].error = RuntimeError("unknown parameter w1")

    with pytest.raises(RuntimeError, match="unknown parameter w1"):
        for name, tensor in tensors[1:]:
            pool.update_named_param(name, tensor)
    assert wires[0].streamed[-1].buffers == []
    assert "RESTART" in (pool._clients[0]._unusable_reason or "")


def test_with_streaming_off_every_push_goes_chunked(monkeypatch):
    monkeypatch.setenv("HALO_WEIGHT_SYNC_STREAMED", "0")
    wires = [Wire()]
    pool = _pool(monkeypatch, wires)
    _push(pool, _tensors(0))
    first = wires[0].chunk_names

    _push(pool, _tensors(1))

    assert wires[0].streamed == [] and wires[0].chunk_names == first + first


def test_an_engine_without_a_streamed_receiver_keeps_every_push_chunked(monkeypatch):
    client = ServerlessSGLangClient(base_url="http://127.0.0.1:30000")
    pool = _pool(monkeypatch, [client.wire], client_cls=SGLangWeightSyncClient)
    _push(pool, _tensors(0))
    first = client.wire.chunk_names

    _push(pool, _tensors(1))

    assert client.wire.streamed == [] and client.wire.chunk_names == first + first


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
