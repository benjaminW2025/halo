"""A push declared ahead from the manifest of the previous one: every server takes the whole push as one update request,
and each tensor is copied once, as it arrives, into its place in one of the rolling wire buffers the request is cut
into. The engine loads one buffer while the next arrives, and the trainer holds those buffers alone."""

import logging
from collections.abc import Sequence

import torch

from halo.env import weight_sync_streamed_push
from halo.weight_sync.chunking import ManifestEntry, plan_wire_buffers, validate_pushed_param
from halo.weight_sync.transport.packed_broadcast import PACKED_BUFFER_BYTES, PACKED_NUM_BUFFERS
from halo.weight_sync.update_stream import UpdateStream

logger = logging.getLogger(__name__)


class StreamedPush:
    """One push into every stream of ``streams``, which must send the tensors of ``manifest`` in its order. A tensor
    that differs from its entry raises before it is copied; past the first, the request is declared, and the raise
    leaves the engines unservable, as a failed chunk does."""

    def __init__(self, manifest: Sequence[ManifestEntry], device: torch.device, streams: Sequence[UpdateStream]):
        self._manifest = manifest
        self._device = device
        self._streams = streams
        self._buffers = plan_wire_buffers(manifest, PACKED_BUFFER_BYTES)
        self._buffer_of: list[int] = []
        self._offset_of: list[int] = []
        sizes = []
        for index, entries in enumerate(self._buffers):
            offset = 0
            for entry in entries:
                self._buffer_of.append(index)
                self._offset_of.append(offset)
                offset += manifest[entry].nbytes
            sizes.append(offset)
        self._sizes = sizes
        self._index_of = {entry.name: index for index, entry in enumerate(manifest)}
        # Entries built in their place on the wire, by index, with the address :meth:`slot` handed out.
        self._placed: dict[int, int] = {}
        self._slots: list[torch.Tensor] = []
        # Per slot, the events the sends of the buffer it last carried retire on, which its next buffer waits for.
        self._readers: list[list[torch.cuda.Event]] = [[] for _ in range(PACKED_NUM_BUFFERS)]
        self._position = 0

    def add(self, name: str, weights: torch.Tensor) -> None:
        """Copy ``weights`` into its place on the wire, declaring the push first and sending each buffer it completes.
        The copy is queued on the current stream, so the caller may reuse ``weights`` after it."""
        validate_pushed_param(name, weights)
        if self._position >= len(self._manifest):
            raise RuntimeError(
                f"Weight-sync push sent {name!r} past the {len(self._manifest)} tensors its manifest declared: a push "
                f"must send the tensors of the one before it, in the same order."
            )
        expected = self._manifest[self._position]
        if ManifestEntry.of(name, weights) != expected:
            raise RuntimeError(
                f"Weight-sync push sent {name!r} ({weights.dtype}, {tuple(weights.shape)}) where its manifest declared "
                f"{expected.name!r} ({expected.dtype}, {expected.shape}), tensor {self._position} of "
                f"{len(self._manifest)}: a push must send the tensors of the one before it, in the same order."
            )
        if self._position == 0:
            self._open()
        buffer, offset = self._buffer_of[self._position], self._offset_of[self._position]
        slot = self._slots[buffer % PACKED_NUM_BUFFERS]
        caller = torch.cuda.current_stream(self._device) if self._device.type == "cuda" else None
        if offset == 0 and caller is not None:
            for read in self._readers[buffer % PACKED_NUM_BUFFERS]:
                caller.wait_event(read)
        if self._placed.pop(self._position, None) != weights.data_ptr():
            source = weights.detach().reshape(-1).view(torch.uint8)
            slot[offset : offset + source.numel()].copy_(source, non_blocking=True)
        self._position += 1
        if self._position == self._buffers[buffer].stop:
            self._send(buffer, caller)

    def slot(self, name: str, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor | None:
        """The place on the wire of declared tensor ``name``, for its producer to build it there and :meth:`add` it
        without a copy; ``None`` where its buffer's slot still carries an unsent one, or before the push opened. The
        current stream waits for the slot's last sends."""
        index = self._index_of.get(name)
        if not self._slots or index is None or index < self._position:
            return None
        if self._manifest[index] != ManifestEntry(name, dtype, tuple(shape)):
            return None
        buffer, offset = self._buffer_of[index], self._offset_of[index]
        if buffer >= self._buffer_of[self._position] + PACKED_NUM_BUFFERS or offset % dtype.itemsize:
            return None
        if self._device.type == "cuda":
            caller = torch.cuda.current_stream(self._device)
            for read in self._readers[buffer % PACKED_NUM_BUFFERS]:
                caller.wait_event(read)
        nbytes = self._manifest[index].nbytes
        place = self._slots[buffer % PACKED_NUM_BUFFERS][offset : offset + nbytes].view(dtype).view(shape)
        self._placed[index] = place.data_ptr()
        return place

    def require_complete(self) -> None:
        """Raise unless every declared tensor was sent."""
        if self._position != len(self._manifest):
            missing = self._manifest[self._position].name
            raise RuntimeError(
                f"Weight-sync push ended after {self._position} of the {len(self._manifest)} tensors its manifest "
                f"declared, first missing {missing!r}: a push must send the tensors of the one before it."
            )

    def _open(self) -> None:
        """Declare the push on every stream and take the wire buffers, the largest buffer each."""
        size = max(self._sizes)
        slots = min(PACKED_NUM_BUFFERS, len(self._sizes))
        self._slots = [torch.empty(size, dtype=torch.uint8, device=self._device) for _ in range(slots)]
        for stream in self._streams:
            stream.open_streamed_update(self._manifest)
        logger.debug(f"Streaming {len(self._manifest)} tensors in {len(self._buffers)} buffers of up to {size} B")

    def _send(self, buffer: int, caller: torch.cuda.Stream | None) -> None:
        ready = None
        if caller is not None:
            ready = torch.cuda.Event()
            ready.record(caller)
        wire = self._slots[buffer % PACKED_NUM_BUFFERS][: self._sizes[buffer]]
        self._readers[buffer % PACKED_NUM_BUFFERS] = [
            read
            for stream in self._streams
            if (read := stream.send_streamed_buffer(wire, ready=ready, index=buffer)) is not None
        ]


class DeclaredPushes:
    """A sender's pushes: each that starts with the first tensor of the last complete one is declared ahead from it
    and streamed (:class:`StreamedPush`); any other goes chunked and records its tensors for the next."""

    def __init__(self) -> None:
        self._manifest: list[ManifestEntry] | None = None
        self._recording: list[ManifestEntry] = []
        self._streamed: StreamedPush | None = None

    @property
    def streams_next_push(self) -> bool:
        """Whether the next push is declared ahead, should it start with the last one's first tensor."""
        return self._manifest is not None and weight_sync_streamed_push()

    def send(self, name: str, weights: torch.Tensor, device: torch.device, streams: Sequence[UpdateStream]) -> bool:
        """Stream ``weights`` into ``streams`` when this push is declared ahead and return True; else record it for the
        next push and return False, the caller sending it chunked."""
        if self._streamed is None and not self._recording and self.streams_next_push:
            # A push that starts off the manifest goes chunked and records its own, as nothing is declared yet.
            if self._manifest[0] == ManifestEntry.of(name, weights):
                self._streamed = StreamedPush(self._manifest, device, streams)
            else:
                self._manifest = None
        if self._streamed is not None:
            self._streamed.add(name, weights)
            return True
        self._recording.append(ManifestEntry.of(name, weights))
        return False

    def wire_slot(self, name: str, shape: torch.Size, dtype: torch.dtype) -> torch.Tensor | None:
        """Where a streamed push would copy ``name`` (:meth:`StreamedPush.slot`); ``None`` outside one."""
        return None if self._streamed is None else self._streamed.slot(name, shape, dtype)

    def require_complete(self) -> None:
        """Raise unless a streamed push sent every declared tensor; before the close."""
        if self._streamed is not None:
            self._streamed.require_complete()

    def complete(self, *, keep: bool) -> None:
        """End a push that closed: a chunked one's tensors become the manifest when ``keep``."""
        recorded = self._recording
        self._recording, self._streamed = [], None
        if recorded and keep:
            self._manifest = recorded

    def reset(self) -> None:
        """Forget every push after a failed one, which may have sent tensors its manifest did not hold."""
        self._manifest, self._recording, self._streamed = None, [], None
