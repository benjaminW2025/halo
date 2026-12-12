"""One weight update streamed to rollout servers, shared by a single server's client and by a group of servers: the chunk
buffer and the open, send and close of an update, over the engine steps a subclass supplies."""

import contextlib
import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import NoReturn

import torch

from halo.weight_sync.chunking import ManifestEntry, declared_co_load_groups, split_co_loaded
from halo.weight_sync.clients.server_calls import AsyncCall, wait_for_calls
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S

logger = logging.getLogger(__name__)

# How long past its own chunk deadline a chunk sent beside the caller may take: the 30 s drain of a failed chunk.
_SENT_CHUNK_GRACE_S = 30.0


class UpdateStream(ABC):
    """Snapshots buffered by reference, cut into chunks and sent into an update that opens with the first chunk and
    closes with the tail. A fact declared by annotation alone has no default, so a subclass that leaves one out fails
    by name where it is read. A client declares these on its class; a group, which wraps whichever backend its servers
    run, sets them on the instance."""

    BACKEND_NAME: str
    # Per-module parameter suffixes the engine's loader takes only together, so they ride one chunk.
    CO_LOADED_PARAM_GROUPS: tuple[tuple[str, ...], ...] = ()
    # Whether the engine takes a whole push as one request streamed in packed buffers (:class:`StreamedPush`).
    STREAMS_DECLARED_PUSH = False

    def __init__(self) -> None:
        # Set once an interrupted sync left the engine unservable; every later sync is refused with it.
        self._unusable_reason: str | None = None
        self._reset_buffer_state()

    @abstractmethod
    def _start_engine_update(self) -> None:
        """Quiesce the engine(s) and open their update; a failure leaves nothing paused and the sync replayable."""

    @abstractmethod
    def _broadcast_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> None:
        """Declare and broadcast one chunk, returning once the engine(s) have it; ``final`` marks the last."""

    @abstractmethod
    def _finish_engine_update(self, tail: list[tuple[str, torch.Tensor]]) -> None:
        """Send ``tail`` (possibly empty) as the final chunk and end the update's session."""

    def _declare_streamed(self, entries: Sequence[ManifestEntry]) -> list[AsyncCall]:
        """Start every engine's receive of ``entries`` as one request; the calls end once each has loaded them."""
        raise RuntimeError(f"{self.BACKEND_NAME} takes no streamed push (STREAMS_DECLARED_PUSH is unset).")

    def send_wire_buffer(
        self, buffer: torch.Tensor, *, ready: torch.cuda.Event | None, index: int
    ) -> torch.cuda.Event | None:
        """Queue wire buffer ``index`` of a declared request once ``ready``; returns the event its read retires on."""
        raise RuntimeError(f"{self.BACKEND_NAME} takes no streamed push (STREAMS_DECLARED_PUSH is unset).")

    def _fail_streamed(self, error: BaseException, declared: list[AsyncCall]) -> NoReturn:
        """Raise ``error``, or an engine's own failure on ``declared``, once the engines are marked unusable."""
        raise error

    @abstractmethod
    def _mark_unusable(self) -> None:
        """Refuse every later sync and leave the engine(s) paused, as they hold neither policy. Idempotent."""

    @abstractmethod
    def resume_engine(self) -> None:
        """Lift the pause after a sync; never raises on a server failure, which must not mask the real error."""

    @abstractmethod
    def require_resumed(self) -> None:
        """Raise when the pause stayed after a good push, as every rollout would then queue."""

    @abstractmethod
    def abort_weight_update(self) -> None:
        """Drop the buffer and close an update the sync cannot finish; never raises. Once a chunk went out the
        engine(s) hold neither policy and stay paused."""

    @abstractmethod
    def close_communicator(self, *, at_exit: bool = False) -> None:
        """Close an interrupted update, lift the pause and release the transport; ``at_exit`` is the exit hook's call."""

    @property
    def buffered_bytes(self) -> int:
        """Bytes buffered for the next chunk, members held for a co-load partner included."""
        return self._buffered_bytes

    @property
    def can_replay_sync(self) -> bool:
        """False once a chunk is on the wire: the trainer keeps no copy, so a replay would send only the tail."""
        return self._chunks_sent == 0

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None:
        """Narrow the co-load groups to the members the pushed model's modules declare."""
        self._co_load_groups = declared_co_load_groups(self.CO_LOADED_PARAM_GROUPS, module_names)

    def buffer_param(self, name: str, snapshot: torch.Tensor) -> None:
        """Buffer a snapshot by reference for the next chunk; a pool shares it across streams, read-only."""
        self._param_buffer.append((name, snapshot))
        self._buffered_bytes += snapshot.nbytes
        if snapshot.is_cuda:
            # Re-recorded per param on the copy's own stream, so the newest record covers every copy before it.
            if self._snapshot_event is None:
                self._snapshot_event = torch.cuda.Event()
            self._snapshot_event.record(torch.cuda.current_stream(snapshot.device))

    def drain_param_buffer(self) -> list[tuple[str, torch.Tensor]]:
        buffered = self._param_buffer
        self._param_buffer = []
        self._buffered_bytes = 0
        return buffered

    def complete_snapshots(self) -> None:
        """Wait on the newest copy's event; a device synchronize would also wait on every server's broadcasts."""
        if self._snapshot_event is not None:
            self._snapshot_event.synchronize()

    def flush_chunk(self) -> None:
        """Send what is buffered as one chunk into the open update; an incomplete co-load group stays buffered. The send
        runs beside the caller, who gathers the next chunk while the engine loads this one, and its failure raises at
        the next flush or at the close. The next chunk is declared only once this one is answered, so the engine
        receives the chunks in order."""
        chunk, held = split_co_loaded(self._param_buffer, self._co_load_groups)
        if not chunk:
            return
        # Completed before the quiesce, so a sticky CUDA error here leaves the engine serving.
        self.complete_snapshots()
        self._open_update()
        self.await_sent_chunk()
        # Until it is answered the first chunk is kept: a sync that fails before any chunk landed is replayed whole by
        # the reconnect path, which re-sends what is buffered.
        self._unanswered = None if self._chunks_sent else chunk
        self._sent_chunk = AsyncCall(lambda: self._transmit_chunk_on_its_device(chunk), name="weight-sync chunk")
        self._param_buffer = held
        self._buffered_bytes = sum(snapshot.nbytes for _, snapshot in held)

    def send_alone(self, name: str, snapshot: torch.Tensor) -> None:
        """Send ``snapshot`` as a chunk of its own ahead of the buffered snapshots, which stay buffered (see
        :func:`rides_alone`); a co-load partner it waits for keeps it buffered too."""
        pending, pending_bytes = self._param_buffer, self._buffered_bytes
        self._param_buffer, self._buffered_bytes = [], 0
        self.buffer_param(name, snapshot)
        try:
            self.flush_chunk()
        finally:
            self._param_buffer = pending + self._param_buffer
            self._buffered_bytes += pending_bytes

    def open_streamed_update(self, entries: Sequence[ManifestEntry]) -> None:
        """Open the update and declare all of ``entries`` as one request, whose bytes :meth:`send_streamed_buffer`
        streams. From the declare on the engine waits in its receive, so the sync can no longer be replayed."""
        self._open_update()
        self._streamed = self._declare_streamed(entries)
        self._chunks_sent += 1

    def send_streamed_buffer(
        self, buffer: torch.Tensor, *, ready: torch.cuda.Event | None, index: int
    ) -> torch.cuda.Event | None:
        """Queue wire buffer ``index`` of the declared request once ``ready`` passed; returns the event its read retires
        on. An engine whose request already ended, which it does only on a failure, fails the push here."""
        ended = [call for call in self._streamed if not call.is_alive()]
        if ended:
            self._fail_streamed(
                RuntimeError(f"a {self.BACKEND_NAME} server ended its streamed update before buffer {index} was sent"),
                self._streamed,
            )
        try:
            return self.send_wire_buffer(buffer, ready=ready, index=index)
        except BaseException as e:
            self._fail_streamed(e, self._streamed)

    def _await_streamed(self) -> None:
        """Wait for every engine to load the streamed request."""
        declared, self._streamed = self._streamed, []
        if not declared:
            return
        try:
            if len(declared) == 1:
                declared[0].wait(timeout=CHUNK_SYNC_TIMEOUT_S)
            else:
                wait_for_calls(declared, timeout=CHUNK_SYNC_TIMEOUT_S)
        except BaseException as e:
            self._fail_streamed(e, declared)

    def await_sent_chunk(self) -> None:
        """Wait for the chunk sent beside the caller and raise its failure; a chunk still running past its deadline
        leaves the engine unservable."""
        sending, self._sent_chunk = self._sent_chunk, None
        unanswered, self._unanswered = self._unanswered, None
        if sending is None:
            return
        try:
            sending.wait(timeout=CHUNK_SYNC_TIMEOUT_S + _SENT_CHUNK_GRACE_S)
        except TimeoutError:
            self._mark_unusable()
            raise
        except BaseException:
            if unanswered is not None and not self._chunks_sent:
                # Nothing landed, so the sync can still replay: the first chunk goes back ahead of what followed it.
                self._param_buffer = unanswered + self._param_buffer
                self._buffered_bytes = sum(snapshot.nbytes for _, snapshot in self._param_buffer)
            raise

    def finish_weight_update(self) -> None:
        """Send the tail chunk, close the update and resume the engine(s); no-op if nothing was buffered."""
        self._await_opening()
        if not self._param_buffer and not self._update_open:
            return
        self._await_streamed()
        self.await_sent_chunk()
        # A group still incomplete at the tail never completes, and the engine drops a lone half silently.
        _, held = split_co_loaded(self._param_buffer, self._co_load_groups)
        if held:
            raise RuntimeError(
                f"the weight sync ended with co-loaded parameters missing their partners: "
                f"{[name for name, _ in held]}. The {self.BACKEND_NAME} loader discards a half that "
                f"arrives on its own, so this update cannot be closed as complete."
            )
        self._open_update()
        self._close_update(self._param_buffer)
        self.drain_param_buffer()  # only once the tail landed
        # A later failure before the next open concerns an engine this sync finished with.
        self._chunks_sent = 0

    def _reset_buffer_state(self) -> None:
        self._param_buffer: list[tuple[str, torch.Tensor]] = []
        self._buffered_bytes = 0
        self._co_load_groups = self.CO_LOADED_PARAM_GROUPS
        self._update_open = False
        # Non-zero means the engine is partly rewritten.
        self._chunks_sent = 0
        self._sent_chunk: AsyncCall | None = None
        self._opening: AsyncCall | None = None
        self._unanswered: list[tuple[str, torch.Tensor]] | None = None
        # The requests of a streamed push, one per engine, until they are answered.
        self._streamed: list[AsyncCall] = []
        self._snapshot_event: torch.cuda.Event | None = None

    def open_update_ahead(self) -> None:
        """Start quiescing the engine(s) and opening the update beside the caller's first gather; the first chunk, the
        close or an abort waits for it. A sync already open, opening or refused is left to the first chunk."""
        if self._update_open or self._opening is not None or self._unusable_reason is not None:
            return
        self._opening = AsyncCall(self._open_update_now, name="weight-update open")

    def _await_opening(self) -> None:
        """Wait for :meth:`open_update_ahead`'s open and raise its failure."""
        opening, self._opening = self._opening, None
        if opening is not None:
            opening.wait(timeout=CHUNK_SYNC_TIMEOUT_S)

    def _open_update(self) -> None:
        self._await_opening()
        if self._update_open:
            return
        self._open_update_now()

    def _open_update_now(self) -> None:
        if self._unusable_reason is not None:
            raise RuntimeError(self._unusable_reason)
        # Before the engine is touched, so a failure to open leaves the sync replayable.
        self._chunks_sent = 0
        self._start_engine_update()
        self._update_open = True

    def settle_background_calls(self) -> None:
        """Wait out the open and the chunk running beside the caller before an abort touches the update; never raises,
        as the caller is already failing."""
        for settle, what in ((self._await_opening, "update open"), (self.await_sent_chunk, "chunk in flight")):
            try:
                settle()
            except Exception as e:
                logger.warning(f"The weight-sync {what} failed too: {e}")

    def _transmit_chunk_on_its_device(self, chunk: list[tuple[str, torch.Tensor]]) -> None:
        """:meth:`_transmit_chunk` from the sender thread, on the device the snapshots sit on."""
        device = chunk[0][1].device
        with torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext():
            self._transmit_chunk(chunk)

    def _transmit_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool = False) -> None:
        """Put one chunk on the wire, counting it and disowning the engine when it fails mid-update."""
        if not chunk:
            return
        try:
            self._broadcast_chunk(chunk, final)
        except BaseException:
            # Marked before the close's finally would resume the engine.
            if self._chunks_sent:
                self._mark_unusable()
            raise
        self._chunks_sent += 1

    def _close_update(self, tail: list[tuple[str, torch.Tensor]]) -> None:
        """Send the final chunk, close the update and resume, whatever the tail does. ``_chunks_sent`` stays, so a
        failed close still reports the sync unreplayable."""
        snapshot_error: Exception | None = None
        try:
            self.complete_snapshots()
        except Exception as e:
            # Only the close can end the open update. The tail goes, as its copies may not have landed.
            logger.error(f"Weight-sync snapshots did not complete: {e}")
            snapshot_error, tail = e, []
            if self._chunks_sent:
                # Dropping the tail after earlier chunks landed leaves a mixed model, as a failed chunk does.
                self._mark_unusable()
        try:
            self._finish_engine_update(tail)
        except BaseException:
            # A close that failed after chunks landed leaves the reload unfinished: the pause stays, as for a failed
            # chunk, and is marked before the finally would lift it.
            if self._chunks_sent:
                self._mark_unusable()
            raise
        finally:
            self._update_open = False
            self.resume_engine()
        if snapshot_error is not None:
            raise snapshot_error
        self.require_resumed()
