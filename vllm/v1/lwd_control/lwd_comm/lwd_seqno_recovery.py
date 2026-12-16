# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thread-safe control-seqno reordering and bounded interval recovery."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from vllm.config.lwd import LwdConnectionId
from vllm.lwd_logger import lwd_logger

LWD_MAX_CONTROL_GAP = 256


@dataclass
class _LwdControlStream:
    epoch: int = 0
    next_seqno: int = 0
    pending: dict[int, Any] = field(default_factory=dict)
    discarded: set[int] = field(default_factory=set)
    query_start: int | None = None
    query_end: int | None = None
    deadline: float | None = None
    querying: bool = False


@dataclass(frozen=True)
class LwdDiscardResult:
    """Seqnos actually discarded and controls released by one interval commit."""

    discarded: list[int] = field(default_factory=list)
    ready: list[Any] = field(default_factory=list)


class LwdSeqnoRecovery:
    """Recover a whole observed hole without waiting once per missing seqno.

    The watchdog only sends metadata queries and schedules an engine-side
    forced discard. The engine remains the sole writer of scheduler state.
    """

    def __init__(
        self,
        channel: str,
        send_query: Callable[[LwdConnectionId, int, int, int], None],
        discard: Callable[[LwdConnectionId, int, int, int, str], None],
        reset: Callable[[LwdConnectionId, str], None],
        *,
        gap_timeout_s: float = 5.0,
        query_timeout_s: float = 2.0,
        max_pending: int = 256,
    ) -> None:
        self._channel = channel
        self._send_query = send_query
        self._discard = discard
        self._reset = reset
        self._gap_timeout_s = gap_timeout_s
        self._query_timeout_s = query_timeout_s
        self._max_pending = max_pending
        self._streams: dict[LwdConnectionId, _LwdControlStream] = {}
        self._cond = threading.Condition()
        self._stopped = False
        self._thread = threading.Thread(
            target=self._watchdog, name=f"lwd-{channel}-control-timeout", daemon=True
        )
        self._thread.start()

    @property
    def pending(self) -> bool:
        with self._cond:
            return any(stream.pending for stream in self._streams.values())

    def accept(
        self, connection: LwdConnectionId, seqno: int, payload: Any
    ) -> list[Any]:
        """Return controls now safe to schedule; never execute a future batch."""
        with self._cond:
            stream = self._streams.setdefault(connection, _LwdControlStream())
            if seqno < stream.next_seqno or seqno in stream.discarded:
                return []
            if seqno > stream.next_seqno:
                if seqno - stream.next_seqno > LWD_MAX_CONTROL_GAP:
                    self._reset_async(connection, "control gap limit exceeded")
                    return []
                stream.pending.setdefault(seqno, payload)
                if len(stream.pending) > self._max_pending:
                    self._reset_async(connection, "pending control limit exceeded")
                    return []
                if stream.query_start is None:
                    stream.query_start = stream.next_seqno
                    stream.query_end = seqno
                    stream.deadline = time.monotonic() + self._gap_timeout_s
                    stream.querying = False
                    self._cond.notify_all()
                elif not stream.querying:
                    stream.query_end = min(stream.pending)
                return []
            ready = [payload]
            stream.next_seqno += 1
            while stream.next_seqno in stream.pending:
                ready.append(stream.pending.pop(stream.next_seqno))
                stream.next_seqno += 1
            self._rearm_locked(stream)
            return ready

    def valid_response(
        self, connection: LwdConnectionId, epoch: int, start: int, end: int
    ) -> bool:
        """Accept only the response for the currently outstanding interval."""
        with self._cond:
            stream = self._streams.get(connection)
            return bool(
                stream is not None
                and stream.epoch == epoch
                and stream.querying
                and stream.query_start == start
                and stream.query_end == end
                and stream.next_seqno == start
            )

    def discard_range(
        self, connection: LwdConnectionId, start: int, end: int, epoch: int
    ) -> LwdDiscardResult:
        """Commit every still-missing seqno in [start, end) atomically."""
        with self._cond:
            stream = self._streams.get(connection)
            if (
                stream is None
                or epoch != stream.epoch
                or start != stream.next_seqno
                or end <= start
            ):
                return LwdDiscardResult()
            if end - start > LWD_MAX_CONTROL_GAP:
                self._reset_async(connection, "discard interval limit exceeded")
                return LwdDiscardResult()
            discarded: list[int] = []
            ready: list[Any] = []
            while stream.next_seqno < end:
                seqno = stream.next_seqno
                pending = stream.pending.pop(seqno, None)
                if pending is None:
                    stream.discarded.add(seqno)
                    discarded.append(seqno)
                else:
                    ready.append(pending)
                stream.next_seqno += 1
            while stream.next_seqno in stream.pending:
                ready.append(stream.pending.pop(stream.next_seqno))
                stream.next_seqno += 1
            self._rearm_locked(stream)
            return LwdDiscardResult(discarded, ready)

    def next_expected(self, connection: LwdConnectionId) -> int:
        with self._cond:
            return self._streams.setdefault(connection, _LwdControlStream()).next_seqno

    def response_epoch(self, connection: LwdConnectionId) -> int:
        with self._cond:
            return self._streams.setdefault(connection, _LwdControlStream()).epoch

    def reset(self, connection: LwdConnectionId) -> None:
        with self._cond:
            stream = self._streams.setdefault(connection, _LwdControlStream())
            stream.epoch += 1
            stream.next_seqno = 0
            stream.pending.clear()
            stream.discarded.clear()
            stream.query_start = None
            stream.query_end = None
            stream.deadline = None
            stream.querying = False

    def _rearm_locked(self, stream: _LwdControlStream) -> None:
        stream.query_start = None
        stream.query_end = None
        stream.deadline = None
        stream.querying = False
        if stream.pending:
            stream.query_start = stream.next_seqno
            stream.query_end = min(stream.pending)
            stream.deadline = time.monotonic() + self._gap_timeout_s
        self._cond.notify_all()

    def _reset_async(self, connection: LwdConnectionId, reason: str) -> None:
        try:
            self._reset(connection, reason)
        except Exception:
            lwd_logger.exception("[LWD] %s control reset failed", self._channel)

    def _force_discard(
        self,
        connection: LwdConnectionId,
        epoch: int,
        start: int,
        end: int,
        reason: str,
    ) -> None:
        try:
            self._discard(connection, epoch, start, end, reason)
        except Exception:
            lwd_logger.exception(
                "[LWD] %s forced discard scheduling failed", self._channel
            )

    def _watchdog(self) -> None:
        while not self._stopped:
            actions: list[tuple[LwdConnectionId, int, int, int, str | None]] = []
            with self._cond:
                if not self._streams:
                    self._cond.wait(timeout=0.5)
                    continue
                now = time.monotonic()
                nearest = now + 0.5
                for connection, stream in tuple(self._streams.items()):
                    if (
                        stream.deadline is None
                        or stream.query_start is None
                        or stream.query_end is None
                    ):
                        continue
                    nearest = min(nearest, stream.deadline)
                    if stream.deadline > now:
                        continue
                    start, end = stream.query_start, stream.query_end
                    if stream.querying:
                        stream.deadline = None
                        stream.querying = False
                        actions.append(
                            (
                                connection,
                                stream.epoch,
                                start,
                                end,
                                "metadata query timeout",
                            )
                        )
                        continue
                    stream.querying = True
                    stream.deadline = now + self._query_timeout_s
                    actions.append((connection, stream.epoch, start, end, None))
                if not actions:
                    self._cond.wait(timeout=max(0.01, nearest - now))
            for connection, epoch, start, end, failure in actions:
                if failure is not None:
                    lwd_logger.error(
                        "[LWD] %s metadata query timeout conn=%s epoch=%d "
                        "range=[%d,%d); forcing local discard",
                        self._channel,
                        connection,
                        epoch,
                        start,
                        end,
                    )
                    self._force_discard(connection, epoch, start, end, failure)
                    continue
                try:
                    self._send_query(connection, epoch, start, end)
                except Exception as exc:
                    lwd_logger.exception("[LWD] %s seqno query failed", self._channel)
                    self._force_discard(
                        connection,
                        epoch,
                        start,
                        end,
                        f"metadata query send failed: {exc!r}",
                    )

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._streams.clear()
            self._cond.notify_all()
