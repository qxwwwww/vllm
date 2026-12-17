# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Thread-safe, in-memory billing usage records awaiting an explicit ACK.

Record and byte limits evict the oldest records with a billing alert; a bounded
tombstone then reports the terminal ``evicted`` state to usage queries. TTL is
an alert threshold only. This module deliberately has no persistence: process
restart and strict billing durability require an external transactional outbox.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, replace
from typing import Any

from vllm.logger import init_logger
from vllm.v1.lwd_control.lwd_comm.lwd_prefix import LwdUsage

logger = init_logger(__name__)

DEFAULT_USAGE_RECORD_LIMIT = 1024
DEFAULT_USAGE_BYTE_LIMIT = 16 * 1024 * 1024
DEFAULT_USAGE_TTL_S = 300.0


def billing_alert_fields(
    *,
    reason: str,
    request_id: str,
    prefix_nonce: int,
    cloud_id: int | None,
    dp_idx: int | None,
    usage: LwdUsage | dict[str, Any] | None,
    record_state: str,
) -> dict[str, Any]:
    """Return the stable structured fields shared by all billing alerts."""
    if isinstance(usage, LwdUsage):
        usage_dict: dict[str, Any] = usage.to_openai_dict()
    elif isinstance(usage, dict):
        usage_dict = usage
    else:
        usage_dict = {}
    return {
        "reason": reason,
        "request_id": request_id,
        "prefix_nonce": prefix_nonce,
        "cloud_id": cloud_id,
        "dp_idx": dp_idx,
        "prompt_tokens": usage_dict.get("prompt_tokens"),
        "completion_tokens": usage_dict.get("completion_tokens"),
        "total_tokens": usage_dict.get("total_tokens"),
        "record_state": record_state,
    }


def log_billing_alert(fields: dict[str, Any]) -> None:
    """Emit one machine-parseable alert without suppressing its details."""
    logger.error("BILLING_ALERT %s", json.dumps(fields, sort_keys=True, default=str))


@dataclass(frozen=True)
class LwdPendingUsage:
    """One completed generation retained until the billing receiver ACKs it."""

    request_id: str
    prefix_nonce: int
    cloud_id: int
    dp_idx: int
    usage: LwdUsage | None
    finished_at: float
    published: bool = False
    estimated_bytes: int = 0
    alert_sent: bool = False
    evicted: bool = False

    @property
    def key(self) -> tuple[str, int]:
        return self.request_id, self.prefix_nonce

    @property
    def record_state(self) -> str:
        if self.evicted:
            return "evicted"
        return "published_unacked" if self.published else "publish_pending"

    def to_event(self) -> dict[str, Any]:
        return {
            "type": "usage",
            "request_id": self.request_id,
            "prefix_nonce": self.prefix_nonce,
            "cloud_id": self.cloud_id,
            "engine_index": self.dp_idx,
            "usage": self.usage,
            "record_state": self.record_state,
        }


class LwdUsageRecordStore:
    """Per-cloud-DP usage state machine.

    The engine normally calls ``put``/``take_unpublished``/``query``/``ack``
    from its own thread, while the alert thread only takes snapshots.  The
    lock also makes those operations safe for other in-process callers.
    """

    def __init__(
        self,
        cloud_id: int,
        dp_idx: int,
        *,
        record_limit: int = DEFAULT_USAGE_RECORD_LIMIT,
        byte_limit: int = DEFAULT_USAGE_BYTE_LIMIT,
        ttl_s: float = DEFAULT_USAGE_TTL_S,
    ) -> None:
        if record_limit <= 0 or byte_limit <= 0 or ttl_s <= 0:
            raise ValueError("usage record limits and TTL must be positive")
        self.cloud_id = cloud_id
        self.dp_idx = dp_idx
        self.record_limit = record_limit
        self.byte_limit = byte_limit
        self.ttl_s = ttl_s
        self._records: dict[tuple[str, int], LwdPendingUsage] = {}
        # A terminal query must remain distinguishable from an unknown request
        # after capacity eviction. Bound these snapshots independently of the
        # live record/byte budgets; they are hints, not durable billing storage.
        self._tombstones: dict[tuple[str, int], LwdPendingUsage] = {}
        self._bytes = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def put(
        self,
        request_id: str,
        prefix_nonce: int,
        prompt_tokens: int,
        completion_tokens: int | None,
        cached_tokens: int,
        *,
        now: float | None = None,
    ) -> None:
        """Record the first terminal snapshot; repeated completion is a no-op."""
        now = time.monotonic() if now is None else now
        usage = None
        if completion_tokens is not None:
            usage = LwdUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
            )
        key = (request_id, prefix_nonce)
        alerts: list[dict[str, Any]] = []
        with self._lock:
            if key in self._records or key in self._tombstones:
                return
            # This is an estimate for alerting, not a claim about allocator
            # overhead.  The request id is retained once in the record key.
            estimated_bytes = 256 + len(request_id.encode("utf-8"))
            record = LwdPendingUsage(
                request_id=request_id,
                prefix_nonce=prefix_nonce,
                cloud_id=self.cloud_id,
                dp_idx=self.dp_idx,
                usage=usage,
                finished_at=now,
                estimated_bytes=estimated_bytes,
            )
            self._records[key] = record
            self._bytes += estimated_bytes
            alerts = self._evict_over_capacity_locked(now)
            alerts.extend(self._due_alerts_locked(now, only=key))
        for fields in alerts:
            log_billing_alert(fields)

    def take_unpublished(self) -> list[LwdPendingUsage]:
        """Snapshot publish candidates without changing their retryable state."""
        with self._lock:
            return [
                replace(record)
                for record in self._records.values()
                if not record.published
            ]

    def mark_published(self, request_id: str, prefix_nonce: int) -> bool:
        """Mark a still-retained record only after its queue publish succeeds."""
        key = (request_id, prefix_nonce)
        with self._lock:
            record = self._records.get(key)
            if record is None:
                return False
            self._records[key] = replace(record, published=True)
            return True

    def query(self, request_id: str, prefix_nonce: int) -> LwdPendingUsage | None:
        key = (request_id, prefix_nonce)
        with self._lock:
            record = self._records.get(key) or self._tombstones.get(key)
            return replace(record) if record is not None else None

    def ack(self, request_id: str, prefix_nonce: int) -> bool:
        """Delete exactly one generation; an absent generation is already ACKed."""
        key = (request_id, prefix_nonce)
        with self._lock:
            record = self._records.pop(key, None)
            self._tombstones.pop(key, None)
            if record is not None:
                self._bytes -= record.estimated_bytes
            return True

    def alert_due(self, *, now: float | None = None) -> None:
        """Log overdue records and retain them until ACK or capacity eviction."""
        now = time.monotonic() if now is None else now
        with self._lock:
            alerts = self._due_alerts_locked(now)
        for fields in alerts:
            log_billing_alert(fields)

    def _evict_over_capacity_locked(self, now: float) -> list[dict[str, Any]]:
        """Enforce both hard limits, emitting one alert per evicted record."""
        alerts: list[dict[str, Any]] = []
        oldest_first = iter(
            sorted(self._records.values(), key=lambda record: record.finished_at)
        )
        while (
            len(self._records) > self.record_limit or self._bytes > self.byte_limit
        ):
            record = next(oldest_first)
            reasons: list[str] = []
            if len(self._records) > self.record_limit:
                reasons.append("capacity_records")
            if self._bytes > self.byte_limit:
                reasons.append("capacity_bytes")
            self._records.pop(record.key)
            self._bytes -= record.estimated_bytes
            self._tombstones.pop(record.key, None)
            self._tombstones[record.key] = replace(record, evicted=True)
            while len(self._tombstones) > self.record_limit:
                self._tombstones.pop(next(iter(self._tombstones)))
            fields = billing_alert_fields(
                reason=",".join(reasons),
                request_id=record.request_id,
                prefix_nonce=record.prefix_nonce,
                cloud_id=record.cloud_id,
                dp_idx=record.dp_idx,
                usage=record.usage,
                record_state=record.record_state,
            )
            fields.update(
                {
                    "evicted": True,
                    "age_s": round(max(0.0, now - record.finished_at), 3),
                    "published": record.published,
                    "retained_records": len(self._records),
                    "retained_bytes": self._bytes,
                    "record_limit": self.record_limit,
                    "byte_limit": self.byte_limit,
                    "ttl_s": self.ttl_s,
                }
            )
            alerts.append(fields)
        return alerts

    def _due_alerts_locked(
        self, now: float, *, only: tuple[str, int] | None = None
    ) -> list[dict[str, Any]]:
        alerts: list[dict[str, Any]] = []
        for key, record in self._records.items():
            if only is not None and key != only:
                continue
            if record.alert_sent:
                continue
            if now - record.finished_at < self.ttl_s:
                continue
            self._records[key] = replace(record, alert_sent=True)
            fields = billing_alert_fields(
                reason="ttl_exceeded",
                request_id=record.request_id,
                prefix_nonce=record.prefix_nonce,
                cloud_id=record.cloud_id,
                dp_idx=record.dp_idx,
                usage=record.usage,
                record_state=record.record_state,
            )
            fields.update(
                {
                    "age_s": round(max(0.0, now - record.finished_at), 3),
                    "published": record.published,
                    "retained_records": len(self._records),
                    "retained_bytes": self._bytes,
                    "record_limit": self.record_limit,
                    "byte_limit": self.byte_limit,
                    "ttl_s": self.ttl_s,
                }
            )
            alerts.append(fields)
        return alerts
