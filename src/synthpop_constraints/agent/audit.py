"""An append-only, hash-chained audit log.

Every event (model request and response, tool call, validation, question, answer, approval,
export) is a JSON object with the hash of the previous event. Changing or removing an event
breaks the chain, which :func:`verify_chain` detects. Optionally mirrored to a JSONL file.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def canonical_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON form of ``obj``."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class AuditLog:
    def __init__(self, path: str | Path | None = None, events: list[dict[str, Any]] | None = None):
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = list(events or [])

    def record(self, kind: str, actor: str, **payload: Any) -> str:
        """Append an event; returns its id (``e<number>``)."""
        prev = self.events[-1]["hash"] if self.events else "0" * 64
        event = {"id": f"e{len(self.events) + 1}", "at": now(), "kind": kind, "actor": actor,
                 "payload": json.loads(json.dumps(payload, ensure_ascii=False, default=str)), "prev": prev}
        event["hash"] = canonical_hash({k: v for k, v in event.items() if k != "hash"})
        self.events.append(event)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event["id"]

    def of_kind(self, *kinds: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] in kinds]


def verify_chain(events: list[dict[str, Any]]) -> bool:
    """``True`` if no event was changed, removed or reordered."""
    prev = "0" * 64
    for e in events:
        if e["prev"] != prev or canonical_hash({k: v for k, v in e.items() if k != "hash"}) != e["hash"]:
            return False
        prev = e["hash"]
    return True
