"""Append privacy-conscious structured workflow events as JSON Lines."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_PATH = ROOT / "data" / "core" / "logs" / "udahub.jsonl"


def log_event(
    event: str,
    *,
    log_path: Path | str = DEFAULT_LOG_PATH,
    **fields: Any,
) -> None:
    """Write one searchable event; callers must not pass ticket text or emails."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    with path.open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
