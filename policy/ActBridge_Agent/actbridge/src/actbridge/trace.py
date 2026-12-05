"""Append-only JSONL traces. The trainer and reports read these files."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


_WRITE_LOCK = threading.Lock()  # batched evaluation writes one trace from several threads


class JsonlTrace:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, durable: bool = False, **record: Any) -> None:
        """Append one record; `durable` also syncs it to disk before returning, for a record written just before
        the process is stopped (on the network volume an unsynced append was lost when the policy server exited)."""
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        line = json.dumps(jsonable(record), ensure_ascii=False) + "\n"
        with _WRITE_LOCK, self.path.open("a", encoding="utf-8") as output:
            output.write(line)
            if durable:
                output.flush()
                os.fsync(output.fileno())
