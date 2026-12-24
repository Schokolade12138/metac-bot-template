"""Running total of the Claude spend, kept in a small file between runs.

The workflow carries the file from run to run in the Actions cache and names it in
BOT_SPEND_FILE. Without that variable nothing is recorded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def _ledger_path() -> Path | None:
    name = (os.getenv("BOT_SPEND_FILE") or "").strip()
    return Path(name) if name else None


def read_ledger() -> float:
    path = _ledger_path()
    if path is None or not path.exists():
        return 0.0
    return float(json.loads(path.read_text(encoding="utf-8"))["usd"])


def add_to_ledger(usd: float) -> None:
    path = _ledger_path()
    if path is None:
        return
    total = read_ledger() + usd
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"usd": round(total, 4)}), encoding="utf-8")
