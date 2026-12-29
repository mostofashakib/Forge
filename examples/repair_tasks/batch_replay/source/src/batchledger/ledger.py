"""The ledger file: every accepted record, in order."""
from __future__ import annotations

import json
import os
from pathlib import Path


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text())["records"]


def save(path: Path, records: list[dict]) -> None:
    """Replace the file in one step, so a crash leaves the old ledger or the new one."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps({"records": records}))
    os.replace(temporary, path)
