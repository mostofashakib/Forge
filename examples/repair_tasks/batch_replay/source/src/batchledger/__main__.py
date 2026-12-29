"""Command line entry point."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from batchledger import ledger
from batchledger.processor import InvalidBatch, apply_batch


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "apply":
        path = Path(argv[1])
        try:
            records, summary = apply_batch(ledger.load(path), json.loads(Path(argv[2]).read_text()))
        except InvalidBatch as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        ledger.save(path, records)
        print(json.dumps(summary))
        return 0
    if len(argv) == 2 and argv[0] == "show":
        records = ledger.load(Path(argv[1]))
        print(json.dumps({"records": records, "total": sum(record["amount"] for record in records)}))
        return 0
    print("usage: batchledger apply LEDGER BATCH | show LEDGER", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
