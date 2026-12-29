"""Adds a batch to the ledger's records."""
from __future__ import annotations


class InvalidBatch(ValueError):
    """The batch holds a record the ledger cannot accept."""


def apply_batch(records: list[dict], batch: dict) -> tuple[list[dict], dict]:
    """The records after the batch, and how many of its records were accepted and skipped."""
    for record in batch["records"]:
        if not isinstance(record.get("amount"), int):
            raise InvalidBatch(f"record {record.get('id')!r} has no whole amount")
    held = {f"{record['batch_id']}\n{record['id']}": record for record in records}
    for record in batch["records"]:
        entry = {"batch_id": batch["batch_id"], "id": record["id"], "amount": record["amount"]}
        held.setdefault(f"{batch['batch_id']}\n{record['id']}", entry)
    accepted = len(held) - len(records)
    return list(held.values()), {"accepted": accepted, "skipped": len(batch["records"]) - accepted}
