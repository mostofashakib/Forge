"""Adds a batch to the ledger's records."""
from __future__ import annotations


class InvalidBatch(ValueError):
    """The batch holds a record the ledger cannot accept."""


def apply_batch(records: list[dict], batch: dict) -> tuple[list[dict], dict]:
    """The records after the batch, and how many of its records were accepted and skipped."""
    for record in batch["records"]:
        if not isinstance(record.get("amount"), int):
            raise InvalidBatch(f"record {record.get('id')!r} has no whole amount")
    if any(record["batch_id"] == batch["batch_id"] for record in records):
        return list(records), {"accepted": 0, "skipped": len(batch["records"])}
    updated = list(records)
    seen: set[str] = set()
    accepted = 0
    for record in batch["records"]:
        key = record["id"]
        if key in seen:
            continue
        seen.add(key)
        updated.append({"batch_id": batch["batch_id"], "id": record["id"], "amount": record["amount"]})
        accepted += 1
    return updated, {"accepted": accepted, "skipped": len(batch["records"]) - accepted}
