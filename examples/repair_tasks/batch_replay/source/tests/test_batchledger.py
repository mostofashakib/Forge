"""Public tests for batchledger."""
from __future__ import annotations

import unittest

from batchledger.processor import InvalidBatch, apply_batch

BATCH = {"batch_id": "b1", "records": [{"id": "r1", "amount": 5}, {"id": "r2", "amount": 7}]}


class ApplyBatch(unittest.TestCase):
    def test_a_new_batch_is_accepted_in_order(self):
        records, summary = apply_batch([], BATCH)
        self.assertEqual([record["id"] for record in records], ["r1", "r2"])
        self.assertEqual(summary, {"accepted": 2, "skipped": 0})

    def test_an_invalid_amount_is_refused(self):
        with self.assertRaises(InvalidBatch):
            apply_batch([], {"batch_id": "b1", "records": [{"id": "r1", "amount": "5"}]})

    def test_a_resent_batch_is_not_counted_twice(self):
        records, _ = apply_batch([], BATCH)
        records, summary = apply_batch(records, BATCH)
        self.assertEqual(len(records), 2)
        self.assertEqual(summary, {"accepted": 0, "skipped": 2})


if __name__ == "__main__":
    unittest.main()
