# batchledger

A ledger that records batches of payments sent by an unreliable client.

    PYTHONPATH=src python -m batchledger apply LEDGER BATCH
    PYTHONPATH=src python -m batchledger show LEDGER

`LEDGER` and `BATCH` are JSON file paths. A batch looks like this:

    {"batch_id": "b1", "records": [{"id": "r1", "amount": 5}]}

`apply` prints how many records it accepted and skipped. `show` prints every
record in the order it was accepted, and the total amount.

## Rules

- A record is identified by its batch id and its own id together. The same
  record id in two batches names two records.
- A client that loses its connection sends the batch again. The second copy
  holds some records the ledger already has, and sometimes records it does not.
- A record the ledger already has is skipped. It keeps its first amount, even
  when the second copy carries another one.
- A record the ledger does not have is accepted, whatever batch it arrives in.
- An id repeated inside one batch counts once. The first one wins.
- A batch with an invalid record is refused with exit code 2 and changes nothing.

Run the tests with `PYTHONPATH=src python -m unittest discover -s tests`.
