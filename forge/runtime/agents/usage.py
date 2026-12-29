"""How many tokens an agent has used. One answer without a count makes the total unknown."""
from __future__ import annotations


class TokenCount:
    def __init__(self) -> None:
        self.total: int | None = 0

    def add(self, usage: object, *fields: str) -> None:
        """Add the named counts of one response's usage block."""
        counts = [getattr(usage, field, None) for field in fields]
        if self.total is None or not all(isinstance(count, int) for count in counts):
            self.total = None
        else:
            self.total += sum(counts)
