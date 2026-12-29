"""How many tokens an agent has used. One answer without a count makes the total unknown."""
from __future__ import annotations


class TokenCount:
    def __init__(self) -> None:
        self.total: int | None = 0

    def add(self, usage: object, *fields: str) -> None:
        """Add the named counts of one response's usage block."""
        found = [getattr(usage, field, None) for field in fields]
        counts = [count for count in found if isinstance(count, int)]
        if self.total is None or len(counts) < len(fields):
            self.total = None
        else:
            self.total += sum(counts)
