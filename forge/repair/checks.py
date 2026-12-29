"""One check: what to run, what to expect, and whether the observations meet it.

The checker compares outputs it asked for with answers the candidate never
sees. An exit code or a printed "ok" is only an observation. A wrong answer is
a failure only when the sandbox was proven healthy afterwards, otherwise the
check is inconclusive.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from forge.contracts.repair import CheckKind, CheckRecord, CheckStatus
from forge.runtime.canonical import canonical_dumps, canonical_hash


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StepSpec(_Spec):
    argv: tuple[str, ...] = Field(min_length=1)
    exit_code: int = 0
    # Compared only when the plan sets it, so a plan can expect null.
    stdout_json: Any = None

    @property
    def expects_output(self) -> bool:
        return "stdout_json" in self.model_fields_set


class Invariant(_Spec):
    """No two items of the list at `path` in the last output share the same `by` fields."""

    kind: Literal["unique"]
    path: str
    by: tuple[str, ...] = Field(min_length=1)


class CheckSpec(_Spec):
    # The id appears in reports and datasets. The description is private.
    id: str = Field(pattern=r"^[a-z][0-9]+$")
    kind: CheckKind
    description: str
    files: dict[str, Any] = Field(default_factory=dict)
    steps: tuple[StepSpec, ...] = Field(min_length=1)
    invariants: tuple[Invariant, ...] = ()

    @model_validator(mode="after")
    def _observes_something(self) -> "CheckSpec":
        if not self.invariants and not any(step.expects_output for step in self.steps):
            raise ValueError(f"check {self.id} observes nothing: give it an expected output or an invariant")
        return self


@dataclass(frozen=True)
class Observation:
    """One step as the control plane saw it from outside the sandbox."""

    ended: Literal["exited", "timed_out", "output_limit"]
    exit_code: int | None
    stdout: str
    # Whether the sandbox answered a control command after a step that went wrong.
    sandbox_healthy: bool


_LIMITS = {"timed_out": "time_limit", "output_limit": "output_limit"}


def evaluate_check(spec: CheckSpec, observations: Sequence[Observation]) -> CheckRecord:
    status, reason = _outcome(spec, observations)
    evidence = canonical_hash([vars(observation) for observation in observations]) if observations else None
    return CheckRecord(check_id=spec.id, kind=spec.kind, status=status, reason=reason, evidence_digest=evidence)


def meets(step: StepSpec, seen: Observation) -> str:
    """Why the step's observation is wrong, or an empty string."""
    if seen.ended != "exited":
        return _LIMITS[seen.ended]
    if seen.exit_code != step.exit_code:
        return "unexpected_exit"
    if step.expects_output:
        output = _json(seen.stdout)
        if output is None:
            return "malformed_output"
        if canonical_dumps(output[0]) != canonical_dumps(step.stdout_json):
            return "unexpected_output"
    return ""


def _outcome(spec: CheckSpec, observations: Sequence[Observation]) -> tuple[CheckStatus, str]:
    for step, seen in zip(spec.steps, observations):
        if not seen.sandbox_healthy:
            return "inconclusive", "sandbox_unhealthy"
        problem = meets(step, seen)
        if problem:
            return "failed", problem
    if len(observations) != len(spec.steps):
        return "inconclusive", "missing_observation"
    for invariant in spec.invariants:
        output = _json(observations[-1].stdout)
        if output is None or not _is_unique(output[0], invariant):
            return "failed", "invariant_broken"
    return "passed", ""


def _json(text: str) -> tuple[Any] | None:
    """The parsed value in a tuple, so a printed null differs from output that is not JSON."""
    try:
        value = json.loads(text)
        canonical_dumps(value)  # Output nested too deep to compare is not usable JSON either.
    except (ValueError, RecursionError):
        return None
    return (value,)


def _is_unique(output: Any, invariant: Invariant) -> bool:
    rows = output.get(invariant.path) if isinstance(output, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return False
    keys = [canonical_dumps([row.get(field) for field in invariant.by]) for row in rows]
    return len(set(keys)) == len(keys)
