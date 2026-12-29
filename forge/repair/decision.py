"""The verdict on one submission, and its reward.

Every required check must have exactly one conclusive record. Anything else is
a gap in the evidence, and a gap is never a label: the submission waits in
quarantine with no reward.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from forge.contracts.repair import CheckRecord, Correctness, Decision, Violation
from forge.contracts.types import CheckResult, RewardBreakdown, VerificationResult
from forge.reward_presets import RewardPreset
from forge.runtime.verifier_composer import VerifierComposer

# Raise a version when its rules change. Reports made under the old one are kept.
VERIFIER_VERSION = "repair-verifier/1"
SCORING_VERSION = f"{RewardPreset.BINARY_FINAL_STATE.value}/1"


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    correctness: Correctness
    evidence_complete: bool
    reasons: tuple[str, ...]


def decide(
    required: Sequence[str],
    records: Sequence[CheckRecord],
    *,
    violations: Sequence[Violation] = (),
    problems: Sequence[str] = (),
) -> Verdict:
    """The verdict. `problems` are faults of the verifier or its sandbox, never of the submission."""
    if violations:
        broken = tuple(f"{violation.code}:{violation.path}" for violation in violations)
        return Verdict("rejected", "unknown", True, broken)
    gaps = (*problems, *_evidence_gaps(required, records))
    if gaps:
        return Verdict("quarantined", "unknown", False, gaps)
    failed = tuple(f"failed_check:{record.check_id}" for record in records if record.status == "failed")
    if failed:
        return Verdict("verified_failure", "incorrect", True, failed)
    return Verdict("accepted", "correct", True, ())


def _evidence_gaps(required: Sequence[str], records: Sequence[CheckRecord]) -> list[str]:
    if not required:
        return ["no_required_checks"]
    statuses: dict[str, list[str]] = defaultdict(list)
    for record in records:
        statuses[record.check_id].append(record.status)
    gaps = [f"missing_check:{check_id}" for check_id in required if check_id not in statuses]
    gaps += [f"unplanned_check:{check_id}" for check_id in statuses if check_id not in required]
    gaps += [f"conflicting_check:{check_id}" for check_id, seen in statuses.items() if len(seen) > 1]
    return gaps + [f"inconclusive_check:{check_id}" for check_id, seen in statuses.items() if "inconclusive" in seen]


def as_verification_result(records: Sequence[CheckRecord]) -> VerificationResult:
    """The checks in the shape every Forge rubric and export reads. It names checks and never shows evidence."""
    return VerificationResult.from_checks(VERIFIER_VERSION, [
        CheckResult(name=record.check_id, passed=record.status == "passed", score=float(record.status == "passed"))
        for record in records
    ])


def reward_for(verdict: Verdict, records: Sequence[CheckRecord]) -> RewardBreakdown | None:
    """All or nothing, so partial credit cannot outweigh a failed check. None when nothing was decided."""
    if verdict.correctness == "unknown":
        return None
    return VerifierComposer(RewardPreset.BINARY_FINAL_STATE).score(as_verification_result(records))
