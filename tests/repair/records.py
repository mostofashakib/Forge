"""Attempts and reports as stored records, built by hand. No sandbox is involved."""
from __future__ import annotations

from forge.contracts.repair import (
    AttemptRecord,
    AttemptStep,
    ChangeSet,
    CheckRecord,
    Feedback,
    FileChange,
    ResourceUse,
    VerificationReport,
)
from forge.contracts.sandbox import SandboxFacts
from forge.repair.decision import SCORING_VERSION, VERIFIER_VERSION, decide, reward_for
from forge.repair.trees import changes_digest

REVISION = "batch_replay@0123456789ab"
REVISION_DIGEST = "0123456789ab" + "0" * 52


def facts(simulated: bool = False) -> SandboxFacts:
    return SandboxFacts(provider="docker", sandbox_id="s1", image="i", image_id="i", simulated=simulated)


def attempt(sequence: int = 1, rollout: str = "roll-1", *, parent: str | None = None, **fields) -> AttemptRecord:
    change = FileChange.of("src/a.py", "modified", f"x = {sequence}\n".encode())
    values = {
        "attempt_id": f"{rollout}-a{sequence}", "rollout_id": rollout, "sequence": sequence,
        "parent_attempt_id": parent, "origin": "rollout", "revision_id": REVISION, "revision_digest": REVISION_DIGEST,
        "baseline_digest": "base", "started_from_digest": "base" if parent is None else f"checkpoint-{sequence - 1}",
        "checkpoint_digest": f"checkpoint-{sequence}", "changes": ChangeSet(changes=(change,)),
        "behavior_model": "scripted:test", "seed": 7, "step_budget": 12, "prompt": "Fix the ledger.",
        "steps": (AttemptStep(tool="shell", args={"command": f"edit {sequence}"}, ok=True, output="done"),),
        "claimed_success": True, "feedback": Feedback(passed=False, output="1 test failed"),
        "termination": "submitted", "sandbox": facts(), "use": ResourceUse(duration_s=2.0),
    }
    return AttemptRecord(**{**values, **fields})


def report(of: AttemptRecord, status: str = "passed", *, violations=(), problems=(), **fields) -> VerificationReport:
    checks = [
        CheckRecord(check_id="t1", kind="target", status=status, reason="", evidence_digest="e1"),
        CheckRecord(check_id="r1", kind="regression", status="passed", reason="", evidence_digest="e2"),
    ]
    verdict = decide(["t1", "r1"], checks, violations=violations, problems=problems)
    values = {
        "report_id": f"rep-{of.attempt_id}", "operation_key": f"op-{of.attempt_id}", "try_number": 1,
        "attempt_id": of.attempt_id, "rollout_id": of.rollout_id, "revision_id": of.revision_id,
        "revision_digest": of.revision_digest, "plan_digest": "plan", "baseline_digest": of.baseline_digest,
        "observed_baseline_digest": of.baseline_digest, "changes_digest": changes_digest(of.changes or ChangeSet()),
        "candidate_digest": of.checkpoint_digest, "verifier_version": VERIFIER_VERSION,
        "scoring_version": SCORING_VERSION, "decision": verdict.decision, "correctness": verdict.correctness,
        "evidence_complete": verdict.evidence_complete, "reasons": verdict.reasons, "checks": tuple(checks),
        "reward": reward_for(verdict, checks), "sandbox": facts(), "use": ResourceUse(duration_s=1.0),
    }
    return VerificationReport(**{**values, **fields})
