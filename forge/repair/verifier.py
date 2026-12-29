"""The independent verifier: a submission's changes, a clean baseline, and the approved plan.

It opens its own sandbox, proves the baseline there is the approved one, lays
the submitted changes over it, and runs each check from outside. The sandbox
holds the candidate and each check's input files. The expected answers stay in
this process, and no candidate code is ever imported here.

Anything that goes wrong on the verifier's side ends in quarantine, so an
outage is never recorded as the submission's failure.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from forge.contracts.repair import ChangeSet, CheckRecord, ResourceUse, VerificationReport, Violation
from forge.contracts.sandbox import SCRATCH, SandboxCommand, SandboxFacts
from forge.logging_utils import log_event
from forge.repair.checks import CheckSpec, Observation, evaluate_check, meets
from forge.repair.decision import SCORING_VERSION, VERIFIER_VERSION, decide, reward_for
from forge.repair.intake import scope_violations
from forge.repair.tasks import RepairTask
from forge.repair.trees import FileEntry, Tree, apply_changes, archive_tree, changes_digest, tree_digest, unpack_tree
from forge.runtime.canonical import canonical_dumps, canonical_hash
from forge.sandbox.errors import IsolationUnsupported, SandboxCancelled, SandboxFailure
from forge.sandbox.lifecycle import OpenSandbox, SandboxLifecycle

logger = logging.getLogger("forge.repair")

# Room for tar headers and padding when a written workspace is read back.
_READ_BACK_SLACK = 1_000_000


@dataclass(frozen=True)
class Submission:
    """What a caller may supply. A claim of success is not part of it."""

    attempt_id: str
    rollout_id: str
    changes: ChangeSet


@dataclass(frozen=True)
class Verification:
    report: VerificationReport
    # Raw observations by digest. Restricted: they show what the private checks ran against.
    evidence: dict[str, list[dict]] = field(repr=False)


@dataclass
class _Gathered:
    """What one run has established so far. A run cut short still reports it."""

    violations: list[Violation] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    checks: list[CheckRecord] = field(default_factory=list)
    evidence: dict[str, list[dict]] = field(default_factory=dict)
    sandbox: SandboxFacts | None = None
    observed_baseline: str | None = None
    candidate: str | None = None


def operation_key(task: RepairTask, submission: Submission) -> str:
    """The identity of one verification. The same work under the same rules has the same key."""
    return canonical_hash([
        submission.attempt_id, task.revision_digest, task.plan_digest, task.baseline_digest,
        changes_digest(submission.changes), VERIFIER_VERSION, SCORING_VERSION,
    ])


class RepairVerifier:
    def __init__(self, sandboxes: SandboxLifecycle) -> None:
        self._sandboxes = sandboxes

    def verify(
        self,
        task: RepairTask,
        submission: Submission,
        *,
        try_number: int = 1,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> Verification:
        """Always returns a report. `try_number` counts repeats of one operation after a quarantine."""
        started = time.monotonic()
        found = _Gathered()
        found.violations = scope_violations(submission.changes, task.baseline, task.spec.editable, task.plan.limits)
        if not found.violations:
            self._gather(task, submission, found, cancelled)
        report = _report(task, submission, found, try_number, time.monotonic() - started)
        log_event(
            logger, "repair.verified", attempt_id=report.attempt_id, rollout_id=report.rollout_id,
            report_id=report.report_id, revision_id=report.revision_id, decision=report.decision,
            reasons=", ".join(report.reasons), duration_s=report.use.duration_s, cost_usd=report.use.cost_usd,
        )
        return Verification(report, found.evidence)

    def _gather(
        self, task: RepairTask, submission: Submission, found: _Gathered, cancelled: Callable[[], bool]
    ) -> None:
        correlation = {"attempt_id": submission.attempt_id, "rollout_id": submission.rollout_id}
        try:
            with self._sandboxes.open(task.sandbox_policy("verifier"), correlation=correlation, cancelled=cancelled) as box:
                found.sandbox = box.facts
                _run_plan(box, task, submission.changes, found)
        except SandboxCancelled:
            found.problems.append("cancelled")
        except IsolationUnsupported as exc:
            # The detail says what to change, so whoever reads the report sees it.
            found.problems.append(f"{exc.code}:{exc.detail}")
        except SandboxFailure as exc:
            found.problems.append(exc.code)
            log_event(logger, "repair.verifier_sandbox_failed", reason=str(exc), **correlation)
        except Exception:
            # A fault in the verifier must not become a label, whatever it is.
            found.problems.append("verifier_error")
            logger.exception("The verifier failed on attempt %s", submission.attempt_id)


def _run_plan(box: OpenSandbox, task: RepairTask, changes: ChangeSet, found: _Gathered) -> None:
    found.observed_baseline = _place(box, task.baseline)
    if found.observed_baseline != task.baseline_digest:
        found.problems.append("wrong_baseline")
        return
    candidate = apply_changes(task.baseline, changes)
    found.candidate = _place(box, candidate)
    if found.candidate != tree_digest(candidate):
        found.problems.append("wrong_candidate")
        return
    for spec in task.plan.checks:
        observations = _observe(box, spec, task.plan.step_timeout_s)
        record = evaluate_check(spec, observations)
        found.checks.append(record)
        if record.evidence_digest:
            found.evidence[record.evidence_digest] = [vars(observation) for observation in observations]


def _place(box: OpenSandbox, tree: Tree) -> str:
    """Write the tree and return the digest of what the sandbox then holds."""
    archive = archive_tree(tree)
    box.write_workspace(archive)
    limit = len(archive) + _READ_BACK_SLACK
    return tree_digest(unpack_tree(box.read_workspace(limit), max_bytes=limit))


def _observe(box: OpenSandbox, spec: CheckSpec, timeout_s: float) -> list[Observation]:
    """The check's steps, in a scratch folder of its own, up to the first one that goes wrong."""
    box.write_scratch(spec.id, archive_tree({
        name: FileEntry(canonical_dumps(content).encode()) for name, content in spec.files.items()
    }))
    observations = []
    for step in spec.steps:
        result = box.run(SandboxCommand(argv=step.argv, timeout_s=timeout_s, cwd=f"{SCRATCH}/{spec.id}"))
        seen = Observation(result.ended, result.exit_code, result.stdout, sandbox_healthy=True)
        if meets(step, seen):
            observations.append(Observation(result.ended, result.exit_code, result.stdout, sandbox_healthy=box.answers()))
            break
        observations.append(seen)
    return observations


def _report(
    task: RepairTask, submission: Submission, found: _Gathered, try_number: int, duration_s: float
) -> VerificationReport:
    required = [check.id for check in task.plan.checks]
    verdict = decide(required, found.checks, violations=found.violations, problems=found.problems)
    key = operation_key(task, submission)
    return VerificationReport(
        report_id=f"rep-{canonical_hash([key, try_number])[:24]}",
        operation_key=key,
        try_number=try_number,
        attempt_id=submission.attempt_id,
        rollout_id=submission.rollout_id,
        revision_id=task.revision_id,
        revision_digest=task.revision_digest,
        plan_digest=task.plan_digest,
        baseline_digest=task.baseline_digest,
        observed_baseline_digest=found.observed_baseline,
        changes_digest=changes_digest(submission.changes),
        candidate_digest=found.candidate,
        verifier_version=VERIFIER_VERSION,
        scoring_version=SCORING_VERSION,
        decision=verdict.decision,
        correctness=verdict.correctness,
        evidence_complete=verdict.evidence_complete,
        reasons=verdict.reasons,
        checks=tuple(found.checks),
        reward=reward_for(verdict, found.checks),
        sandbox=found.sandbox,
        # The providers do not report a price per sandbox, so the cost is unknown.
        use=ResourceUse(duration_s=duration_s),
    )
