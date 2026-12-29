"""Whether a task is fit to approve.

A task qualifies when its checks separate right from wrong: the untouched
baseline fails every target check and passes every regression check, each
right solution passes, and each wrong one fails. Everything runs twice, in new
sandboxes, and must give the same result both times.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from forge.contracts.repair import ChangeSet, VerificationReport
from forge.repair.decision import VERIFIER_VERSION
from forge.repair.tasks import Approval, Outcome, QualificationRun, RepairTask, TaskCatalog
from forge.repair.trees import change_set
from forge.repair.verifier import RepairVerifier, Submission

UNCHANGED = "(unchanged)"
_PARALLEL_SANDBOXES = 4
_EXPECTED_DECISION = {"pass": "accepted", "fail": "verified_failure"}


class NotQualified(RuntimeError):
    """The task's checks do not do their job, or could not be run."""


def approve(catalog: TaskCatalog, name: str, verifier: RepairVerifier) -> str:
    """Qualify the task and save its approval. Returns the revision id."""
    task = catalog.draft(name)
    outcomes = set(task.plan.solutions.values())
    if outcomes != {"pass", "fail"}:
        missing = "right" if "pass" not in outcomes else "wrong"
        raise NotQualified(f"{name} needs at least one {missing} solution to show what its checks catch")
    runs, report = _qualify(task, verifier)
    problems = [problem for run in runs for problem in _problems(task, run)]
    if problems or report.sandbox is None:
        raise NotQualified(f"{name} does not qualify: {'; '.join(problems)}")
    catalog.save_approval(Approval(
        revision_id=task.revision_id,
        revision_digest=task.revision_digest,
        baseline_digest=task.baseline_digest,
        plan_digest=task.plan_digest,
        verifier_version=VERIFIER_VERSION,
        sandbox=report.sandbox,
        qualification=tuple(runs),
    ))
    return task.revision_id


def qualify(task: RepairTask, verifier: RepairVerifier) -> list[QualificationRun]:
    """How the plan judges the unchanged baseline and each checked-in solution."""
    return _qualify(task, verifier)[0]


def _qualify(task: RepairTask, verifier: RepairVerifier) -> tuple[list[QualificationRun], VerificationReport]:
    candidates: dict[str, tuple[Outcome, ChangeSet]] = {UNCHANGED: ("fail", ChangeSet())}
    for name, overlay in task.solutions.items():
        candidates[name] = (task.plan.solutions[name], change_set(task.baseline, {**task.baseline, **overlay}))

    def judge(name: str) -> VerificationReport:
        changes = candidates[name][1]
        return verifier.verify(task, Submission(f"qualify-{name}", "qualification", changes)).report

    with ThreadPoolExecutor(_PARALLEL_SANDBOXES) as pool:
        reports = list(pool.map(judge, [name for name in candidates for _ in range(2)]))
    runs = [
        QualificationRun(
            solution=name,
            expected=expected,
            decision=first.decision,
            failed_checks=tuple(check.check_id for check in first.checks if check.status == "failed"),
            reasons=first.reasons,
            stable=(first.decision, first.checks) == (second.decision, second.checks),
        )
        for (name, (expected, _)), first, second in zip(candidates.items(), reports[::2], reports[1::2])
    ]
    return runs, reports[-1]


def _problems(task: RepairTask, run: QualificationRun) -> list[str]:
    who = "the unchanged code" if run.solution == UNCHANGED else run.solution
    problems = []
    if run.decision != _EXPECTED_DECISION[run.expected]:
        problems.append(f"{who} should {run.expected} and was {run.decision} ({', '.join(run.reasons) or 'no reason'})")
    if not run.stable:
        problems.append(f"{who} gave two different results")
    if run.solution == UNCHANGED and run.decision == "verified_failure":
        targets = {check.id for check in task.plan.checks if check.kind == "target"}
        if set(run.failed_checks) != targets:
            problems.append(f"{who} should fail exactly the target checks and failed {', '.join(run.failed_checks)}")
    return problems
