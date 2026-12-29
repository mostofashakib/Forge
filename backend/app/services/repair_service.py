"""Submitting, attempting, and verifying repairs. The API, the worker, and the CLI all come through here.

Callers name an approved revision and hand over file changes. This module looks
up the plan, asks the verifier, and stores what it reports. It decides nothing
about correctness itself.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from backend.app.services import repair_registry
from forge.contracts.repair import AttemptRecord, ChangeSet, ExternalSubmission, VerificationReport
from forge.contracts.sandbox import WorkspaceProvider
from forge.repair.approval import approve
from forge.repair.rollout import RolloutRequest, run_rollout
from forge.repair.tasks import TaskCatalog, public_task
from forge.repair.trees import apply_changes, tree_digest
from forge.repair.verifier import RepairVerifier, Submission, operation_key
from forge.sandbox.lifecycle import SandboxLifecycle
from forge.sandbox.selection import workspace_provider
from forge.settings import repair_tasks_root
from forge.taskfactory.policy import Policy


class UnknownAttempt(LookupError):
    """No stored attempt has this id."""


class NothingToVerify(ValueError):
    """The attempt left no changes to check, because it was cut short or could not be collected."""


class TooManySubmissions(RuntimeError):
    """The task has taken its share of new submissions for now."""


class RolloutExists(ValueError):
    """The rollout id was used before. A new rollout needs a new id."""


def task_catalog() -> TaskCatalog:
    return TaskCatalog(repair_tasks_root())


def public_tasks(catalog: TaskCatalog) -> list[dict]:
    """Every approved task, as an agent or an outside caller may see it."""
    return [public_task(catalog.resolve(name)).model_dump(mode="json") for name in catalog.approved()]


def service_from_env() -> "RepairService":
    """The service on the configured sandbox provider. Raises when none is configured or reachable."""
    provider: WorkspaceProvider = workspace_provider()
    return RepairService(task_catalog(), SandboxLifecycle(provider))


def submit(
    db: Session, catalog: TaskCatalog, submission: ExternalSubmission, *, hourly_limit: int | None = None
) -> str:
    """Store an outside caller's changes as an attempt and return its id. Nothing runs yet.

    Forge did not watch this work happen, so the attempt records no steps and
    is marked external. It gets a verdict and never becomes training data.

    `hourly_limit` bounds new submissions per task, since each verdict tells a
    stranger a little about the private checks. The operator's CLI sets none.
    """
    task = catalog.resolve(submission.revision_id)
    changes = ChangeSet(changes=submission.changes)
    rollout_id = f"{repair_registry.EXTERNAL_PREFIX}{submission.request_id}"
    record = AttemptRecord(
        attempt_id=f"{rollout_id}-a1",
        rollout_id=rollout_id,
        sequence=1,
        origin="external",
        revision_id=task.revision_id,
        revision_digest=task.revision_digest,
        baseline_digest=task.baseline_digest,
        started_from_digest=task.baseline_digest,
        checkpoint_digest=tree_digest(apply_changes(task.baseline, changes)),
        changes=changes,
        behavior_model=submission.behavior_model,
        seed=task.spec.seed,
        prompt=public_task(task).objective,
        termination="external",
    )
    if hourly_limit is not None and repair_registry.get_attempt(db, record.attempt_id) is None:
        recent = repair_registry.external_since(db, task.spec.name, datetime.now(timezone.utc) - timedelta(hours=1))
        if recent >= hourly_limit:
            raise TooManySubmissions(f"{task.spec.name} takes {hourly_limit} new submissions an hour. Try again later.")
    repair_registry.add_attempt(db, record)
    return record.attempt_id


class RepairService:
    def __init__(self, catalog: TaskCatalog, sandboxes: SandboxLifecycle) -> None:
        self._catalog = catalog
        self._sandboxes = sandboxes
        self._verifier = RepairVerifier(sandboxes)

    def approve(self, name: str) -> str:
        """Qualify a task and save its approval. Returns the revision id."""
        return approve(self._catalog, name, self._verifier)

    def rollout(
        self,
        db: Session,
        revision_id: str,
        policy: Policy,
        request: RolloutRequest,
        *,
        cancelled: Callable[[], bool] = lambda: False,
        tokens_used: Callable[[], int | None] = lambda: None,
    ) -> list[AttemptRecord]:
        """Run an agent's attempts, storing each as it ends. None of them is verified yet."""
        task = self._catalog.resolve(revision_id)
        if repair_registry.rollout_exists(db, request.rollout_id):
            raise RolloutExists(f"rollout {request.rollout_id} already ran. Use a new id.")
        return run_rollout(
            self._sandboxes, task, policy, request,
            record=lambda attempt: repair_registry.add_attempt(db, attempt), cancelled=cancelled,
            tokens_used=tokens_used,
        )

    def verify(
        self, db: Session, attempt_id: str, *, cancelled: Callable[[], bool] = lambda: False
    ) -> VerificationReport:
        """The verdict on a stored attempt.

        Asking again returns the stored verdict. After a quarantine, or under
        new rules, the checks run again and the new report is added beside
        the old one. The agent never runs again.
        """
        attempt = repair_registry.get_attempt(db, attempt_id)
        if attempt is None:
            raise UnknownAttempt(f"no attempt has the id {attempt_id!r}")
        if attempt.changes is None:
            raise NothingToVerify(f"attempt {attempt_id} left nothing to check: {attempt.termination}")
        task = self._catalog.resolve(attempt.revision_id)
        submission = Submission(attempt.attempt_id, attempt.rollout_id, attempt.changes)
        key = operation_key(task, submission)
        earlier = [report for report in repair_registry.reports(db, attempt_id) if report.operation_key == key]
        settled = next((report for report in earlier if report.decision != "quarantined"), None)
        if settled:
            return settled
        db.rollback()  # End the read, so no transaction stays open while the sandbox runs.
        verification = self._verifier.verify(task, submission, try_number=len(earlier) + 1, cancelled=cancelled)
        return repair_registry.add_report(db, verification)

    def reap_expired(self) -> list[str]:
        """Remove sandboxes left behind by a process that died."""
        return self._sandboxes.reap_expired()


def public_report(report: VerificationReport) -> dict:
    """What a submitter may see: which checks failed, and nothing about what they contain."""
    return {
        **report.model_dump(mode="json", include={
            "report_id", "attempt_id", "revision_id", "decision", "correctness", "reasons", "try_number",
            "verifier_version", "scoring_version",
        }),
        "reward": report.reward.total_reward if report.reward else None,
        "checks": [check.model_dump(mode="json", include={"check_id", "kind", "status"}) for check in report.checks],
    }
