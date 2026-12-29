"""The fixture task on the simulated provider, and scripted agents that attempt it. Tests only."""
from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path

from forge.contracts.repair import ChangeSet, ExternalSubmission, FileChange
from forge.repair.rollout import RolloutRequest, run_rollout
from forge.repair.tasks import ApprovedTask, TaskCatalog
from forge.repair.trees import change_set, read_directory
from forge.repair.verifier import RepairVerifier, Submission
from forge.sandbox.lifecycle import SandboxLifecycle
from forge.taskfactory.policy import Submit
from forge.taskfactory.schemas import GoldenStep

TASKS = Path(__file__).resolve().parents[2] / "examples" / "repair_tasks"
FIXTURE = TASKS / "batch_replay"
PROCESSOR = "src/batchledger/processor.py"
PRIVATE_MARKER = "PRIVATE-PLAN-MARKER-7f3a"


def catalog() -> TaskCatalog:
    return TaskCatalog(TASKS)


def approved() -> ApprovedTask:
    return next(task for task in map(catalog().resolve, catalog().approved()) if task.spec.name == FIXTURE.name)


def copy_of_tasks(target: Path) -> Path:
    """The fixture task alone, in a folder a test may change."""
    shutil.copytree(FIXTURE, target / "tasks" / FIXTURE.name)
    return target / "tasks"


def edit_json(path: Path, **changes) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def solution_changes(task: ApprovedTask, name: str) -> ChangeSet:
    """A checked-in solution as the change set an agent would have submitted."""
    overlay = read_directory(TASKS / task.spec.name / "private" / "solutions" / name)
    return change_set(task.baseline, {**task.baseline, **overlay})


def with_extra(changes: ChangeSet, path: str, content: bytes, kind: str = "modified") -> ChangeSet:
    return ChangeSet(changes=(*changes.changes, FileChange.of(path, kind, content)))


def submission(changes: ChangeSet, attempt_id: str = "att-1") -> Submission:
    return Submission(attempt_id=attempt_id, rollout_id="roll-1", changes=changes)


def verifier(provider) -> RepairVerifier:
    return RepairVerifier(SandboxLifecycle(provider, create_retries=0, sleep=lambda s: None))


def shell(command: str) -> GoldenStep:
    return GoldenStep(tool="shell", args={"command": command})


def write_solution(name: str) -> GoldenStep:
    text = (FIXTURE / "private" / "solutions" / name / PROCESSOR).read_text()
    return shell(f"printf %s {shlex.quote(text)} > {PROCESSOR}")


class ScriptedPolicy:
    """Plays its choices in order. It records the history it was shown at each one."""

    def __init__(self, *choices) -> None:
        self._choices = list(choices)
        self.seen: list[list] = []

    def next_step(self, history):
        self.seen.append(list(history))
        choice = self._choices.pop(0) if self._choices else Submit()
        if isinstance(choice, Exception):
            raise choice
        return choice


DIRECT = (shell("cat README.md"), write_solution("reference"), Submit())
RECOVERY = (write_solution("dedupe_within_batch"), Submit(), write_solution("alternative"), Submit())
PLAUSIBLE = (write_solution("skip_seen_batch"), Submit())


def rollout(provider, *choices, rollout_id: str = "roll-1", policy=None, record=None, **options):
    task = approved()
    request = RolloutRequest(rollout_id=rollout_id, behavior_model="scripted:test")
    return run_rollout(
        SandboxLifecycle(provider, create_retries=0, sleep=lambda s: None), task,
        policy or ScriptedPolicy(*choices), request, record=record or (lambda attempt: None), **options,
    )


def external(changes: ChangeSet, request_id: str = "req-1", **fields) -> ExternalSubmission:
    values = {"revision_id": approved().revision_id, "request_id": request_id, "behavior_model": "external:test"}
    return ExternalSubmission(**{**values, "changes": changes.changes, **fields})
