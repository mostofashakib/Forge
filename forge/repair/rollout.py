"""An agent's attempts at one task, each recorded before the next one starts.

Every attempt runs in a new sandbox that starts from a checkpoint: the
baseline, or the baseline plus the parent attempt's changes. A checkpoint is
data, so a later attempt cannot alter the one it grew from.

This station sees the public half of a task and records what happened. It has
no way to write a verdict. The public tests it runs between attempts are a
hint to the agent and nothing more.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from forge.contracts.repair import AttemptRecord, AttemptStep, ChangeSet, Feedback, ResourceUse
from forge.contracts.sandbox import CommandResult, SandboxCommand, SandboxFacts
from forge.logging_utils import log_event
from forge.repair.tasks import ApprovedTask, public_task
from forge.repair.trees import UnsafeArchive, apply_changes, archive_tree, change_set, tree_digest, unpack_tree
from forge.sandbox.errors import SandboxCancelled, SandboxUnavailable, WorkspaceUnreadable
from forge.sandbox.lifecycle import OpenSandbox, SandboxLifecycle
from forge.taskfactory.attempt import take_turns
from forge.taskfactory.policy import SUBMIT, Policy, Turn
from forge.taskfactory.runner import StepResult
from forge.taskfactory.schemas import GoldenStep

logger = logging.getLogger("forge.repair")

SHELL = "shell"
_TOOL_VERSIONS = {SHELL: "bash -c/1"}
# Tar headers and build leftovers. Intake judges the size of the change itself.
_COLLECT_BYTES = 16_000_000


@dataclass(frozen=True)
class RolloutRequest:
    rollout_id: str
    # What acted, such as anthropic:<model> or scripted:<name>.
    behavior_model: str


def run_rollout(
    sandboxes: SandboxLifecycle,
    task: ApprovedTask,
    policy: Policy,
    request: RolloutRequest,
    *,
    record: Callable[[AttemptRecord], None],
    cancelled: Callable[[], bool] = lambda: False,
    tokens_used: Callable[[], int | None] = lambda: None,
) -> list[AttemptRecord]:
    """Attempts until the public tests pass, the limit is reached, or one leaves nothing to continue from.

    `record` receives every attempt, including one cut short by an outage or
    a cancellation. The outage or cancellation is then raised. `tokens_used`
    is the policy's running total, or None when nobody counts.
    """
    attempts: list[AttemptRecord] = []
    history: list[Turn] = []
    while len(attempts) < task.spec.max_attempts:
        attempt = _Attempt(task, request, attempts[-1] if attempts else None)
        tokens_before = tokens_used()
        try:
            history += attempt.run(sandboxes, policy, history, cancelled)
        finally:
            attempts.append(attempt.record(_difference(tokens_before, tokens_used())))
            record(attempts[-1])
            _log(attempts[-1], attempt.duration_s)
        if attempts[-1].feedback is None or attempts[-1].feedback.passed:
            break
    return attempts


class _Attempt:
    """One attempt while it runs. `record` gives what is known, however it ended."""

    def __init__(self, task: ApprovedTask, request: RolloutRequest, parent: AttemptRecord | None) -> None:
        self._task = task
        self._request = request
        self._parent = parent
        self._start = apply_changes(task.baseline, parent.changes if parent and parent.changes else ChangeSet())
        self._started = time.monotonic()
        self._steps: list[AttemptStep] = []
        self._sandbox: SandboxFacts | None = None
        self._changes: ChangeSet | None = None
        self._checkpoint: str | None = None
        self._feedback: Feedback | None = None
        self._termination, self._error = "infrastructure_error", ""

    def run(
        self, sandboxes: SandboxLifecycle, policy: Policy, history: Sequence[Turn], cancelled: Callable[[], bool]
    ) -> list[Turn]:
        """The new turns, ending with the feedback the next attempt will see."""
        correlation = {"rollout_id": self._request.rollout_id, "attempt_id": self._attempt_id}
        try:
            with sandboxes.open(self._task.sandbox_policy("agent"), correlation=correlation, cancelled=cancelled) as box:
                self._sandbox = box.facts
                box.write_workspace(archive_tree(self._start))
                taken = take_turns(lambda step: self._step(box, step), policy, self._task.spec.step_budget, history)
                self._collect(box)
                self._feedback = self._public_tests(box)
        except (UnsafeArchive, WorkspaceUnreadable) as exc:
            self._termination, self._error = "uncollectable", str(exc)
            return []
        except SandboxCancelled:
            self._termination = "cancelled"
            raise
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            raise
        self._termination, self._error = taken.termination, taken.error
        return [*taken.turns, _feedback_turn(self._feedback)]

    def record(self, tokens: int | None) -> AttemptRecord:
        task = self._task
        return AttemptRecord(
            attempt_id=self._attempt_id,
            rollout_id=self._request.rollout_id,
            sequence=self._sequence,
            parent_attempt_id=self._parent.attempt_id if self._parent else None,
            origin="rollout",
            revision_id=task.revision_id,
            revision_digest=task.revision_digest,
            baseline_digest=task.baseline_digest,
            started_from_digest=tree_digest(self._start),
            checkpoint_digest=self._checkpoint,
            changes=self._changes,
            behavior_model=self._request.behavior_model,
            tool_versions=_TOOL_VERSIONS,
            seed=task.spec.seed,
            step_budget=task.spec.step_budget,
            prompt=public_task(task).objective,
            steps=tuple(self._steps),
            claimed_success=self._termination == "submitted",
            feedback=self._feedback,
            termination=self._termination,
            error=self._error,
            sandbox=self._sandbox,
            # Nothing here knows what a token or a sandbox second costs, so the price is unknown.
            use=ResourceUse(duration_s=self.duration_s, tokens=tokens),
        )

    @property
    def duration_s(self) -> float:
        return time.monotonic() - self._started

    @property
    def _sequence(self) -> int:
        return self._parent.sequence + 1 if self._parent else 1

    @property
    def _attempt_id(self) -> str:
        return f"{self._request.rollout_id}-a{self._sequence}"

    def _step(self, box: OpenSandbox, step: GoldenStep) -> StepResult:
        command = step.args.get("command")
        if step.tool != SHELL or not isinstance(command, str):
            result = StepResult(ok=False, error=f"use the {SHELL} tool with a command")
        else:
            result = _shown(self._run(box, ("bash", "-c", command)))
        self._steps.append(AttemptStep(
            tool=step.tool, args=step.args, ok=result.ok, output=result.output, error=result.error,
        ))
        return result

    def _collect(self, box: OpenSandbox) -> None:
        """The complete difference from the baseline, taken before anything else runs in the sandbox."""
        try:
            archive = box.read_workspace(_COLLECT_BYTES)
        except WorkspaceUnreadable:
            self._require_answer(box)
            raise
        tree = unpack_tree(archive, max_bytes=_COLLECT_BYTES)
        self._changes, self._checkpoint = change_set(self._task.baseline, tree), tree_digest(tree)

    def _public_tests(self, box: OpenSandbox) -> Feedback:
        result = _shown(self._run(box, self._task.spec.feedback_command))
        return Feedback(passed=result.ok, output=result.output or result.error)

    def _run(self, box: OpenSandbox, argv: tuple[str, ...]) -> CommandResult:
        result = box.run(SandboxCommand(argv=argv, timeout_s=self._task.spec.command_timeout_s))
        if result.ended != "exited" or result.exit_code != 0:
            self._require_answer(box)
        return result

    def _require_answer(self, box: OpenSandbox) -> None:
        """A sandbox that is gone fails every command. That is an outage, so the agent never sees it as its own."""
        if not box.answers():
            lease = self._task.plan.resources.lifetime_s
            raise SandboxUnavailable(f"the sandbox no longer answers. Its lease is {lease}s from creation")


def _difference(before: int | None, after: int | None) -> int | None:
    return None if before is None or after is None else after - before


def _shown(result: CommandResult) -> StepResult:
    """A command's result as the agent sees it."""
    text = "\n".join(part for part in (result.stdout.rstrip(), result.stderr.rstrip()) if part)
    if result.ended != "exited":
        return StepResult(ok=False, error=f"{result.ended}\n{text}".rstrip())
    if result.exit_code != 0:
        return StepResult(ok=False, error=f"exit code {result.exit_code}\n{text}".rstrip())
    return StepResult(ok=True, output=text)


def _feedback_turn(feedback: Feedback) -> Turn:
    """The public test result as the answer to the agent's submission."""
    if feedback.passed:
        return Turn(GoldenStep(tool=SUBMIT), StepResult(ok=True, output=feedback.output))
    return Turn(GoldenStep(tool=SUBMIT), StepResult(ok=False, error=feedback.output))


def _log(attempt: AttemptRecord, duration_s: float) -> None:
    log_event(
        logger, "repair.attempted", rollout_id=attempt.rollout_id, attempt_id=attempt.attempt_id,
        parent_attempt_id=attempt.parent_attempt_id, termination=attempt.termination, steps=len(attempt.steps),
        reason=attempt.error, duration_s=duration_s, cost_usd=None,
    )
