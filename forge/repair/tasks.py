"""Repair tasks: files on disk, frozen into a revision that was approved before anyone attempts it.

A task folder holds a public half (`task.json`, `source/`, `setup/`) and a
private half (`private/`, `approval.json`). The baseline is the source with
the setup's files laid over it. It starts broken on purpose, so it is kept
apart from the pristine source it came from.

Callers name a revision and get the task back only when an approval covers
every byte of it. Nobody passes in checks, images, or scoring.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from forge.contracts.repair import EditScope, SizeLimits
from forge.contracts.sandbox import SandboxFacts, SandboxPolicy
from forge.contracts.types import Task
from forge.repair.checks import CheckSpec
from forge.repair.decision import VERIFIER_VERSION
from forge.repair.trees import FileEntry, Tree, read_directory, tree_digest
from forge.runtime.canonical import canonical_hash

APPROVAL_FILE = "approval.json"
_REVISION = re.compile(r"^([a-z][a-z0-9_]*)@([0-9a-f]{12})$")


class UnknownRevision(LookupError):
    """No approved task has this revision id."""


class ApprovalMismatch(RuntimeError):
    """The task's files or the verifier's rules changed after the task was approved."""


class _File(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceRef(_File):
    repository: str
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    license: str
    lock_file: str


class RepairSpec(_File):
    """The public half. Everything here may be shown to an agent."""

    name: str
    family: str
    difficulty: int = Field(ge=1, le=5)
    seed: int
    objective: str
    editable: EditScope
    feedback_command: tuple[str, ...] = Field(min_length=1)
    command_timeout_s: float = Field(gt=0)
    step_budget: int = Field(gt=0)
    max_attempts: int = Field(gt=0)
    source: SourceRef
    setup_revision: str


class Resources(_File):
    cpus: float
    memory_mb: int
    disk_mb: int
    pids: int
    lifetime_s: int
    output_bytes: int


class VerificationPlan(_File):
    """The private half: how a submission is judged. It never enters a sandbox, a prompt, or an export."""

    split: Literal["train", "eval"]
    image: str
    resources: Resources
    limits: SizeLimits
    step_timeout_s: float = Field(gt=0)
    env: dict[str, str] = Field(default_factory=dict)
    # Checked-in solutions and whether the checks must pass or fail them.
    solutions: dict[str, Literal["pass", "fail"]]
    checks: tuple[CheckSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _separates_target_from_regression(self) -> "VerificationPlan":
        ids = [check.id for check in self.checks]
        if len(set(ids)) != len(ids):
            raise ValueError("two checks share an id")
        if {check.kind for check in self.checks} != {"target", "regression"}:
            raise ValueError("a plan needs at least one target check and one regression check")
        return self


class QualificationRun(_File):
    """How the plan judged one checked-in solution before approval."""

    solution: str
    expected: Literal["pass", "fail"]
    decision: str
    failed_checks: tuple[str, ...]
    reasons: tuple[str, ...]
    # Whether a second run in a new sandbox gave the same result.
    stable: bool


class Approval(_File):
    revision_id: str
    revision_digest: str
    baseline_digest: str
    plan_digest: str
    verifier_version: str
    sandbox: SandboxFacts
    qualification: tuple[QualificationRun, ...]


@dataclass(frozen=True)
class RepairTask:
    """A task as its files are now. Only qualification uses one that is not approved."""

    spec: RepairSpec
    # Left out of repr, so logging a task never prints its answers.
    plan: VerificationPlan = field(repr=False)
    baseline: Tree = field(repr=False)
    solutions: Mapping[str, Tree] = field(repr=False)
    pristine_digest: str
    baseline_digest: str
    plan_digest: str
    revision_digest: str

    @property
    def revision_id(self) -> str:
        return f"{self.spec.name}@{self.revision_digest[:12]}"

    def sandbox_policy(self, role: Literal["agent", "verifier"]) -> SandboxPolicy:
        """The same image and limits for both roles. Only the agent may change the workspace."""
        env = {**self.plan.env, "PYTHONHASHSEED": str(self.spec.seed), "PYTHONDONTWRITEBYTECODE": "1"}
        return SandboxPolicy(
            role=role, image=self.plan.image, workspace_writable=role == "agent", env=env,
            **self.plan.resources.model_dump(),
        )


@dataclass(frozen=True)
class ApprovedTask(RepairTask):
    approval: Approval = field(repr=False)


def public_task(task: RepairTask) -> Task:
    """What an agent, an API caller, or a dataset may know. Each field is listed, so a new one stays private."""
    spec = task.spec
    return Task(
        id=task.revision_id,
        objective=spec.objective,
        seed=spec.seed,
        metadata={
            "family": spec.family,
            "difficulty": spec.difficulty,
            "editable": spec.editable.model_dump(mode="json"),
            "feedback_command": list(spec.feedback_command),
            "step_budget": spec.step_budget,
            "max_attempts": spec.max_attempts,
            "baseline_digest": task.baseline_digest,
            "source": spec.source.model_dump(mode="json"),
            "setup_revision": spec.setup_revision,
        },
    )


class TaskCatalog:
    """The task folders under one root."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def approved(self) -> list[str]:
        """Revision ids with an approval on disk. `resolve` still checks each one against its files."""
        return sorted(_approval(path).revision_id for path in self._root.glob(f"*/{APPROVAL_FILE}"))

    def resolve(self, revision_id: str) -> ApprovedTask:
        match = _REVISION.match(revision_id)
        path = self._root / match[1] / APPROVAL_FILE if match else None
        if path is None or not path.is_file():
            raise UnknownRevision(f"no approved repair task has the revision {revision_id!r}")
        approval = _approval(path)
        if approval.revision_id != revision_id:
            raise UnknownRevision(f"{match[1]} is approved as {approval.revision_id}, not {revision_id}")
        task = self.draft(match[1])
        if (task.revision_digest, VERIFIER_VERSION) != (approval.revision_digest, approval.verifier_version):
            raise ApprovalMismatch(f"{revision_id} changed after it was approved. Approve it again before using it.")
        return ApprovedTask(**vars(task), approval=approval)

    def draft(self, name: str) -> RepairTask:
        """The task as its files are now, approved or not."""
        folder = self._root / name
        spec = RepairSpec.model_validate_json((folder / "task.json").read_text())
        if spec.name != name:
            raise ValueError(f"the task in {folder} calls itself {spec.name}")
        plan = VerificationPlan.model_validate_json((folder / "private" / "plan.json").read_text())
        pristine = read_directory(folder / "source")
        if spec.source.lock_file not in pristine:
            raise ValueError(f"{name} names a lock file that is not in its source: {spec.source.lock_file}")
        baseline = {**pristine, **read_directory(folder / "setup")}
        return RepairTask(
            spec=spec,
            plan=plan,
            baseline=baseline,
            solutions={name: read_directory(folder / "private" / "solutions" / name) for name in plan.solutions},
            pristine_digest=tree_digest(pristine),
            baseline_digest=tree_digest(baseline),
            plan_digest=canonical_hash(plan.model_dump(mode="json", exclude_unset=True)),
            revision_digest=tree_digest(_without_approval(read_directory(folder))),
        )

    def save_approval(self, approval: Approval) -> None:
        """Written whole or not at all, so a reader never sees half an approval."""
        name = approval.revision_id.partition("@")[0]
        target = self._root / name / APPROVAL_FILE
        partial = self._root / f".{name}-{APPROVAL_FILE}.partial"
        partial.write_text(approval.model_dump_json(indent=2) + "\n")
        partial.replace(target)


def _approval(path: Path) -> Approval:
    return Approval.model_validate_json(path.read_text())


def _without_approval(tree: Mapping[str, FileEntry]) -> dict[str, FileEntry]:
    return {path: entry for path, entry in tree.items() if path != APPROVAL_FILE}
