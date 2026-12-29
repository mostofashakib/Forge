"""What the software repair stations hand to each other.

An attempt is what an agent (or an outside caller) submitted. A report is what
the independent verifier decided about it. An attempt never carries a verdict:
`claimed_success` and `feedback` are observations about the agent's own run.
"""
from __future__ import annotations

import base64
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from forge.contracts.sandbox import SandboxFacts
from forge.contracts.types import RewardBreakdown

ChangeKind = Literal["added", "modified", "deleted"]
CheckKind = Literal["target", "regression"]
CheckStatus = Literal["passed", "failed", "inconclusive"]
Decision = Literal["accepted", "verified_failure", "rejected", "quarantined"]
Correctness = Literal["correct", "incorrect", "unknown"]
Origin = Literal["rollout", "external"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# -- Submitted work ---------------------------------------------------------


class FileChange(_Frozen):
    """One file that differs from the baseline. Content is base64, so any bytes survive storage."""

    path: str
    kind: ChangeKind
    content_b64: str | None = None
    executable: bool = False

    @classmethod
    def of(cls, path: str, kind: ChangeKind, content: bytes, executable: bool = False) -> "FileChange":
        return cls(path=path, kind=kind, content_b64=base64.b64encode(content).decode(), executable=executable)

    @property
    def content(self) -> bytes:
        return base64.b64decode(self.content_b64 or "")


class ChangeSet(_Frozen):
    """Every difference between a baseline and a submitted workspace."""

    changes: tuple[FileChange, ...] = ()


class EditScope(_Frozen):
    """What a submission may change. A path ending in `/` covers the folder."""

    paths: tuple[str, ...] = Field(min_length=1)
    suffixes: tuple[str, ...] = Field(min_length=1)


class SizeLimits(_Frozen):
    max_files: int = Field(gt=0)
    max_file_bytes: int = Field(gt=0)
    max_total_bytes: int = Field(gt=0)


class Violation(_Frozen):
    code: str
    path: str


# -- Attempts ---------------------------------------------------------------


class AttemptStep(_Frozen):
    tool: str
    args: dict
    ok: bool
    output: str = ""
    error: str = ""


class Feedback(_Frozen):
    """The public test run after an attempt, inside the agent's own sandbox. It is a hint, never a grade."""

    passed: bool
    output: str


class ResourceUse(_Frozen):
    """What an operation used. None means nobody measured it, which is not zero."""

    duration_s: float
    tokens: int | None = None
    cost_usd: float | None = None


class AttemptRecord(_Frozen):
    attempt_id: str
    rollout_id: str
    sequence: int = Field(ge=1)
    parent_attempt_id: str | None = None
    origin: Origin
    revision_id: str
    revision_digest: str
    baseline_digest: str
    # The tree the attempt started from: the baseline, or its parent's checkpoint.
    started_from_digest: str
    # The tree the attempt left behind. None when nothing could be collected.
    checkpoint_digest: str | None = None
    changes: ChangeSet | None = None
    behavior_model: str
    tool_versions: dict[str, str] = Field(default_factory=dict)
    seed: int
    step_budget: int | None = None
    prompt: str
    steps: tuple[AttemptStep, ...] = ()
    claimed_success: bool = False
    feedback: Feedback | None = None
    termination: str
    error: str = ""
    sandbox: SandboxFacts | None = None
    use: ResourceUse | None = None


# -- Verdicts ---------------------------------------------------------------


class CheckRecord(_Frozen):
    """One check's outcome. `evidence_digest` names the restricted evidence stored beside the report."""

    check_id: str
    kind: CheckKind
    status: CheckStatus
    reason: str
    evidence_digest: str | None = None


class VerificationReport(_Frozen):
    """The authoritative decision about one submission. Reports are added, never changed."""

    report_id: str
    operation_key: str
    try_number: int = Field(ge=1)
    attempt_id: str
    rollout_id: str
    revision_id: str
    revision_digest: str
    plan_digest: str
    baseline_digest: str
    observed_baseline_digest: str | None
    changes_digest: str
    candidate_digest: str | None
    verifier_version: str
    scoring_version: str
    decision: Decision
    correctness: Correctness
    evidence_complete: bool
    reasons: tuple[str, ...]
    checks: tuple[CheckRecord, ...]
    reward: RewardBreakdown | None
    sandbox: SandboxFacts | None
    use: ResourceUse
