"""What the software repair stations hand to each other.

An attempt is what an agent (or an outside caller) submitted. A report is what
the independent verifier decided about it. An attempt never carries a verdict:
`claimed_success` and `feedback` are observations about the agent's own run.
"""
from __future__ import annotations

import base64
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from forge.contracts.sandbox import SandboxFacts
from forge.contracts.types import RewardBreakdown

ChangeKind = Literal["added", "modified", "deleted"]
CheckKind = Literal["target", "regression"]
CheckStatus = Literal["passed", "failed", "inconclusive"]
Decision = Literal["accepted", "verified_failure", "rejected", "quarantined"]
Correctness = Literal["correct", "incorrect", "unknown"]
Origin = Literal["rollout", "external"]

_MAX_SUBMISSION_CHARS = 4_000_000


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# -- Submitted work ---------------------------------------------------------


class FileChange(_Frozen):
    """One file that differs from the baseline. Content is base64, so any bytes survive storage."""

    path: str
    kind: ChangeKind
    content_b64: str | None = None
    executable: bool = False

    @model_validator(mode="after")
    def _has_the_content_its_kind_needs(self) -> "FileChange":
        if (self.content_b64 is None) != (self.kind == "deleted"):
            raise ValueError("an added or modified file needs content, and a deleted one has none")
        base64.b64decode(self.content_b64 or "", validate=True)
        return self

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


class ExternalSubmission(_Frozen):
    """Everything an outside caller may send. Checks, images, rewards, and claims of success are not on the list."""

    revision_id: str
    # The caller's own id. Sending it again with the same work is a retry, not a new attempt.
    request_id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    # Who or what wrote the changes, as the caller tells it.
    behavior_model: str = Field(pattern=r"^[A-Za-z0-9._:/@+-]{1,100}$")
    changes: tuple[FileChange, ...] = Field(max_length=200)

    @model_validator(mode="after")
    def _fits_in_a_record(self) -> "ExternalSubmission":
        """A bound on what gets stored. The task's own, smaller limits are judged with the submission."""
        size = sum(len(change.content_b64 or "") for change in self.changes)
        if size > _MAX_SUBMISSION_CHARS:
            raise ValueError(f"the changes take {size} characters and the most is {_MAX_SUBMISSION_CHARS}")
        return self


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

    @model_validator(mode="after")
    def _agrees_with_itself(self) -> "VerificationReport":
        correctness = {"accepted": "correct", "verified_failure": "incorrect"}.get(self.decision, "unknown")
        if self.correctness != correctness or (self.reward is None) != (correctness == "unknown"):
            raise ValueError(f"a report that is {self.decision} cannot say {self.correctness} with reward {self.reward}")
        return self
