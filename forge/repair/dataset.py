"""Which verified attempts become training rows, and the rows.

This station reads stored records. It never works out correctness or reward:
both come from the authoritative report. It adds only what a dataset needs to
know, which is where an attempt belongs and why one stays out.

A recovery is a success whose every earlier attempt has a verified failure, and
at least one of them changed something. Starting over is not a recovery.
A success is no example when it, or an attempt before it, tried to download something.
The failed attempts stay in the sequence, labeled as failures, so nobody
trains on a mistake as if it were the answer.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from forge.contracts.dataset_rows import (
    ChatMessage,
    FailureEpisode,
    RolloutRow,
    SftStep,
    step_exchanges,
    step_line,
    steps_text,
)
from forge.contracts.repair import AttemptRecord, VerificationReport
from forge.contracts.types import RewardBreakdown
from forge.repair.decision import SCORING_VERSION, VERIFIER_VERSION
from forge.repair.downloads import download_steps
from forge.repair.trees import changes_digest

ENV_NAME = "software_repair"
GRPO_FILE = "grpo_rollouts.parquet"
SFT_FILE = "sft_pairs.jsonl"
RECOVERY_FILE = "recovery_sequences.jsonl"
FAILURE_FILE = "failure_dataset.jsonl"
PROVENANCE_FILE = "provenance.jsonl"

Label = Literal["direct", "recovery", "negative", "excluded"]


@dataclass(frozen=True)
class Judged:
    """An attempt and its authoritative report, or None when it has no report yet."""

    attempt: AttemptRecord
    report: VerificationReport | None

    @property
    def verdict(self) -> tuple[VerificationReport, RewardBreakdown]:
        """The report and its reward, for an attempt that was admitted. No row is made from any other."""
        if self.report is None or self.report.reward is None:
            raise ValueError(f"attempt {self.attempt.attempt_id} has no verdict")
        return self.report, self.report.reward


@dataclass(frozen=True)
class Curation:
    # The approved revisions: each id with its split and digest.
    revisions: Mapping[str, tuple[Literal["train", "eval"], str]]
    allow_simulated: bool = False


@dataclass(frozen=True)
class Admission:
    judged: Judged
    label: Label
    reason: str = ""


class RecoverySequence(BaseModel):
    """A task's attempts from the first failure to the verified fix, as one conversation."""

    episode_id: str
    env_name: str
    task_name: str
    behavior_model: str
    attempt_ids: list[str]
    # One per assistant message. Only a `recovered` message is a demonstration.
    attempt_labels: list[Literal["verified_failure", "recovered"]]
    checkpoints: list[str]
    messages: list[ChatMessage]
    total_reward: float


class RepairFailure(FailureEpisode):
    prompt: str
    parent_attempt_id: str | None
    termination: str
    failed_checks: list[str]


class Provenance(BaseModel):
    """Where one attempt went and what stands behind it. Excluded attempts are here too, without content."""

    attempt_id: str
    rollout_id: str
    parent_attempt_id: str | None
    label: Label
    reason: str
    claimed_success: bool
    behavior_model: str
    task_revision: str
    baseline_digest: str
    changes_digest: str | None
    report_id: str | None
    decision: str | None
    # The steps that tried to get something over the network, by index.
    download_steps: list[int]
    plan_digest: str | None
    verifier_version: str | None
    scoring_version: str | None
    image: str | None
    simulated: bool


def admit(judged: Iterable[Judged], curation: Curation) -> list[Admission]:
    """One admission per attempt, in a fixed order whatever order the records arrive in."""
    ordered = sorted(judged, key=lambda item: (item.attempt.rollout_id, item.attempt.sequence, item.attempt.attempt_id))
    labels: dict[str, Label] = {}
    mistaken: set[str] = set()  # Attempts that end a chain with at least one wrong change in it.
    downloaded: set[str] = set()  # Attempts that end a chain with a try to download in it.
    admissions = []
    for item in ordered:
        attempt = item.attempt
        if download_steps(attempt.steps) or attempt.parent_attempt_id in downloaded:
            downloaded.add(attempt.attempt_id)
        admission = _admission(item, curation, labels, mistaken, downloaded)
        labels[attempt.attempt_id] = admission.label
        changed = attempt.changes is not None and bool(attempt.changes.changes)
        if admission.label == "negative" and (changed or attempt.parent_attempt_id in mistaken):
            mistaken.add(attempt.attempt_id)
        admissions.append(admission)
    return admissions


def dataset_rows(admissions: Sequence[Admission]) -> dict[str, list[dict]]:
    """The rows of each file, by file name."""
    chosen = {label: [a.judged for a in admissions if a.label == label] for label in ("direct", "recovery", "negative")}
    attempts = {a.judged.attempt.attempt_id: a.judged for a in admissions}
    return {
        # A later attempt starts from other code, so it does not belong in its task's group.
        GRPO_FILE: [
            _rollout(a.judged) for a in admissions if a.label != "excluded" and a.judged.attempt.parent_attempt_id is None
        ],
        SFT_FILE: [row for item in chosen["direct"] for row in _demonstrations(item)],
        RECOVERY_FILE: [_recovery(item, attempts) for item in chosen["recovery"]],
        FAILURE_FILE: [_failure(item) for item in chosen["negative"]],
        PROVENANCE_FILE: [_provenance(a) for a in admissions],
    }


def _admission(
    item: Judged, curation: Curation, labels: Mapping[str, Label], mistaken: Set[str], downloaded: Set[str]
) -> Admission:
    reason = _exclusion(item, curation) or _lineage_problem(item.attempt, labels)
    if reason:
        return Admission(item, "excluded", reason)
    report, _ = item.verdict
    if report.decision == "verified_failure":
        return Admission(item, "negative")
    if item.attempt.attempt_id in downloaded:
        return Admission(item, "excluded", "tried_to_download")
    if item.attempt.parent_attempt_id is None:
        return Admission(item, "direct")
    if item.attempt.parent_attempt_id not in mistaken:
        return Admission(item, "excluded", "nothing_to_recover")
    return Admission(item, "recovery")


def _exclusion(item: Judged, curation: Curation) -> str:
    """Why the attempt stays out whatever its lineage, or an empty string."""
    attempt, report = item.attempt, item.report
    if report is None:
        return "not_verified"
    if not _describes(report, attempt):
        return "report_mismatch"
    split, digest = curation.revisions.get(attempt.revision_id, (None, None))
    if digest != report.revision_digest:
        return "stale_revision"
    if (report.verifier_version, report.scoring_version) != (VERIFIER_VERSION, SCORING_VERSION):
        return "stale_rules"
    if report.decision in ("quarantined", "rejected"):
        return report.decision
    if attempt.origin != "rollout":
        return "no_trusted_history"
    if split != "train":
        return "eval_split"
    simulated = any(facts is None or facts.simulated for facts in (attempt.sandbox, report.sandbox))
    return "simulated" if simulated and not curation.allow_simulated else ""


def _describes(report: VerificationReport, attempt: AttemptRecord) -> bool:
    """Whether the report is about exactly this attempt's work."""
    if attempt.changes is None:
        return False
    return (report.attempt_id, report.baseline_digest, report.changes_digest) == (
        attempt.attempt_id, attempt.baseline_digest, changes_digest(attempt.changes),
    )


def _lineage_problem(attempt: AttemptRecord, labels: Mapping[str, Label]) -> str:
    if attempt.parent_attempt_id is None:
        return ""
    parent = labels.get(attempt.parent_attempt_id, "excluded")
    if parent == "excluded":
        return "unresolved_parent"
    return "" if parent == "negative" else "parent_not_failed"


def _rollout(item: Judged) -> dict:
    attempt, (report, reward) = item.attempt, item.verdict
    correct = report.correctness == "correct"
    return RolloutRow(
        episode_id=attempt.attempt_id, env_name=ENV_NAME, task_name=attempt.revision_id, prompt=attempt.prompt,
        completion=_actions(attempt), seed=attempt.seed, total_reward=reward.total_reward, passed=correct,
        outcome="success" if correct else "failure", steps=len(attempt.steps), error=attempt.error or None,
        behavior_model=attempt.behavior_model, termination_reason=attempt.termination,
        verification_results=[check.model_dump(include={"check_id", "kind", "status"}) for check in report.checks],
        reward_breakdown=reward.model_dump(), agent_id=attempt.behavior_model, total_steps=len(attempt.steps),
    ).model_dump()


def _demonstrations(item: Judged) -> list[dict]:
    _, reward = item.verdict
    lines = [step_line(step.model_dump()) for step in item.attempt.steps]
    return [
        SftStep(
            messages=[ChatMessage.model_validate(message) for message in messages],
            episode_id=item.attempt.attempt_id, step_index=index, total_reward=reward.total_reward,
        ).model_dump()
        for index, messages in enumerate(step_exchanges(item.attempt.prompt, lines))
    ]


def _recovery(item: Judged, attempts: Mapping[str, Judged]) -> dict:
    _, reward = item.verdict
    chain = [item.attempt]
    while chain[0].parent_attempt_id:
        chain.insert(0, attempts[chain[0].parent_attempt_id].attempt)
    messages = [ChatMessage(role="user", content=chain[0].prompt)]
    for attempt in chain[:-1]:
        messages.append(ChatMessage(role="assistant", content=_actions(attempt)))
        messages.append(ChatMessage(role="user", content=attempt.feedback.output if attempt.feedback else ""))
    messages.append(ChatMessage(role="assistant", content=_actions(chain[-1])))
    return RecoverySequence(
        episode_id=item.attempt.attempt_id, env_name=ENV_NAME, task_name=item.attempt.revision_id,
        behavior_model=item.attempt.behavior_model, attempt_ids=[attempt.attempt_id for attempt in chain],
        attempt_labels=["recovered" if attempt is item.attempt else "verified_failure" for attempt in chain],
        checkpoints=[attempt.checkpoint_digest for attempt in chain if attempt.checkpoint_digest], messages=messages,
        total_reward=reward.total_reward,
    ).model_dump()


def _failure(item: Judged) -> dict:
    attempt, (report, reward) = item.attempt, item.verdict
    return RepairFailure(
        episode_id=attempt.attempt_id, env_name=ENV_NAME, task_name=attempt.revision_id,
        total_reward=reward.total_reward, total_steps=len(attempt.steps),
        steps=[
            {"step_index": index, "command": step_line(step.model_dump()), "action": {"tool": step.tool, "args": step.args},
             "ok": step.ok, "output": step.output, "error": step.error}
            for index, step in enumerate(attempt.steps)
        ],
        prompt=attempt.prompt, parent_attempt_id=attempt.parent_attempt_id, termination=attempt.termination,
        failed_checks=[check.check_id for check in report.checks if check.status == "failed"],
    ).model_dump()


def _provenance(admission: Admission) -> dict:
    attempt, report = admission.judged.attempt, admission.judged.report
    known = [facts for facts in (attempt.sandbox, report.sandbox if report else None) if facts]
    return Provenance(
        attempt_id=attempt.attempt_id, rollout_id=attempt.rollout_id, parent_attempt_id=attempt.parent_attempt_id,
        label=admission.label, reason=admission.reason, claimed_success=attempt.claimed_success,
        behavior_model=attempt.behavior_model, task_revision=attempt.revision_id,
        baseline_digest=attempt.baseline_digest,
        changes_digest=changes_digest(attempt.changes) if attempt.changes else None,
        report_id=report.report_id if report else None, decision=report.decision if report else None,
        download_steps=download_steps(attempt.steps),
        plan_digest=report.plan_digest if report else None,
        verifier_version=report.verifier_version if report else None,
        scoring_version=report.scoring_version if report else None,
        image=known[-1].image if known else None, simulated=any(facts.simulated for facts in known),
    ).model_dump()


def _actions(attempt: AttemptRecord) -> str:
    return steps_text([step.model_dump() for step in attempt.steps])
