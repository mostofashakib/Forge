"""Rollouts: direct success, recovery with lineage, and what the agent can and cannot reach."""
from __future__ import annotations

import pytest

from forge.repair.trees import apply_changes, tree_digest
from forge.sandbox.errors import SandboxCancelled, SandboxFailure
from forge.taskfactory.policy import PolicyError, Submit
from tests.repair.support import (
    DIRECT,
    PLAUSIBLE,
    PRIVATE_MARKER,
    PROCESSOR,
    RECOVERY,
    ScriptedPolicy,
    approved,
    rollout,
    shell,
    submission,
    verifier,
    write_solution,
)


def _decision(provider, attempt) -> str:
    return verifier(provider).verify(approved(), submission(attempt.changes, attempt.attempt_id)).report.decision


def test_a_direct_fix_takes_one_attempt_and_is_accepted(provider):
    [attempt] = rollout(provider, *DIRECT)
    assert (attempt.sequence, attempt.parent_attempt_id, attempt.termination) == (1, None, "submitted")
    assert attempt.claimed_success and attempt.feedback.passed
    assert attempt.started_from_digest == approved().baseline_digest
    assert _decision(provider, attempt) == "accepted"


def test_a_recovery_keeps_the_failed_attempt_and_its_checkpoint(provider):
    failed, recovered = rollout(provider, *RECOVERY)
    assert not failed.feedback.passed and recovered.feedback.passed
    assert recovered.parent_attempt_id == failed.attempt_id
    assert recovered.started_from_digest == failed.checkpoint_digest
    assert failed.checkpoint_digest == tree_digest(apply_changes(approved().baseline, failed.changes))
    assert [_decision(provider, a) for a in (failed, recovered)] == ["verified_failure", "accepted"]


def test_the_recovering_agent_starts_in_a_new_sandbox_and_sees_its_feedback(provider):
    policy = ScriptedPolicy(*RECOVERY)
    failed, recovered = rollout(provider, policy=policy)
    assert failed.sandbox.sandbox_id != recovered.sandbox.sandbox_id
    shown = policy.seen[2][-1]
    assert not shown.result.ok and "test_a_resent_batch_is_not_counted_twice" in shown.result.error
    assert len(recovered.steps) == 1


def test_a_branch_cannot_change_its_parent(provider):
    failed, recovered = rollout(provider, *RECOVERY)
    before = failed.model_dump()
    apply_changes(apply_changes(approved().baseline, failed.changes), recovered.changes)
    assert failed.model_dump() == before
    with pytest.raises(Exception, match="frozen"):
        failed.checkpoint_digest = "other"


def test_a_plausible_fix_passes_public_feedback_and_fails_verification(provider):
    [attempt] = rollout(provider, *PLAUSIBLE)
    assert attempt.claimed_success and attempt.feedback.passed
    assert _decision(provider, attempt) == "verified_failure"


def test_attempts_stop_at_the_task_limit(provider):
    attempts = rollout(provider, *[Submit()] * 10)
    assert [a.sequence for a in attempts] == [1, 2, 3]


def test_running_out_of_steps_is_recorded(provider):
    attempts = rollout(provider, *[shell("true")] * 100)
    assert attempts[0].termination == "budget"
    assert not attempts[0].claimed_success
    assert len(attempts[0].steps) == approved().spec.step_budget


def test_each_attempt_is_recorded_before_the_next_starts(provider):
    order: list[tuple[str, int]] = []
    rollout(provider, *RECOVERY, record=lambda attempt: order.append((attempt.attempt_id, len(provider.created))))
    assert order == [("roll-1-a1", 1), ("roll-1-a2", 2)]


def test_a_move_the_environment_cannot_run_ends_the_attempt(provider):
    attempts = rollout(provider, PolicyError("no such tool"), Submit(), Submit())
    assert attempts[0].termination == "policy_error"
    assert "no such tool" in attempts[0].error


def test_a_dead_sandbox_is_recorded_as_infrastructure_with_nothing_to_grade(provider):
    provider.dies_after = 1
    seen = []
    with pytest.raises(SandboxFailure):
        rollout(provider, *DIRECT, record=seen.append)
    [attempt] = seen
    assert (attempt.termination, attempt.changes, attempt.checkpoint_digest) == ("infrastructure_error", None, None)
    assert provider.machines == {}


@pytest.mark.parametrize("choices, asked", [
    ((shell("true"), shell("ls"), shell("ls"), Submit()), 2),  # Gone before a command.
    ((shell("true"), Submit()), 2),  # Gone before the work is collected.
])
def test_a_sandbox_that_ended_is_an_outage_and_not_the_agents_mistake(provider, choices, asked):
    """Its lease runs out while the model thinks. Docker then reports exit code 1 for every command."""
    provider.dies_after, provider.dies_like_docker = 1, True
    seen, policy = [], ScriptedPolicy(*choices)
    with pytest.raises(SandboxFailure, match="no longer answers"):
        rollout(provider, policy=policy, record=seen.append)
    assert (seen[0].termination, seen[0].changes) == ("infrastructure_error", None)
    assert [step.ok for step in seen[0].steps] == [True]
    assert len(policy.seen) == asked


def test_a_command_that_fails_in_a_healthy_sandbox_is_shown_to_the_agent(provider):
    [attempt] = rollout(provider, shell("exit 3"), write_solution("reference"), Submit())
    assert [step.ok for step in attempt.steps] == [False, True]
    assert attempt.termination == "submitted"


def test_a_provider_outage_is_recorded_and_raised(provider):
    seen = []
    with pytest.raises(ConnectionError):
        rollout(provider, ConnectionError("model API down"), record=seen.append)
    assert seen[0].termination == "infrastructure_error"


def test_a_link_out_of_the_workspace_cannot_be_submitted(provider):
    [attempt] = rollout(provider, shell(f"ln -sf /etc/passwd {PROCESSOR}"), Submit())
    assert (attempt.termination, attempt.changes) == ("uncollectable", None)
    assert "not a plain file" in attempt.error


def test_files_only_the_agent_has_never_reach_the_verifier(provider, monkeypatch):
    [attempt] = rollout(provider, shell("echo cached > /scratch/cache; echo 1 > notes.txt"), write_solution("reference"), Submit())
    assert {c.path for c in attempt.changes.changes} == {PROCESSOR, "notes.txt"}
    outcome = verifier(provider).verify(approved(), submission(attempt.changes))
    assert outcome.report.decision == "rejected"
    assert outcome.report.reasons == ("out_of_scope:notes.txt",)


def test_the_agent_is_shown_nothing_private(provider):
    policy = ScriptedPolicy(shell("ls -R . .. 2>/dev/null; env; cat README.md"), Submit())
    attempts = rollout(provider, policy=policy)
    text = "".join(a.model_dump_json() for a in attempts) + repr(policy.seen)
    assert "README.md" in text
    assert PRIVATE_MARKER not in text and "solutions" not in text


def test_unknown_costs_stay_unknown(provider):
    [attempt] = rollout(provider, *DIRECT)
    assert attempt.use.cost_usd is None and attempt.use.tokens is None
    assert attempt.use.duration_s > 0


def test_cancelling_a_rollout_records_the_attempt_and_destroys_its_sandbox(provider):
    seen = []
    with pytest.raises(SandboxCancelled):
        rollout(provider, *DIRECT, record=seen.append, cancelled=lambda: bool(provider.machines))
    assert (seen[0].termination, seen[0].changes) == ("cancelled", None)
    assert provider.machines == {}


def test_each_attempt_records_only_the_tokens_it_used(provider):
    counts = iter([0, 120, 120, 200])
    failed, recovered = rollout(provider, *RECOVERY, tokens_used=lambda: next(counts))
    assert (failed.use.tokens, recovered.use.tokens) == (120, 80)
