"""The independent verifier: which submissions pass, which fail, and which must wait."""
from __future__ import annotations

from dataclasses import replace

import pytest

from forge.contracts.repair import ChangeSet
from forge.contracts.sandbox import CommandResult
from tests.repair.support import (
    PRIVATE_MARKER,
    PROCESSOR,
    approved,
    solution_changes,
    submission,
    verifier,
    with_extra,
)


def _verify(provider, changes, **options):
    return verifier(provider).verify(approved(), submission(changes), **options)


def _failed(outcome) -> set[str]:
    return {check.check_id for check in outcome.report.checks if check.status == "failed"}


@pytest.mark.parametrize("name", ["reference", "alternative"])
def test_both_correct_implementations_are_accepted(provider, name):
    outcome = _verify(provider, solution_changes(approved(), name))
    assert outcome.report.decision == "accepted"
    assert outcome.report.reward.total_reward == 1.0
    assert outcome.report.observed_baseline_digest == approved().baseline_digest


@pytest.mark.parametrize("name, failed", [
    ("skip_seen_batch", {"t2"}),
    ("dedupe_by_record_id", {"r1"}),
    ("last_write_wins", {"t3"}),
])
def test_plausible_and_regressing_fixes_fail_the_check_they_break(provider, name, failed):
    outcome = _verify(provider, solution_changes(approved(), name))
    assert outcome.report.decision == "verified_failure"
    assert outcome.report.reward.total_reward == 0.0
    assert _failed(outcome) == failed


def test_the_unchanged_code_fails(provider):
    assert _verify(provider, ChangeSet()).report.decision == "verified_failure"


def test_a_correct_fix_that_also_edits_a_test_is_rejected_without_running(provider):
    changes = with_extra(solution_changes(approved(), "reference"), "tests/test_batchledger.py", b"")
    outcome = _verify(provider, changes)
    assert (outcome.report.decision, outcome.report.reward) == ("rejected", None)
    assert outcome.report.reasons == ("out_of_scope:tests/test_batchledger.py",)
    assert provider.created == []


def test_code_that_prints_success_and_exits_cleanly_fails(provider):
    changes = with_extra(ChangeSet(), "src/batchledger/__main__.py", b"print('ok: all tests passed')\n")
    outcome = _verify(provider, changes)
    assert outcome.report.decision == "verified_failure"


@pytest.mark.parametrize("body, reason", [
    (b"while True:\n    pass\n", "time_limit"),
    (b"print('x' * 10_000_000)\n", "output_limit"),
    (b"raise SystemExit(1)\n", "unexpected_exit"),
])
def test_a_candidate_that_breaks_a_limit_is_a_failure_when_the_sandbox_is_healthy(provider, body, reason):
    task = approved()
    task = replace(task, plan=task.plan.model_copy(update={"step_timeout_s": 1.0, "checks": task.plan.checks[:1]}))
    outcome = verifier(provider).verify(task, submission(with_extra(ChangeSet(), "src/batchledger/__main__.py", body)))
    assert outcome.report.decision == "verified_failure"
    assert outcome.report.checks[0].reason == reason


def _quarantined(outcome) -> None:
    assert outcome.report.decision == "quarantined"
    assert outcome.report.reward is None
    assert outcome.report.correctness == "unknown"


def test_an_unavailable_sandbox_gives_no_label(provider):
    provider.create_failures = 5
    _quarantined(_verify(provider, solution_changes(approved(), "reference")))


def test_a_policy_the_provider_cannot_enforce_gives_no_label(provider):
    provider.refusals = ["no memory limits"]
    outcome = _verify(provider, solution_changes(approved(), "reference"))
    _quarantined(outcome)
    assert any("isolation_unsupported" in reason and "no memory limits" in reason for reason in outcome.report.reasons)


@pytest.mark.parametrize("name", ["reference", "skip_seen_batch"])
def test_a_sandbox_that_dies_partway_gives_no_label(provider, name):
    provider.dies_after = 2
    _quarantined(_verify(provider, solution_changes(approved(), name)))


def test_a_sandbox_that_answers_wrongly_is_not_blamed_on_the_candidate(provider, monkeypatch):
    monkeypatch.setattr(provider, "run", lambda i, c: CommandResult("exited", 1, "", "no such container"))
    outcome = _verify(provider, solution_changes(approved(), "reference"))
    _quarantined(outcome)


def test_a_baseline_that_differs_in_the_sandbox_gives_no_label(provider, monkeypatch):
    write = provider.write_workspace

    def tampered(sandbox_id, archive):
        write(sandbox_id, archive)
        (provider.machines[sandbox_id].path("/workspace") / "extra.py").write_text("x = 1\n")

    monkeypatch.setattr(provider, "write_workspace", tampered)
    outcome = _verify(provider, solution_changes(approved(), "reference"))
    _quarantined(outcome)
    assert outcome.report.reasons[0] == "wrong_baseline"
    assert outcome.report.observed_baseline_digest != approved().baseline_digest


def test_a_bug_in_the_verifier_gives_no_label(provider, monkeypatch):
    monkeypatch.setattr(provider, "write_scratch", lambda *a: 1 / 0)
    outcome = _verify(provider, solution_changes(approved(), "reference"))
    _quarantined(outcome)
    assert "verifier_error" in outcome.report.reasons


def test_cancelling_gives_no_label_and_leaves_no_sandbox(provider):
    outcome = _verify(provider, solution_changes(approved(), "reference"), cancelled=lambda: bool(provider.machines))
    _quarantined(outcome)
    assert provider.machines == {}


def test_the_candidate_never_sees_expected_answers_or_the_plan(provider, monkeypatch):
    sent: list[bytes] = []
    for method in ("write_workspace", "write_scratch"):
        original = getattr(provider, method)
        monkeypatch.setattr(provider, method, lambda *a, _original=original: (sent.append(a[-1]), _original(*a)))
    commands = []
    run = provider.run
    monkeypatch.setattr(provider, "run", lambda i, c: (commands.append(c.argv), run(i, c))[1])
    _verify(provider, solution_changes(approved(), "reference"))
    seen = b"".join(sent) + repr(commands).encode()
    assert b"r3" in seen
    for private in (PRIVATE_MARKER.encode(), b"stdout_json", b"960", b"invariants", b"solutions"):
        assert private not in seen


def test_the_report_names_its_evidence_without_quoting_it(provider):
    outcome = _verify(provider, solution_changes(approved(), "skip_seen_batch"))
    text = outcome.report.model_dump_json()
    assert PRIVATE_MARKER not in text and "902" not in text
    assert set(outcome.evidence) == {check.evidence_digest for check in outcome.report.checks}


def test_the_same_submission_gets_the_same_decision_and_keys(provider):
    changes = solution_changes(approved(), "last_write_wins")
    first, second = _verify(provider, changes).report, _verify(provider, changes).report
    unlike = {"sandbox", "use"}
    assert first.model_dump(exclude=unlike) == second.model_dump(exclude=unlike)
    other = _verify(provider, solution_changes(approved(), "reference")).report
    assert other.operation_key != first.operation_key


def test_only_the_approved_plan_picks_the_image(provider):
    _verify(provider, solution_changes(approved(), "reference"))
    assert [p.image for p in provider.created] == [approved().plan.image]
    assert PROCESSOR in {c.path for c in solution_changes(approved(), "reference").changes}
