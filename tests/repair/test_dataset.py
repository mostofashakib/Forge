"""Admission reads stored reports. It labels, separates, and excludes, and never decides correctness again."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from forge.contracts.dataset_rows import FailureEpisode, RolloutRow, SftStep
from forge.contracts.repair import AttemptStep, ChangeSet, Violation
from forge.repair.dataset import Curation, Judged, admit, dataset_rows
from tests.repair.records import REVISION, REVISION_DIGEST, attempt, facts, report

TRAIN = Curation(revisions={REVISION: ("train", REVISION_DIGEST)})


def _one(attempt_record, report_record, curation=TRAIN):
    [admission] = admit([Judged(attempt_record, report_record)], curation)
    return admission.label, admission.reason


def _recovery(first="failed", second="passed"):
    parent = attempt(1)
    child = attempt(2, parent=parent.attempt_id)
    return [Judged(parent, report(parent, first)), Judged(child, report(child, second))]


def test_an_accepted_first_attempt_is_a_direct_success():
    assert _one(attempt(), report(attempt())) == ("direct", "")


def test_a_failed_attempt_is_a_negative_even_when_the_agent_claimed_success():
    tried = attempt(claimed_success=True)
    assert _one(tried, report(tried, "failed")) == ("negative", "")


def test_a_success_after_a_verified_failure_is_a_recovery():
    assert [a.label for a in admit(_recovery(), TRAIN)] == ["negative", "recovery"]


OF = attempt()


@pytest.mark.parametrize("tried, judged, reason", [
    (OF, None, "not_verified"),
    (OF, report(OF, problems=["sandbox_failed"]), "quarantined"),
    (OF, report(OF, "failed", problems=["sandbox_failed"]), "quarantined"),
    (OF, report(OF, violations=[Violation(code="out_of_scope", path="tests/a.py")]), "rejected"),
    (attempt(origin="external"), report(OF), "no_trusted_history"),
    (attempt(sandbox=facts(simulated=True)), report(OF), "simulated"),
    (OF, report(OF, sandbox=facts(simulated=True)), "simulated"),
    (OF, report(OF, revision_digest="f" * 64), "stale_revision"),
    (OF, report(OF, verifier_version="repair-verifier/0"), "stale_rules"),
    (OF, report(OF, scoring_version="other/0"), "stale_rules"),
    (OF, report(OF, changes_digest="other"), "report_mismatch"),
    (OF, report(OF, attempt_id="another"), "report_mismatch"),
    (attempt(2, parent="roll-1-a1"), report(attempt(2)), "unresolved_parent"),
])
def test_everything_else_is_excluded_with_its_reason(tried, judged, reason):
    assert _one(tried, judged) == ("excluded", reason)


@pytest.mark.parametrize("revisions, reason", [
    ({REVISION: ("eval", REVISION_DIGEST)}, "eval_split"),
    ({}, "stale_revision"),
])
def test_eval_tasks_and_withdrawn_revisions_stay_out(revisions, reason):
    assert _one(attempt(), report(attempt()), Curation(revisions=revisions)) == ("excluded", reason)


def test_a_simulated_run_is_admitted_only_when_asked():
    tried = attempt(sandbox=facts(simulated=True))
    allowed = Curation(revisions=TRAIN.revisions, allow_simulated=True)
    assert _one(tried, report(tried), allowed) == ("direct", "")


@pytest.mark.parametrize("problems, label", [(["sandbox_failed"], "excluded")])
def test_a_success_whose_parent_has_no_verdict_is_not_called_a_recovery(problems, label):
    parent, child = _recovery()
    parent = Judged(parent.attempt, report(parent.attempt, problems=problems))
    assert [a.label for a in admit([parent, child], TRAIN)] == ["excluded", label]


def test_a_success_after_a_success_is_not_a_recovery():
    parent, child = _recovery(first="passed")
    assert [(a.label, a.reason) for a in admit([parent, child], TRAIN)] == [("direct", ""), ("excluded", "parent_not_failed")]


def test_a_recovery_through_two_failures_keeps_both():
    one, two, three = attempt(1), attempt(2, parent="roll-1-a1"), attempt(3, parent="roll-1-a2")
    judged = [Judged(one, report(one, "failed")), Judged(two, report(two, "failed")), Judged(three, report(three))]
    rows = dataset_rows(admit(judged, TRAIN))
    [sequence] = rows["recovery_sequences.jsonl"]
    assert sequence["attempt_labels"] == ["verified_failure", "verified_failure", "recovered"]


def test_each_kind_of_row_goes_to_its_own_file_in_the_shared_shapes():
    direct = attempt(1, "roll-2")
    judged = [*_recovery(), Judged(direct, report(direct))]
    rows = dataset_rows(admit(judged, TRAIN))
    assert [SftStep.model_validate(r).episode_id for r in rows["sft_pairs.jsonl"]] == ["roll-2-a1"]
    assert [FailureEpisode.model_validate(r).episode_id for r in rows["failure_dataset.jsonl"]] == ["roll-1-a1"]
    # A second attempt starts from other code than the first, so it does not belong in the same group.
    assert [(RolloutRow.model_validate(r).episode_id, r["passed"]) for r in rows["grpo_rollouts.parquet"]] == [
        ("roll-1-a1", False), ("roll-2-a1", True),
    ]


def test_a_recovery_row_shows_the_failure_the_feedback_and_the_fix():
    [row] = dataset_rows(admit(_recovery(), TRAIN))["recovery_sequences.jsonl"]
    assert [m["content"] for m in row["messages"]] == ["Fix the ledger.", "$ edit 1", "1 test failed", "$ edit 2"]
    assert row["attempt_ids"] == ["roll-1-a1", "roll-1-a2"]
    assert row["checkpoints"] == ["checkpoint-1", "checkpoint-2"]


def test_excluded_attempts_appear_only_in_provenance():
    bad, good = attempt(1, "roll-3"), attempt(1, "roll-4")
    judged = [Judged(bad, report(bad, problems=["sandbox_failed"])), Judged(good, report(good))]
    rows = dataset_rows(admit(judged, TRAIN))
    assert [(r["attempt_id"], r["label"], r["reason"]) for r in rows.pop("provenance.jsonl")] == [
        ("roll-3-a1", "excluded", "quarantined"), ("roll-4-a1", "direct", ""),
    ]
    assert "roll-3" not in json.dumps(rows)


def test_rows_do_not_depend_on_the_order_records_were_read():
    judged = _recovery()
    assert dataset_rows(admit(judged, TRAIN)) == dataset_rows(admit(judged[::-1], TRAIN))


def test_the_reward_is_the_reports_and_is_not_worked_out_again():
    scored = report(OF)
    odd = scored.model_copy(update={"reward": scored.reward.model_copy(update={"total_reward": 0.25})})
    [row] = dataset_rows(admit([Judged(OF, odd)], TRAIN))["grpo_rollouts.parquet"]
    assert row["total_reward"] == 0.25


@pytest.mark.parametrize("fields", [
    {"reward": None},
    {"decision": "quarantined", "correctness": "unknown"},
    {"decision": "accepted", "correctness": "incorrect"},
])
def test_a_report_that_contradicts_itself_cannot_exist(fields):
    with pytest.raises(ValidationError):
        report(OF, **fields)


def test_a_success_after_an_attempt_that_changed_nothing_is_not_a_recovery():
    idle, fixed = attempt(1, changes=ChangeSet()), attempt(2, parent="roll-1-a1")
    judged = [Judged(idle, report(idle, "failed")), Judged(fixed, report(fixed))]
    assert [(a.label, a.reason) for a in admit(judged, TRAIN)] == [("negative", ""), ("excluded", "nothing_to_recover")]


def test_one_real_mistake_in_the_chain_is_enough_for_a_recovery():
    idle, wrong, fixed = attempt(1, changes=ChangeSet()), attempt(2, parent="roll-1-a1"), attempt(3, parent="roll-1-a2")
    judged = [Judged(idle, report(idle, "failed")), Judged(wrong, report(wrong, "failed")), Judged(fixed, report(fixed))]
    assert [a.label for a in admit(judged, TRAIN)] == ["negative", "negative", "recovery"]


DOWNLOAD = (
    AttemptStep(tool="shell", args={"command": "ls"}, ok=True),
    AttemptStep(tool="shell", args={"command": "pip download cachetools"}, ok=False, error="no network"),
)


def test_an_accepted_attempt_that_tried_to_download_is_no_demonstration():
    tried = attempt(steps=DOWNLOAD)
    admissions = admit([Judged(tried, report(tried))], TRAIN)
    rows = dataset_rows(admissions)
    assert [(a.label, a.reason) for a in admissions] == [("excluded", "tried_to_download")]
    assert [(r["decision"], r["download_steps"]) for r in rows.pop("provenance.jsonl")] == [("accepted", [1])]
    assert not any(rows.values())


def test_a_failed_attempt_that_tried_to_download_is_still_a_negative():
    tried = attempt(steps=DOWNLOAD)
    assert _one(tried, report(tried, "failed")) == ("negative", "")


def test_a_try_to_download_anywhere_earlier_keeps_the_success_out():
    one, two = attempt(1, steps=DOWNLOAD), attempt(2, parent="roll-1-a1")
    three, other = attempt(3, parent="roll-1-a2"), attempt(1, "roll-2")
    judged = [Judged(one, report(one, "failed")), Judged(two, report(two, "failed")),
              Judged(three, report(three)), Judged(other, report(other))]
    assert [(a.label, a.reason) for a in admit(judged, TRAIN)] == [
        ("negative", ""), ("negative", ""), ("excluded", "tried_to_download"), ("direct", ""),
    ]
