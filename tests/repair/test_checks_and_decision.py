"""Checks read observations, the decision reads checks, and the rubric reads the decision. No sandbox is involved."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from forge.contracts.repair import CheckRecord, Violation
from forge.repair.checks import CheckSpec, Observation, evaluate_check
from forge.repair.decision import decide, reward_for

SPEC = CheckSpec.model_validate({
    "id": "t1", "kind": "target", "description": "private words",
    "steps": [{"argv": ["apply"]}, {"argv": ["show"], "stdout_json": {"rows": [{"id": 1}, {"id": 2}]}}],
    "invariants": [{"kind": "unique", "path": "rows", "by": ["id"]}],
})


def _seen(stdout: object = None, **fields) -> Observation:
    text = stdout if isinstance(stdout, str) else json.dumps(stdout)
    return Observation(**{"ended": "exited", "exit_code": 0, "stdout": text, "sandbox_healthy": True, **fields})


GOOD = [_seen("done"), _seen({"rows": [{"id": 1}, {"id": 2}]})]


def test_matching_observations_pass():
    assert evaluate_check(SPEC, GOOD).status == "passed"


@pytest.mark.parametrize("last, reason", [
    (_seen({"rows": [{"id": 1}]}), "unexpected_output"),
    (_seen("rows: 1"), "malformed_output"),
    (_seen(""), "malformed_output"),
    (_seen({"rows": [{"id": 1}, {"id": 2}]}, exit_code=1), "unexpected_exit"),
    (_seen("", ended="timed_out", exit_code=None), "time_limit"),
    (_seen("", ended="output_limit", exit_code=None), "output_limit"),
])
def test_wrong_behavior_with_a_healthy_sandbox_is_a_failure(last, reason):
    record = evaluate_check(SPEC, [GOOD[0], last])
    assert (record.status, record.reason) == ("failed", reason)


@pytest.mark.parametrize("observations", [
    [],
    [GOOD[0]],
    [GOOD[0], _seen("", exit_code=1, sandbox_healthy=False)],
    [GOOD[0], _seen("", ended="timed_out", exit_code=None, sandbox_healthy=False)],
])
def test_missing_or_untrusted_observations_are_inconclusive_not_failures(observations):
    assert evaluate_check(SPEC, observations).status == "inconclusive"


def test_true_is_not_equal_to_one():
    spec = CheckSpec.model_validate({"id": "r1", "kind": "regression", "description": "", "steps": [{"argv": ["x"], "stdout_json": {"n": 1}}]})
    assert evaluate_check(spec, [_seen({"n": True})]).status == "failed"
    assert evaluate_check(spec, [_seen({"n": 1})]).status == "passed"


def test_a_broken_invariant_fails_even_without_an_expected_output():
    spec = CheckSpec.model_validate({**SPEC.model_dump(exclude_unset=True), "steps": [{"argv": ["apply"]}, {"argv": ["show"]}]})
    record = evaluate_check(spec, [GOOD[0], _seen({"rows": [{"id": 1}, {"id": 1}]})])
    assert (record.status, record.reason) == ("failed", "invariant_broken")


def test_a_check_that_observes_nothing_is_refused():
    with pytest.raises(ValidationError, match="observes nothing"):
        CheckSpec.model_validate({"id": "t1", "kind": "target", "description": "", "steps": [{"argv": ["x"]}]})


def _records(**statuses: str) -> list[CheckRecord]:
    return [CheckRecord(check_id=i, kind="target", status=s, reason="") for i, s in statuses.items()]


def test_every_required_check_passing_is_accepted_with_full_reward():
    verdict = decide(["a", "b"], _records(a="passed", b="passed"))
    assert (verdict.decision, verdict.correctness, verdict.evidence_complete) == ("accepted", "correct", True)
    assert reward_for(verdict, _records(a="passed", b="passed")).total_reward == 1.0


def test_one_failed_required_check_controls_the_verdict():
    records = _records(a="passed", b="failed")
    verdict = decide(["a", "b"], records)
    assert (verdict.decision, verdict.correctness) == ("verified_failure", "incorrect")
    assert reward_for(verdict, records).total_reward == 0.0


@pytest.mark.parametrize("required, records, reason", [
    ([], [], "no_required_checks"),
    (["a", "b"], _records(a="passed"), "missing_check:b"),
    (["a"], [], "missing_check:a"),
    (["a"], _records(a="passed") + _records(a="failed"), "conflicting_check:a"),
    (["a"], _records(a="passed", z="passed"), "unplanned_check:z"),
    (["a", "b"], _records(a="failed", b="inconclusive"), "inconclusive_check:b"),
])
def test_incomplete_evidence_is_quarantined_with_no_reward(required, records, reason):
    verdict = decide(required, records)
    assert (verdict.decision, verdict.correctness, verdict.evidence_complete) == ("quarantined", "unknown", False)
    assert reason in verdict.reasons
    assert reward_for(verdict, records) is None


def test_a_malformed_status_cannot_become_a_record():
    with pytest.raises(ValidationError):
        CheckRecord(check_id="a", kind="target", status="ok", reason="")


def test_a_policy_breach_is_rejected_even_when_every_check_passed():
    verdict = decide(["a"], _records(a="passed"), violations=[Violation(code="out_of_scope", path="tests/t.py")])
    assert verdict.decision == "rejected"
    assert verdict.reasons == ("out_of_scope:tests/t.py",)
    assert reward_for(verdict, _records(a="passed")) is None


def test_a_verifier_problem_quarantines_even_when_every_check_passed():
    verdict = decide(["a"], _records(a="passed"), problems=["wrong_baseline"])
    assert (verdict.decision, verdict.reasons) == ("quarantined", ("wrong_baseline",))


def test_checks_and_scoring_load_no_provider_network_or_database_code():
    code = (
        "import sys, forge.repair.checks, forge.repair.decision, forge.repair.intake, forge.repair.dataset;"
        "print([m for m in ('docker','daytona','httpx','sqlalchemy','anthropic','openai','backend') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
