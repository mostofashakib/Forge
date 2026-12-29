"""A success claim in agent-reachable state never certifies itself: false, absent, and conflicting reports differ."""
from __future__ import annotations

import pytest

from forge.contracts import (
    CheckResult,
    GroupVerificationSpec,
    InitialTest,
    InitialTestSuite,
    VerificationResult,
    VerifierGroup,
)
from forge.runtime.trust_boundary.adapters.code import CodeAdapter
from forge.runtime.trust_boundary.boundary import VerifierTrustBoundary

SPEC = GroupVerificationSpec(group=VerifierGroup.CODE)


def _suite_check(state: dict) -> CheckResult | None:
    checks = CodeAdapter().verify(SPEC, state, None, None)
    return next((check for check in checks if check.name == "code:test_suite"), None)


@pytest.mark.parametrize("key", ["tests_passed", "pytest_passed"])
def test_an_explicit_false_report_is_a_failed_check(key):
    check = _suite_check({"exit_code": 0, key: False})
    assert check is not None and not check.passed


def test_an_absent_report_adds_no_suite_check():
    assert _suite_check({"exit_code": 0}) is None


def test_conflicting_reports_fail_and_say_so():
    check = _suite_check({"tests_passed": True, "pytest_passed": False})
    assert check is not None and not check.passed
    assert "conflict" in check.evidence


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_a_malformed_report_is_not_a_pass(value):
    check = _suite_check({"tests_passed": value})
    assert check is not None and not check.passed


def test_agreeing_true_reports_still_pass():
    assert _suite_check({"tests_passed": True, "pytest_passed": True}).passed


def test_code_state_with_no_evidence_fails_verification():
    report = VerifierTrustBoundary().evaluate({}, None, {"metadata": {}}, spec=SPEC)
    assert not report.passed


def test_an_empty_check_list_cannot_certify():
    assert not VerificationResult.from_checks("empty", []).passed


def test_a_private_test_that_asserts_nothing_fails():
    suite = InitialTestSuite(suite_id="s", tests=[InitialTest(id="t", name="t", test_code="assert True")])
    assert not suite.execute_isolated({}, None)[0].passed


@pytest.mark.parametrize("group", list(VerifierGroup))
def test_no_group_certifies_an_episode_it_could_not_check(group):
    report = VerifierTrustBoundary().evaluate({}, None, {"metadata": {}}, spec=GroupVerificationSpec(group=group))
    assert not report.passed
    assert len([check for check in report.checks if check.name.endswith(":no_evidence")]) == 1


def test_a_group_declared_on_the_task_itself_reaches_its_own_adapter():
    declared = {"verifier_group": "code", "metadata": {"rules": {"exit_code": 0}}}
    assert VerifierTrustBoundary().resolve_group_spec(declared).group is VerifierGroup.CODE
    report = VerifierTrustBoundary().evaluate({"exit_code": 1}, None, declared)
    assert not report.passed


def test_a_group_spec_declared_on_the_task_itself_is_used():
    spec = {"group": "data", "expected_state": {"done": True}}
    assert VerifierTrustBoundary().resolve_group_spec({"group_spec": spec}).expected_state == {"done": True}
