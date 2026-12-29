"""The one use case behind the API, the worker, and the CLI, against a real database."""
from __future__ import annotations

import json

import pytest

from backend.app.models import RepairAttempt, RepairReport
from backend.app.services import repair_registry, repair_service
from backend.app.services.repair_registry import ConflictingRecord
from backend.app.services.repair_service import NothingToVerify, RolloutExists, UnknownAttempt
from forge.contracts.repair import ChangeSet
from forge.repair import verifier as verifier_module
from forge.repair.rollout import RolloutRequest
from forge.repair.tasks import UnknownRevision
from forge.sandbox.errors import SandboxFailure
from tests.repair.support import (
    DIRECT,
    PRIVATE_MARKER,
    RECOVERY,
    ScriptedPolicy,
    approved,
    catalog,
    external,
    solution_changes,
    with_extra,
)


def _submit(service, db, name="reference", request_id="req-1", changes=None) -> str:
    changes = changes or solution_changes(approved(), name)
    return repair_service.submit(db, catalog(), external(changes, request_id))


def _rollout(service, db, *choices, rollout_id="roll-1"):
    return service.rollout(db, approved().revision_id, ScriptedPolicy(*choices), RolloutRequest(rollout_id, "scripted:test"))


def test_an_outside_patch_is_verified_without_an_agent_sandbox(service, db, provider):
    report = service.verify(db, _submit(service, db))
    assert report.decision == "accepted"
    assert [policy.role for policy in provider.created] == ["verifier"]


def test_the_same_patch_gets_the_same_checks_from_a_rollout_and_from_outside(service, db):
    [attempt] = _rollout(service, db, *DIRECT)
    inside = service.verify(db, attempt.attempt_id)
    outside = service.verify(db, _submit(service, db, changes=attempt.changes))
    assert inside.checks == outside.checks and inside.decision == outside.decision


def test_an_outside_submission_records_no_history_and_no_claim(service, db):
    attempt = repair_registry.get_attempt(db, _submit(service, db))
    assert (attempt.origin, attempt.steps, attempt.claimed_success) == ("external", (), False)


def test_a_repeated_submission_is_one_attempt_and_a_changed_one_conflicts(service, db):
    assert _submit(service, db) == _submit(service, db)
    assert db.query(RepairAttempt).count() == 1
    with pytest.raises(ConflictingRecord):
        _submit(service, db, name="skip_seen_batch")


def test_an_unapproved_revision_is_refused_before_anything_is_stored(service, db):
    with pytest.raises(UnknownRevision):
        repair_service.submit(db, catalog(), external(ChangeSet(), revision_id="batch_replay@000000000000"))
    assert db.query(RepairAttempt).count() == 0


def test_repeated_delivery_returns_the_stored_report_and_runs_nothing(service, db, provider):
    attempt_id = _submit(service, db)
    first = service.verify(db, attempt_id)
    ran = len(provider.created)
    assert service.verify(db, attempt_id) == first
    assert len(provider.created) == ran
    assert db.query(RepairReport).count() == 1


def test_two_deliveries_at_once_store_one_report(service, db, session_factory, monkeypatch):
    attempt_id = _submit(service, db)
    verify = verifier_module.RepairVerifier.verify

    def slower_twin(self, *args, **kwargs):
        monkeypatch.setattr(verifier_module.RepairVerifier, "verify", verify)
        with session_factory() as other:
            service.verify(other, attempt_id)
        return verify(self, *args, **kwargs)

    monkeypatch.setattr(verifier_module.RepairVerifier, "verify", slower_twin)
    report = service.verify(db, attempt_id)
    assert report.decision == "accepted"
    assert db.query(RepairReport).count() == 1


def test_an_outage_is_quarantined_and_a_later_try_settles_it_beside_it(service, db, provider):
    attempt_id = _submit(service, db)
    provider.create_failures = 1
    assert service.verify(db, attempt_id).decision == "quarantined"
    settled = service.verify(db, attempt_id)
    assert (settled.decision, settled.try_number) == ("accepted", 2)
    assert [r.decision for r in repair_registry.reports(db, attempt_id)] == ["quarantined", "accepted"]
    assert repair_registry.authoritative_report(db, attempt_id) == settled


def test_new_scoring_rules_add_a_report_and_keep_the_old_one(service, db, monkeypatch):
    attempt_id = _submit(service, db)
    old = service.verify(db, attempt_id)
    monkeypatch.setattr(verifier_module, "SCORING_VERSION", "binary_final_state/2")
    new = service.verify(db, attempt_id)
    assert new.report_id != old.report_id
    assert repair_registry.reports(db, attempt_id) == [old, new]


def test_cancelling_a_verification_leaves_it_retryable(service, db, provider):
    attempt_id = _submit(service, db)
    report = service.verify(db, attempt_id, cancelled=lambda: bool(provider.machines))
    assert (report.decision, report.reasons[0]) == ("quarantined", "cancelled")
    assert provider.machines == {}
    assert service.verify(db, attempt_id).decision == "accepted"


def test_a_rollout_stores_each_attempt_with_its_lineage(service, db):
    failed, recovered = _rollout(service, db, *RECOVERY)
    assert repair_registry.get_attempt(db, failed.attempt_id) == failed
    assert repair_registry.get_attempt(db, recovered.attempt_id).parent_attempt_id == failed.attempt_id


def test_a_rollout_id_is_used_once(service, db, provider):
    _rollout(service, db, *DIRECT)
    ran = len(provider.created)
    with pytest.raises(RolloutExists):
        _rollout(service, db, *DIRECT)
    assert len(provider.created) == ran


def test_an_attempt_cut_short_is_stored_and_never_verified(service, db, provider):
    provider.dies_after = 1
    with pytest.raises(SandboxFailure):
        _rollout(service, db, *DIRECT)
    provider.dies_after = None
    assert repair_registry.get_attempt(db, "roll-1-a1").termination == "infrastructure_error"
    with pytest.raises(NothingToVerify):
        service.verify(db, "roll-1-a1")
    assert db.query(RepairReport).count() == 0


def test_an_unknown_attempt_is_named(service, db):
    with pytest.raises(UnknownAttempt, match="nope"):
        service.verify(db, "nope")


def test_only_the_restricted_column_holds_what_the_checks_saw(service, db):
    service.verify(db, _submit(service, db, name="skip_seen_batch"))
    [row] = db.query(RepairReport).all()
    assert "accepted" in json.dumps(json.loads(row.evidence_json))
    assert "stdout" in row.evidence_json and "stdout" not in row.report_json
    assert PRIVATE_MARKER not in row.evidence_json + row.report_json


def test_a_rejected_submission_is_kept_for_audit(service, db):
    changes = with_extra(solution_changes(approved(), "reference"), "tests/test_batchledger.py", b"")
    attempt_id = _submit(service, db, changes=changes)
    assert service.verify(db, attempt_id).decision == "rejected"
    assert repair_registry.get_attempt(db, attempt_id).changes == changes
