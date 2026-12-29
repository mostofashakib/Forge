"""The dataset folder: from stored reports, the same twice, and with nothing private in it."""
from __future__ import annotations

import json
import shutil

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app.database import Base
from backend.app.services import repair_exports, repair_registry, repair_service
from backend.app.services.repair_service import RepairService
from forge.contracts.dataset_rows import RolloutRow, SftStep
from forge.repair.rollout import RolloutRequest
from forge.sandbox.lifecycle import SandboxLifecycle
from tests.backend.safety_helpers import ADULT_MARKER, make_gate
from tests.repair.support import (
    DIRECT,
    PLAUSIBLE,
    PRIVATE_MARKER,
    RECOVERY,
    ScriptedPolicy,
    approved,
    catalog,
    external,
    shell,
    solution_changes,
)
from tests.sandbox.simulated import SimulatedProvider


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A database holding a direct success, a recovery, a plausible wrong fix, an outage, and an outside patch."""
    path = tmp_path_factory.mktemp("stored") / "repairs.db"
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    provider = SimulatedProvider()
    with Session(engine) as db:
        _fill(db, provider, RepairService(catalog(), SandboxLifecycle(provider, create_retries=0, sleep=lambda s: None)))
    engine.dispose()
    return path


@pytest.fixture
def filled(stored, tmp_path):
    """A copy of the stored database, so no test sees another's changes."""
    shutil.copy(stored, tmp_path / "copy.db")
    with Session(create_engine(f"sqlite:///{tmp_path / 'copy.db'}")) as db:
        yield db


def _fill(db, provider, service) -> None:
    plays = {"direct": DIRECT, "recovery": RECOVERY, "plausible": PLAUSIBLE, "outage": DIRECT}
    for name, choices in plays.items():
        request = RolloutRequest(name, "scripted:test")
        for attempt in service.rollout(db, approved().revision_id, ScriptedPolicy(*choices), request):
            provider.create_failures = 1 if name == "outage" else 0
            service.verify(db, attempt.attempt_id)
    outside = repair_service.submit(db, catalog(), external(solution_changes(approved(), "reference"), "outside"))
    service.verify(db, outside)


def _export(db, out, **options):
    return repair_exports.export_dataset(db, catalog(), out, make_gate(out), **{"allow_simulated": True, **options})


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_each_attempt_lands_where_its_report_says(filled, tmp_path):
    manifest = _export(filled, tmp_path / "out")
    assert manifest["attempts"] == {
        "total": 6, "direct": 1, "recovery": 1, "negative": 2, "excluded": 2,
        "excluded_by_reason": {"no_trusted_history": 1, "quarantined": 1},
    }
    assert {r["episode_id"] for r in _lines(tmp_path / "out/sft_pairs.jsonl")} == {"direct-a1"}
    assert [r["attempt_ids"] for r in _lines(tmp_path / "out/recovery_sequences.jsonl")] == [["recovery-a1", "recovery-a2"]]
    assert {r["episode_id"] for r in _lines(tmp_path / "out/failure_dataset.jsonl")} == {"recovery-a1", "plausible-a1"}


def test_existing_consumers_read_the_files(filled, tmp_path):
    _export(filled, tmp_path / "out")
    frame = pd.read_parquet(tmp_path / "out/grpo_rollouts.parquet")
    assert list(frame.columns) == list(RolloutRow.model_fields)
    assert dict(zip(frame.episode_id, frame.passed)) == {"direct-a1": True, "recovery-a1": False, "plausible-a1": False}
    for row in _lines(tmp_path / "out/sft_pairs.jsonl"):
        SftStep.model_validate(row)


def test_two_exports_of_the_same_records_differ_only_in_when_they_were_made(filled, tmp_path):
    first, second = _export(filled, tmp_path / "one"), _export(filled, tmp_path / "two")
    assert {key for key in first if first[key] != second[key]} <= {"created_at"}
    for name in first["files"]:
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


def test_simulated_runs_stay_out_unless_asked_for(filled, tmp_path):
    manifest = _export(filled, tmp_path / "out", allow_simulated=False)
    assert manifest["attempts"]["direct"] == 0
    assert manifest["attempts"]["excluded_by_reason"]["simulated"] == 4
    assert _lines(tmp_path / "out/sft_pairs.jsonl") == []


def test_nothing_private_reaches_the_folder(filled, tmp_path):
    _export(filled, tmp_path / "out")
    content = b"".join(path.read_bytes() for path in (tmp_path / "out").iterdir())
    for private in (PRIVATE_MARKER, "stdout_json", "evidence", "invariants"):
        assert private.encode() not in content


def test_an_unknown_cost_is_not_reported_as_zero(filled, tmp_path):
    use = _export(filled, tmp_path / "out")["use"]
    assert use["cost_usd"] is None and use["cost_per_accepted_usd"] is None
    assert use["records_with_unknown_cost"] == 11
    assert use["duration_s_per_accepted"] > 0


def test_a_row_the_safety_gate_flags_is_kept_out_and_counted(service, db, tmp_path):
    choices = (shell(f"echo {ADULT_MARKER}"), *DIRECT)
    [attempt] = service.rollout(db, approved().revision_id, ScriptedPolicy(*choices), RolloutRequest("bad", "scripted:test"))
    service.verify(db, attempt.attempt_id)
    manifest = _export(db, tmp_path / "out")
    assert manifest["rows"]["grpo_rollouts.parquet"] == 0
    assert manifest["safety"]["rows_quarantined"] > 0
    assert ADULT_MARKER not in (tmp_path / "out/sft_pairs.jsonl").read_text()


def test_an_existing_folder_is_not_overwritten(filled, tmp_path):
    _export(filled, tmp_path / "out")
    with pytest.raises(FileExistsError):
        _export(filled, tmp_path / "out")


def test_a_failed_export_leaves_no_manifest(filled, tmp_path, monkeypatch):
    monkeypatch.setattr(repair_exports, "write_rollouts", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _export(filled, tmp_path / "out")
    assert not (tmp_path / "out/dataset_manifest.json").exists()


def test_an_attempt_without_a_report_is_counted(service, db, tmp_path):
    service.rollout(db, approved().revision_id, ScriptedPolicy(*DIRECT), RolloutRequest("waiting", "scripted:test"))
    assert _export(db, tmp_path / "out")["attempts"]["excluded_by_reason"] == {"not_verified": 1}


def test_the_export_reads_the_stored_verdict(filled, tmp_path, monkeypatch):
    before = _export(filled, tmp_path / "before")
    monkeypatch.setattr("forge.repair.decision.decide", lambda *a, **k: 1 / 0)
    monkeypatch.setattr("forge.repair.checks.evaluate_check", lambda *a, **k: 1 / 0)
    assert _export(filled, tmp_path / "after")["content_digest"] == before["content_digest"]
    assert repair_registry.authoritative_report(filled, "direct-a1").decision == "accepted"
