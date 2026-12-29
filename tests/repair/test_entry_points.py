"""The API, the worker, and the CLI all reach the same use case and give the same decision."""
from __future__ import annotations

import json
import re
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from backend.app.main import app
from backend.app.services import repair_registry
from backend.app.worker import repair_tasks
from forge.cli.main import app as cli
from forge.repair.trees import apply_changes
from tests.backend.safety_helpers import use_safety_env
from tests.repair.support import PRIVATE_MARKER, approved, copy_of_tasks, edit_json, solution_changes, with_extra


@pytest.fixture(autouse=True)
def simulated_deployment(provider, session_factory, monkeypatch):
    monkeypatch.setenv("FORGE_REPAIR_SANDBOX", "docker")
    monkeypatch.setattr("backend.app.services.repair_service.workspace_provider", lambda: provider)


@pytest.fixture
def queued(monkeypatch):
    task = MagicMock()
    monkeypatch.setattr("backend.app.api.repair.verify_repair_attempt_task", task)
    return task.delay


def _body(name="reference", request_id="req-1", changes=None, **extra) -> dict:
    changes = changes or solution_changes(approved(), name)
    return {
        "revision_id": approved().revision_id, "request_id": request_id, "behavior_model": "external:test",
        "changes": changes.model_dump(mode="json")["changes"], **extra,
    }


def _cli(*args):
    result = CliRunner().invoke(cli, ["repair", *args])
    return result


def _workspace(folder, name):
    for path, entry in apply_changes(approved().baseline, solution_changes(approved(), name)).items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(entry.content)
    return folder


@pytest.mark.parametrize("name, decision", [("reference", "accepted"), ("skip_seen_batch", "verified_failure")])
def test_the_cli_and_the_worker_give_the_same_decision(queued, tmp_path, name, decision):
    client = TestClient(app)
    attempt_id = client.post("/api/repair/submissions", json=_body(name)).json()["attempt_id"]
    queued.assert_called_once_with(attempt_id)
    repair_tasks.verify_repair_attempt_task.run(attempt_id)
    from_worker = client.get(f"/api/repair/attempts/{attempt_id}/report").json()

    result = _cli("verify", "--revision", approved().revision_id, "--workspace", str(_workspace(tmp_path / "w", name)),
                  "--request-id", "from-cli")
    from_cli = json.loads(result.stdout)
    assert from_worker["decision"] == from_cli["decision"] == decision
    assert from_worker["checks"] == from_cli["checks"]
    assert result.exit_code == (0 if decision == "accepted" else 1)


@pytest.mark.parametrize("extra", [
    {"passed": True}, {"claimed_success": True}, {"checks": []}, {"image": "evil@sha256:1"}, {"reward": 1.0},
])
def test_a_caller_cannot_send_a_verdict_criteria_or_an_image(queued, extra):
    assert TestClient(app).post("/api/repair/submissions", json=_body(**extra)).status_code == 422
    queued.assert_not_called()


@pytest.mark.parametrize("change", [
    {"path": "src/a.py", "kind": "added", "content_b64": "not base64!"},
    {"path": "src/a.py", "kind": "added"},
    {"path": "src/a.py", "kind": "deleted", "content_b64": "eA=="},
    {"path": "src/a.py", "kind": "renamed", "content_b64": "eA=="},
])
def test_a_malformed_change_is_refused(queued, change):
    body = {**_body(), "changes": [change]}
    assert TestClient(app).post("/api/repair/submissions", json=body).status_code == 422


def test_the_api_names_what_is_wrong(queued, monkeypatch):
    client = TestClient(app)
    assert client.post("/api/repair/submissions", json={**_body(), "revision_id": "nope@000000000000"}).status_code == 404
    assert client.post("/api/repair/submissions", json=_body()).status_code == 202
    assert client.post("/api/repair/submissions", json=_body("skip_seen_batch")).status_code == 409
    assert client.get("/api/repair/attempts/nope/report").status_code == 404
    monkeypatch.delenv("FORGE_REPAIR_SANDBOX")
    refused = client.post("/api/repair/submissions", json=_body(request_id="r2"))
    assert refused.status_code == 503 and "FORGE_REPAIR_SANDBOX" in refused.json()["detail"]


def test_a_submission_the_queue_did_not_take_is_reported_and_retried_safely(queued):
    client = TestClient(app)
    queued.side_effect = ConnectionError("redis is down")
    assert client.post("/api/repair/submissions", json=_body()).status_code == 503
    queued.side_effect = None
    assert client.post("/api/repair/submissions", json=_body()).status_code == 202


def test_a_report_is_pending_until_the_worker_finishes(queued):
    client = TestClient(app)
    attempt_id = client.post("/api/repair/submissions", json=_body()).json()["attempt_id"]
    assert client.get(f"/api/repair/attempts/{attempt_id}/report").json() == {"attempt_id": attempt_id, "decision": None}


def test_public_answers_hold_nothing_private(queued):
    client = TestClient(app)
    attempt_id = client.post("/api/repair/submissions", json=_body("skip_seen_batch")).json()["attempt_id"]
    repair_tasks.verify_repair_attempt_task.run(attempt_id)
    text = client.get("/api/repair/tasks").text + client.get(f"/api/repair/attempts/{attempt_id}/report").text
    assert approved().revision_id in text and '"t2"' in text
    for private in (PRIVATE_MARKER, "evidence_digest", "plan_digest", "sandbox_id", "solutions"):
        assert private not in text


def test_the_worker_retries_an_outage_a_bounded_number_of_times(queued, provider, db, monkeypatch):
    attempt_id = TestClient(app).post("/api/repair/submissions", json=_body()).json()["attempt_id"]
    provider.dies_after = 0
    monkeypatch.setenv("FORGE_RETRY_CAP", "2")
    monkeypatch.setattr(repair_tasks, "RETRY_DELAY_S", 0)
    result = repair_tasks.verify_repair_attempt_task.apply(args=(attempt_id,))
    assert result.result == "quarantined"
    assert [report.try_number for report in repair_registry.reports(db, attempt_id)] == [1, 2, 3]


def test_the_worker_does_not_retry_a_verdict(queued, provider):
    changes = with_extra(solution_changes(approved(), "reference"), "tests/x.py", b"", kind="added")
    attempt_id = TestClient(app).post("/api/repair/submissions", json=_body(changes=changes)).json()["attempt_id"]
    assert repair_tasks.verify_repair_attempt_task.apply(args=(attempt_id,)).result == "rejected"
    assert provider.created == []


def test_a_lost_worker_gets_its_verification_delivered_again():
    task = repair_tasks.verify_repair_attempt_task
    assert task.acks_late and task.reject_on_worker_lost


def test_the_reaper_removes_only_sandboxes_whose_lease_ended(provider):
    policy = approved().sandbox_policy("verifier")
    old = provider.create(policy, {"forge.lease-expires": "1"})
    provider.create(policy, {"forge.lease-expires": "99999999999"})
    assert repair_tasks.reap_repair_sandboxes_task.run() == [old.sandbox_id]


def test_the_reaper_is_quiet_when_no_provider_is_chosen(monkeypatch):
    monkeypatch.delenv("FORGE_REPAIR_SANDBOX")
    assert repair_tasks.reap_repair_sandboxes_task.run() == []


def test_reverify_repeats_the_check_without_an_agent(provider, tmp_path, db):
    _cli("verify", "--revision", approved().revision_id, "--workspace", str(_workspace(tmp_path / "w", "reference")),
         "--request-id", "one")
    provider.create_failures = 0
    [attempt_id] = [judged.attempt.attempt_id for judged in repair_registry.judged(db)]
    result = _cli("reverify", attempt_id)
    assert json.loads(result.stdout)["decision"] == "accepted"
    assert {policy.role for policy in provider.created} == {"verifier"}


def test_the_cli_exports_and_says_where(monkeypatch, tmp_path):
    use_safety_env(monkeypatch)
    _cli("verify", "--revision", approved().revision_id, "--workspace", str(_workspace(tmp_path / "w", "reference")),
         "--request-id", "one")
    result = _cli("export", "--out", str(tmp_path / "data"))
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "data/dataset_manifest.json").read_text())
    assert manifest["attempts"]["excluded_by_reason"] == {"no_trusted_history": 1}


def test_the_cli_explains_a_refusal_in_one_line(monkeypatch, tmp_path):
    monkeypatch.setattr("backend.app.services.repair_service.workspace_provider",
                        __import__("forge.sandbox.selection", fromlist=["x"]).workspace_provider)
    monkeypatch.delenv("FORGE_REPAIR_SANDBOX")
    result = _cli("reverify", "nope")
    assert result.exit_code == 2
    assert "FORGE_REPAIR_SANDBOX" in result.output and not re.search("Traceback", result.output)


def test_an_oversized_submission_is_refused_before_it_is_stored(queued, db):
    huge = with_extra(solution_changes(approved(), "reference"), "src/batchledger/big.py", b"x" * 5_000_000, kind="added")
    assert TestClient(app).post("/api/repair/submissions", json=_body(changes=huge)).status_code == 422
    assert repair_registry.judged(db) == []


def test_a_task_edited_after_approval_is_named_when_tasks_are_listed(tmp_path, monkeypatch):
    root = copy_of_tasks(tmp_path)
    edit_json(root / "batch_replay/task.json", objective="easier")
    monkeypatch.setenv("FORGE_REPAIR_TASKS_DIR", str(root))
    answer = TestClient(app).get("/api/repair/tasks")
    assert answer.status_code == 409 and "Approve it again" in answer.json()["detail"]


def test_a_task_takes_a_limited_number_of_new_submissions_an_hour(queued, monkeypatch):
    monkeypatch.setenv("FORGE_REPAIR_SUBMISSIONS_PER_HOUR", "2")
    client = TestClient(app)
    codes = [client.post("/api/repair/submissions", json=_body(request_id=f"r{n}")).status_code for n in range(3)]
    assert codes == [202, 202, 429]
    assert client.post("/api/repair/submissions", json=_body(request_id="r0")).status_code == 202  # A retry is not new.


def test_a_submission_limit_that_is_not_a_number_is_named(queued, monkeypatch):
    monkeypatch.setenv("FORGE_REPAIR_SUBMISSIONS_PER_HOUR", "lots")
    with pytest.raises(ValueError, match="FORGE_REPAIR_SUBMISSIONS_PER_HOUR"):
        TestClient(app).post("/api/repair/submissions", json=_body())
