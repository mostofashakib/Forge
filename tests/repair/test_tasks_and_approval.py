"""Tasks: a fixed baseline, an approval that covers every file, and a public view that leaks none of the plan."""
from __future__ import annotations

import json
import subprocess

import pytest

from forge.contracts.sandbox import SandboxPolicy
from forge.repair.approval import NotQualified, approve, qualify
from forge.repair.tasks import ApprovalMismatch, TaskCatalog, UnknownRevision, public_task
from forge.repair.trees import read_directory, tree_digest
from tests.repair.support import FIXTURE, PRIVATE_MARKER, PROCESSOR, approved, catalog, copy_of_tasks, edit_json, verifier


def test_the_source_commit_is_the_commit_of_the_checked_in_files():
    printed = subprocess.run([FIXTURE.parent / "fixture_commit.sh", FIXTURE / "source"], capture_output=True, text=True, check=True)
    assert printed.stdout.strip() == approved().spec.source.commit


def test_setup_replays_to_the_same_faulty_state():
    first, second = approved(), approved()
    assert first.baseline_digest == second.baseline_digest == tree_digest(first.baseline)
    assert first.baseline_digest != first.pristine_digest
    pristine = read_directory(FIXTURE / "source")
    assert {path for path in pristine if pristine[path] != first.baseline[path]} == {PROCESSOR}


def test_an_unknown_or_unapproved_revision_does_not_resolve(tmp_path):
    with pytest.raises(UnknownRevision):
        catalog().resolve("batch_replay@000000000000")
    with pytest.raises(UnknownRevision):
        catalog().resolve("../../etc@000000000000")
    root = copy_of_tasks(tmp_path)
    (root / "batch_replay" / "approval.json").unlink()
    assert TaskCatalog(root).approved() == []


@pytest.mark.parametrize("edited", ["private/plan.json", "task.json"])
def test_a_plan_or_task_edited_after_approval_does_not_resolve(tmp_path, edited):
    root = copy_of_tasks(tmp_path)
    edit_json(root / "batch_replay" / edited, **{"step_timeout_s": 9} if "plan" in edited else {"objective": "easier"})
    with pytest.raises(ApprovalMismatch):
        TaskCatalog(root).resolve(approved().revision_id)


def test_a_reference_edited_after_approval_does_not_resolve(tmp_path):
    root = copy_of_tasks(tmp_path)
    (root / "batch_replay" / "private/solutions/reference" / PROCESSOR).write_text("pass\n")
    with pytest.raises(ApprovalMismatch):
        TaskCatalog(root).resolve(approved().revision_id)


def test_the_public_view_holds_nothing_from_the_plan():
    task = approved()
    text = public_task(task).model_dump_json() + json.dumps(sorted(task.baseline))
    assert "src/batchledger" in text
    assert PRIVATE_MARKER not in text and "solutions" not in text and "checks" not in text
    assert all(PRIVATE_MARKER.encode() not in entry.content for entry in task.baseline.values())


def test_the_checked_in_approval_was_made_with_real_isolation():
    approval = json.loads((FIXTURE / "approval.json").read_text())
    assert approval["sandbox"]["simulated"] is False
    assert {run["solution"]: run["decision"] for run in approval["qualification"]} == {
        "(unchanged)": "verified_failure", "reference": "accepted", "alternative": "accepted",
        "skip_seen_batch": "verified_failure", "dedupe_by_record_id": "verified_failure",
        "last_write_wins": "verified_failure", "dedupe_within_batch": "verified_failure",
    }


def test_the_fixture_qualifies_twice_with_the_same_outcome(provider):
    runs = qualify(catalog().draft("batch_replay"), verifier(provider))
    assert all(run.stable for run in runs)
    unchanged = next(run for run in runs if run.solution == "(unchanged)")
    assert set(unchanged.failed_checks) == {"t1", "t2", "t3", "t4"}


@pytest.mark.parametrize("change, reason", [
    ({"solutions": {"reference": "pass", "alternative": "fail"}}, "alternative"),
    ({"solutions": {"reference": "pass", "skip_seen_batch": "pass", "last_write_wins": "fail"}}, "skip_seen_batch"),
    ({"solutions": {"reference": "pass"}}, "at least one wrong solution"),
    ({"solutions": {"skip_seen_batch": "fail"}}, "at least one right solution"),
])
def test_a_task_whose_checks_do_not_separate_its_solutions_is_not_approved(tmp_path, provider, change, reason):
    root = copy_of_tasks(tmp_path)
    folder = root / "batch_replay"
    edit_json(folder / "private/plan.json", **change)
    (folder / "approval.json").unlink()
    with pytest.raises(NotQualified, match=reason):
        approve(TaskCatalog(root), "batch_replay", verifier(provider))
    assert not (folder / "approval.json").exists()


def test_a_task_with_no_fault_to_fix_is_not_approved(tmp_path, provider):
    root = copy_of_tasks(tmp_path)
    folder = root / "batch_replay"
    (folder / "setup" / PROCESSOR).write_text((folder / "source" / PROCESSOR).read_text())
    with pytest.raises(NotQualified, match="unchanged"):
        approve(TaskCatalog(root), "batch_replay", verifier(provider))


def test_an_approval_made_here_resolves_and_keeps_the_revision_id(tmp_path, provider):
    root = copy_of_tasks(tmp_path)
    (root / "batch_replay" / "approval.json").unlink()
    revision_id = approve(TaskCatalog(root), "batch_replay", verifier(provider))
    assert revision_id == approved().revision_id
    assert TaskCatalog(root).resolve(revision_id).baseline_digest == approved().baseline_digest


def test_both_roles_start_from_the_same_image_under_separate_policies():
    task = approved()
    agent, checker = task.sandbox_policy("agent"), task.sandbox_policy("verifier")
    assert isinstance(agent, SandboxPolicy) and agent.image == checker.image
    assert agent.workspace_writable and not checker.workspace_writable
