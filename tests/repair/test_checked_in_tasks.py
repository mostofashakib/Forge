"""Every task in examples/repair_tasks: usable as checked in, and made from the upstream commit it names."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from forge.repair.trees import apply_changes, read_directory
from tests.repair.support import FIXTURE, TASKS, catalog, solution_changes, submission, verifier

NAMES = sorted(path.parent.name for path in TASKS.glob("*/task.json"))
FROM_UPSTREAM = [name for name in NAMES if name != FIXTURE.name]


@pytest.fixture(scope="module")
def tasks():
    return {task.spec.name: task for task in map(catalog().resolve, catalog().approved())}


def test_every_task_folder_has_an_approval_that_matches_its_files(tasks):
    assert sorted(tasks) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_every_approval_came_from_a_real_sandbox(tasks, name):
    facts = tasks[name].approval.sandbox
    assert (facts.simulated, facts.enforced["network"]) == (False, "none")


def test_no_repository_or_family_is_in_both_splits(tasks):
    for field in (lambda task: task.spec.source.repository, lambda task: task.spec.family):
        sides = [{field(task) for task in tasks.values() if task.plan.split == split} for split in ("train", "eval")]
        assert all(sides) and not sides[0] & sides[1]


@pytest.mark.parametrize("name", FROM_UPSTREAM)
def test_a_wrong_fix_passes_the_public_test_and_the_verifier_still_fails_it(tasks, provider, tmp_path, name):
    """Each task holds a trap: the public test alone does not tell right from wrong."""
    task = tasks[name]
    wrong = [solution for solution, outcome in task.plan.solutions.items() if outcome == "fail"]
    trap = next(solution for solution in wrong if _passes_public_test(task, solution, tmp_path / solution))
    decisions = {
        solution: verifier(provider).verify(task, submission(solution_changes(task, solution))).report.decision
        for solution in (trap, "reference")
    }
    assert decisions == {trap: "verified_failure", "reference": "accepted"}


@pytest.mark.skipif(os.environ.get("FORGE_TEST_NETWORK") != "1", reason="set FORGE_TEST_NETWORK=1 to fetch upstream")
@pytest.mark.parametrize("name", FROM_UPSTREAM)
def test_the_source_files_are_the_ones_upstream_published(tasks, tmp_path, name):
    source = tasks[name].spec.source
    git = ["git", "-C", str(tmp_path)]
    for command in (["init", "-q"], ["fetch", "-q", "--depth=1", source.repository, source.commit], ["checkout", "-q", "FETCH_HEAD"]):
        subprocess.run([*git, *command], check=True, capture_output=True)
    ours = {path: entry.content for path, entry in read_directory(TASKS / name / "source").items() if path != source.lock_file}
    assert ours == {path: (tmp_path / path).read_bytes() for path in ours}


def _passes_public_test(task, solution: str, folder: Path) -> bool:
    for path, entry in apply_changes(task.baseline, solution_changes(task, solution)).items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(entry.content)
    env = {**os.environ, "PYTHONPATH": task.plan.env["PYTHONPATH"].replace("/workspace", str(folder))}
    command = [sys.executable, *task.spec.feedback_command[1:]]
    return subprocess.run(command, cwd=folder, capture_output=True, env=env).returncode == 0
