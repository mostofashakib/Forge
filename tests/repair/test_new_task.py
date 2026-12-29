"""A second task with the same protocol is only files. No code changes for it."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from forge.repair.approval import approve
from forge.repair.tasks import TaskCatalog
from forge.repair.trees import change_set
from tests.repair.support import FIXTURE, submission, verifier

RIGHT = "import sys\nprint(sum(int(word) for word in sys.argv[1:]))\n"
FAULTY = "import sys\nprint(sum(int(word) for word in sys.argv[2:]))\n"
WRONG = "import sys\nprint(int(sys.argv[1]) + int(sys.argv[2]))\n"


def _write(folder, files: dict) -> None:
    for path, content in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(content if isinstance(content, str) else json.dumps(content))


def _add_task(root, **plan_changes) -> TaskCatalog:
    spec, plan = (json.loads((FIXTURE / name).read_text()) for name in ("task.json", "private/plan.json"))

    def adds(check_id, kind, args, total):
        step = {"argv": ["python", "/workspace/add.py", *args], "stdout_json": total}
        return {"id": check_id, "kind": kind, "description": "adds", "steps": [step]}

    _write(root / "adder", {
        "task.json": {**spec, "name": "adder", "family": "argument-parsing", "objective": "Fix add.py.",
                      "editable": {"paths": ["add.py"], "suffixes": [".py"]}},
        "source/add.py": RIGHT, "source/requirements.lock": "", "setup/add.py": FAULTY,
        "private/plan.json": {**plan, "solutions": {"reference": "pass", "two_only": "fail"}, "checks": [
            adds("t1", "target", ["1", "2"], 3), adds("t2", "target", ["1", "2", "3"], 6), adds("r1", "regression", ["0"], 0),
        ], **plan_changes},
        "private/solutions/reference/add.py": RIGHT, "private/solutions/two_only/add.py": WRONG,
    })
    return TaskCatalog(root)


@pytest.mark.parametrize("solution, decision", [("reference", "accepted"), ("two_only", "verified_failure")])
def test_a_new_task_is_approved_and_verified_from_its_files_alone(tmp_path, provider, solution, decision):
    catalog = _add_task(tmp_path)
    task = catalog.resolve(approve(catalog, "adder", verifier(provider)))
    changes = change_set(task.baseline, {**task.baseline, **task.solutions[solution]})
    assert verifier(provider).verify(task, submission(changes)).report.decision == decision


@pytest.mark.parametrize("changes, message", [
    ({"checks": []}, "checks"),
    ({"image": "python:3.12-slim"}, "sha256"),
    ({"reward": 1.0}, "reward"),
])
def test_an_unusable_plan_is_refused(tmp_path, provider, changes, message):
    catalog = _add_task(tmp_path, **changes)
    with pytest.raises(ValidationError, match=message):
        approve(catalog, "adder", verifier(provider))
