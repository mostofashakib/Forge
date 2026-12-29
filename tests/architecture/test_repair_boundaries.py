"""Who may know what in the repair path. A maintainer who crosses a boundary finds out here."""
from __future__ import annotations

import subprocess
import sys

import pytest

from tests.architecture.test_separation_of_concerns import ROOT, assert_no_imports, imports_of

PRODUCTION = sorted(
    str(path.relative_to(ROOT)) for package in ("forge", "backend") for path in (ROOT / package).rglob("*.py")
)
SANDBOX = [path for path in PRODUCTION if path.startswith("forge/sandbox/")]
RULES = [f"forge/repair/{name}.py" for name in ("trees", "intake", "checks", "decision", "tasks", "dataset")]


def test_a_sandbox_adapter_knows_nothing_about_tasks_rewards_or_exports():
    assert_no_imports(
        SANDBOX, ("forge.repair", "forge.contracts.repair", "forge.reward", "forge.runtime.verif", "backend", "forge.taskfactory"),
        "a sandbox provider must not judge work",
    )


def test_each_provider_sdk_stays_in_its_adapter():
    users = [path for path in PRODUCTION if any(name.split(".")[0] == "daytona" for name in imports_of(path))]
    assert users == ["forge/sandbox/daytona_provider.py"]


def test_the_rules_need_no_provider_network_database_or_model():
    assert_no_imports(RULES, ("forge.sandbox", "backend", "docker", "daytona", "sqlalchemy", "requests", "httpx",
                              "forge.runtime.agents", "forge.taskfactory"), "rules must run on fixture evidence alone")
    loaded = subprocess.run(
        [sys.executable, "-c", "import sys, forge.repair.dataset, forge.repair.tasks, forge.repair.decision; "
         "print([m for m in ('docker', 'daytona', 'sqlalchemy', 'celery') if m in sys.modules])"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert loaded.stdout.strip() == "[]"


def test_the_agent_station_cannot_judge():
    assert_no_imports(
        ["forge/repair/rollout.py"], ("forge.repair.verifier", "forge.repair.checks", "forge.repair.decision", "backend"),
        "the station that runs the agent must not reach a verdict",
    )
    assert "VerificationReport" not in (ROOT / "forge/repair/rollout.py").read_text()


@pytest.mark.parametrize("module", ["forge/repair/dataset.py", "backend/app/services/repair_exports.py"])
def test_exports_cannot_recompute_correctness(module):
    source = (ROOT / module).read_text()
    for owner in ("decide(", "evaluate_check", "reward_for", "VerifierComposer", "RepairVerifier"):
        assert owner not in source


def test_only_the_verifier_writes_reports():
    writers = [path for path in PRODUCTION if "VerificationReport(" in (ROOT / path).read_text()
               and path != "forge/contracts/repair.py"]
    assert writers == ["forge/repair/verifier.py"]


def test_every_entry_point_uses_the_one_service():
    for path in ("backend/app/api/repair.py", "backend/app/worker/repair_tasks.py", "forge/cli/repair.py"):
        assert "backend.app.services.repair_service" in imports_of(path), path
        assert_no_imports([path], ("forge.repair.verifier", "forge.repair.decision", "forge.repair.checks"),
                          "an entry point must not verify on its own")


def test_the_repair_agent_and_verifier_never_import_candidate_code():
    for path in ("forge/repair/verifier.py", "forge/repair/checks.py", "forge/repair/rollout.py"):
        source = (ROOT / path).read_text()
        assert not {"importlib", "runpy", "subprocess"} & imports_of(path)
        assert "exec(" not in source and "eval(" not in source
