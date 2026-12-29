"""The Docker adapter against a real daemon. Opt in with FORGE_TEST_DOCKER=1."""
from __future__ import annotations

import os

import pytest

from forge.sandbox.docker_provider import DockerProvider, policy_gaps
from forge.sandbox.lifecycle import SandboxLifecycle
from tests.sandbox.provider_contract import ProviderContract, command, policy

HOST_CONFIG = {
    "NetworkMode": "none", "ReadonlyRootfs": True, "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges:true"],
    "Memory": 1024 * 1024 * 1024, "MemorySwap": 1024 * 1024 * 1024, "NanoCpus": 1_000_000_000, "PidsLimit": 64,
}


def test_a_container_that_matches_the_policy_has_no_gaps():
    assert policy_gaps(policy(), HOST_CONFIG) == []


@pytest.mark.parametrize("change", [
    {"NetworkMode": "bridge"}, {"ReadonlyRootfs": False}, {"CapDrop": None}, {"SecurityOpt": None},
    {"Memory": 0}, {"MemorySwap": -1}, {"NanoCpus": 0}, {"PidsLimit": None},
])
def test_a_setting_the_daemon_dropped_is_a_gap(change):
    assert len(policy_gaps(policy(), {**HOST_CONFIG, **change})) == 1


def test_a_daemon_without_resource_limits_is_refused():
    class _Client:
        def info(self):
            return {"MemoryLimit": True, "PidsLimit": False, "CpuCfsQuota": True, "OSType": "linux"}

    problems = DockerProvider(_Client()).unsupported(policy())
    assert len(problems) == 1 and "PidsLimit" in problems[0]


@pytest.mark.skipif(os.environ.get("FORGE_TEST_DOCKER") != "1", reason="set FORGE_TEST_DOCKER=1 with Docker running")
class TestLiveDocker(ProviderContract):
    @pytest.fixture
    def provider(self):
        import docker

        return DockerProvider(docker.from_env())

    def test_a_verifier_candidate_cannot_change_the_workspace_or_reach_the_network(self, lifecycle):
        from forge.repair.trees import archive_tree
        from tests.sandbox.provider_contract import TREE

        with lifecycle.open(policy("verifier")) as box:
            box.write_workspace(archive_tree(TREE))
            assert box.run(command("bash", "-c", "echo hacked > src/a.py")).exit_code != 0
            assert box.run(command("bash", "-c", "rm -rf src")).exit_code != 0
            assert box.run(command("bash", "-c", "echo x > /usr/local/bin/python")).exit_code != 0
            probe = "import socket; socket.create_connection(('1.1.1.1', 443), 3)"
            assert box.run(command("python", "-c", probe)).exit_code != 0
            assert box.run(command("id", "-u")).stdout.strip() != "0"

    def test_a_fork_bomb_is_contained(self, lifecycle):
        with lifecycle.open(policy()) as box:
            count = "for i in $(seq 200); do sleep 5 & done; wait"
            box.run(command("bash", "-c", count, timeout_s=2))
            assert box.facts.enforced["pids"] == 64
