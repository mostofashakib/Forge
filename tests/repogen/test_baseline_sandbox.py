"""The container a repo's baseline tests run in: isolated like an episode, bounded, and never left behind."""
from __future__ import annotations

import os
import time

import docker
import pytest

from forge.envgen.container_specs import cli_container
from forge.repogen.build import DockerTestSandbox, baseline_container

IMAGE = "python:3.12-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f"


def test_a_baseline_runs_like_an_episode_and_ends_by_itself():
    ours = baseline_container("env", image="i", name="n", lifetime_s=60)
    episode = cli_container("env", image="i", name="n", labels={"forge.role": "baseline"})
    assert ours["command"] == ["sleep", "60"] and ours["auto_remove"]
    assert "restart_policy" not in ours
    same = episode.keys() - {"command", "restart_policy"}
    assert {key: ours[key] for key in same} == {key: episode[key] for key in same}


@pytest.mark.skipif(os.environ.get("FORGE_TEST_DOCKER") != "1", reason="set FORGE_TEST_DOCKER=1 with Docker running")
class TestLive:
    @pytest.fixture
    def client(self):
        return docker.from_env()

    @pytest.fixture
    def sandbox(self, client):
        yield DockerTestSandbox("live_baseline", client)
        assert client.containers.list(all=True, filters={"label": "forge.env=live_baseline"}) == []

    def test_output_comes_back(self, sandbox):
        assert sandbox.run(IMAGE, "mkdir /repo && echo report > /repo/r && cat /repo/r", 30) == "report\n"

    @pytest.mark.parametrize("command, timeout_s, message", [
        ("sleep 60", 1, "timed out"),
        ("true", 30, "wrote no report"),
        ("yes", 30, "more than"),
    ])
    def test_a_run_that_breaks_a_bound_is_an_error(self, sandbox, command, timeout_s, message):
        with pytest.raises(RuntimeError, match=message):
            sandbox.run(IMAGE, command, timeout_s)

    def test_a_container_whose_worker_died_removes_itself(self, client):
        container = client.containers.run(**baseline_container("live_orphan", image=IMAGE, name="forge-live-orphan", lifetime_s=1))
        for _ in range(50):
            if not client.containers.list(all=True, filters={"id": container.id}):
                return
            time.sleep(0.2)
        container.remove(force=True)
        pytest.fail("the container outlived its lease")
