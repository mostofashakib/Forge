"""Which provider runs a sandbox is an explicit choice. A missing one is never replaced by a weaker one."""
from __future__ import annotations

import pytest

from forge.credentials import CredentialNotConfigured
from forge.sandbox.errors import SandboxUnavailable
from forge.sandbox.selection import SandboxNotConfigured, workspace_provider


@pytest.mark.parametrize("env, message", [({}, "FORGE_REPAIR_SANDBOX"), ({"FORGE_REPAIR_SANDBOX": "local"}, "docker, daytona")])
def test_an_unset_or_unknown_choice_is_refused(monkeypatch, env, message):
    monkeypatch.delenv("FORGE_REPAIR_SANDBOX", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(SandboxNotConfigured, match=message):
        workspace_provider()


def test_daytona_without_its_key_names_the_key_and_does_not_fall_back(monkeypatch):
    pytest.importorskip("daytona")
    monkeypatch.setenv("FORGE_REPAIR_SANDBOX", "daytona")
    monkeypatch.delenv("DAYTONA_API_KEY", raising=False)
    with pytest.raises(CredentialNotConfigured, match="DAYTONA_API_KEY"):
        workspace_provider()


def test_an_unreachable_docker_is_an_infrastructure_failure(monkeypatch):
    monkeypatch.setenv("FORGE_REPAIR_SANDBOX", "docker")
    monkeypatch.setenv("DOCKER_HOST", "unix:///nowhere/docker.sock")
    with pytest.raises(SandboxUnavailable, match="Start it"):
        workspace_provider()
