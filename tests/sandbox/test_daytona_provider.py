"""The Daytona adapter against a stand-in client. The live test at the bottom runs only when asked for."""
from __future__ import annotations

import os

import pytest
from daytona.v2 import errors

from forge.sandbox.daytona_provider import DaytonaProvider, daytona_provider_from_env
from forge.sandbox.errors import IsolationUnsupported, SandboxUnavailable, TransientSandboxError
from forge.sandbox.lifecycle import SandboxLifecycle
from tests.sandbox.fake_daytona import FakeDaytonaClient
from tests.sandbox.provider_contract import IMAGE, ProviderContract, policy


@pytest.fixture
def client():
    return FakeDaytonaClient()


class TestAgainstAStandInClient(ProviderContract):
    @pytest.fixture
    def provider(self, client):
        return DaytonaProvider(client, sleep=lambda s: None)


def _open(client):
    return SandboxLifecycle(DaytonaProvider(client, sleep=lambda s: None), create_retries=0).open(policy())


def test_the_whole_policy_is_requested(client):
    with _open(client) as box:
        assert box.facts.simulated is False
        assert box.facts.enforced["network_block_all"] is True
    call = client.create_calls[0]
    assert call["network_policy"] == {"block_all": True}
    assert call["lifecycle_policy"] == {"timeout_seconds": 120, "on_timeout": "delete"}
    assert (call["resources"].cpu_max, call["resources"].memory_max_mib, call["resources"].disk_max_mib) == (1.0, 1024, 3072)
    assert call["persistent"] is False


def test_a_network_policy_that_was_not_applied_is_refused_and_the_sandbox_deleted(client):
    client.applies_network_policy = False
    with pytest.raises(IsolationUnsupported, match="network"):
        with _open(client):
            pass
    assert client.sandboxes == {}


def test_an_image_name_that_maps_to_another_build_is_refused(client):
    client.images.source_ref = "python:3.12-slim"
    with pytest.raises(IsolationUnsupported, match="registry reference"):
        with _open(client):
            pass
    assert client.create_calls == []


@pytest.mark.parametrize("error, expected", [
    (errors.ServiceUnavailableError("busy", status_code=503), TransientSandboxError),
    (errors.RateLimitError("slow down", status_code=429), TransientSandboxError),
    (errors.AuthenticationError("bad key", status_code=401), SandboxUnavailable),
    (errors.BadRequestError("disk too small", status_code=400), SandboxUnavailable),
])
def test_sdk_errors_become_sandbox_errors(client, error, expected):
    client.create_error = error
    with pytest.raises(expected) as raised:
        with _open(client):
            pass
    assert type(raised.value) is expected


def test_a_missing_key_is_named(monkeypatch):
    monkeypatch.setenv("DAYTONA_API_KEY", "mock_key")
    with pytest.raises(RuntimeError, match="DAYTONA_API_KEY"):
        daytona_provider_from_env()


@pytest.mark.skipif(os.environ.get("FORGE_TEST_DAYTONA") != "1", reason="set FORGE_TEST_DAYTONA=1 and DAYTONA_API_KEY")
class TestLiveDaytona(ProviderContract):
    """Creates real, billed sandboxes in the account the key belongs to."""

    @pytest.fixture
    def provider(self):
        return daytona_provider_from_env()

    def test_the_network_is_closed(self, lifecycle):
        from tests.sandbox.provider_contract import command

        with lifecycle.open(policy()) as box:
            assert box.facts.image == IMAGE
            probe = "import socket; socket.create_connection(('1.1.1.1', 443), 3)"
            assert box.run(command("python", "-c", probe)).exit_code != 0
