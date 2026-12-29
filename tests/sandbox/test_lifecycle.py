"""The sandbox lifecycle: one owner for retries, cancellation, cleanup, and refusals."""
from __future__ import annotations

import json
import logging

import pytest
from pydantic import ValidationError

from forge.sandbox.errors import IsolationUnsupported, SandboxCancelled, SandboxUnavailable, TransientSandboxError
from forge.sandbox.lifecycle import SandboxLifecycle
from tests.sandbox.provider_contract import IMAGE, ProviderContract, command, policy
from tests.sandbox.simulated import SimulatedProvider


@pytest.fixture
def provider():
    provider = SimulatedProvider()
    yield provider
    for sandbox_id in list(provider.machines):
        provider.destroy(sandbox_id)


class TestSimulatedProvider(ProviderContract):
    """The contract holds for the stand-in the other tests run on."""

    @pytest.fixture
    def provider(self, provider):
        return provider


def _events(caplog) -> list[dict]:
    return [json.loads(record.message) for record in caplog.records if record.name == "forge.sandbox"]


@pytest.mark.parametrize("image", ["python:3.12-slim", "python", "python@sha256:abc"])
def test_an_image_without_a_full_digest_is_refused(image):
    with pytest.raises(ValidationError):
        policy(image=image)


def test_a_policy_the_provider_cannot_enforce_is_refused_before_anything_runs(provider):
    provider.refusals = ["memory limits need cgroups. Enable them in the Docker daemon."]
    with pytest.raises(IsolationUnsupported, match="Enable them"):
        with SandboxLifecycle(provider).open(policy()):
            pytest.fail("the sandbox opened")
    assert provider.created == []


def test_a_transient_failure_is_retried_a_bounded_number_of_times(provider):
    waits: list[float] = []
    lifecycle = SandboxLifecycle(provider, create_retries=2, sleep=waits.append)
    provider.create_failures = 2
    with lifecycle.open(policy()):
        pass
    assert len(waits) == 2

    provider.create_failures = 3
    with pytest.raises(TransientSandboxError):
        with lifecycle.open(policy()):
            pass


def test_a_permanent_failure_is_not_retried(provider, monkeypatch):
    calls = []
    monkeypatch.setattr(provider, "create", lambda *a: calls.append(1) or (_ for _ in ()).throw(SandboxUnavailable("bad key")))
    with pytest.raises(SandboxUnavailable):
        with SandboxLifecycle(provider, sleep=lambda s: None).open(policy()):
            pass
    assert len(calls) == 1


def test_a_sandbox_running_another_image_is_destroyed_and_refused(provider, monkeypatch):
    create = provider.create
    other = IMAGE.replace("f77a", "0000")
    monkeypatch.setattr(provider, "create", lambda p, labels: create(p, labels).model_copy(update={"image": other}))
    with pytest.raises(IsolationUnsupported, match="image"):
        with SandboxLifecycle(provider).open(policy()):
            pass
    assert provider.machines == {}


def test_cancelling_stops_the_next_command_and_cleans_up(provider):
    cancelled = False
    with pytest.raises(SandboxCancelled):
        with SandboxLifecycle(provider).open(policy(), cancelled=lambda: cancelled) as box:
            box.run(command("true"))
            cancelled = True
            box.run(command("true"))
    assert provider.machines == {}


def test_a_cancelled_operation_never_creates_a_sandbox(provider):
    with pytest.raises(SandboxCancelled):
        with SandboxLifecycle(provider).open(policy(), cancelled=lambda: True):
            pass
    assert provider.created == []


def test_a_dead_sandbox_does_not_answer(provider):
    with SandboxLifecycle(provider).open(policy()) as box:
        assert box.answers()
        provider.dies_after = 0
        assert not box.answers()


def test_a_failed_cleanup_is_reported_and_does_not_hide_the_result(provider, monkeypatch, caplog):
    caplog.set_level(logging.INFO, "forge.sandbox")
    monkeypatch.setattr(provider, "destroy", lambda i: (_ for _ in ()).throw(TransientSandboxError("no answer")))
    with SandboxLifecycle(provider, sleep=lambda s: None).open(policy()) as box:
        result = box.run(command("true"))
    assert result.exit_code == 0
    assert _events(caplog)[-1]["cleanup"] == "failed"


def test_an_expired_sandbox_is_reaped(provider):
    provider.create(policy(), {"forge.lease-expires": "10"})
    assert SandboxLifecycle(provider, clock=lambda: 11.0).reap_expired() == ["sim-1"]
    assert provider.machines == {}


def test_events_carry_the_correlation_ids_and_no_secrets(provider, caplog):
    caplog.set_level(logging.INFO, "forge.sandbox")
    provider.create_failures = 1
    with SandboxLifecycle(provider, sleep=lambda s: None).open(policy(), correlation={"attempt_id": "a-1", "note": "Bearer abc.def"}):
        pass
    events = _events(caplog)
    assert [e["event"] for e in events] == ["sandbox.create_failed", "sandbox.created", "sandbox.destroyed"]
    assert all(e["attempt_id"] == "a-1" for e in events)
    assert "abc.def" not in caplog.text
