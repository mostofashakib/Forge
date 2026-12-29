"""The one lifecycle every workspace sandbox goes through, whatever its provider or role.

Open refuses a policy the provider cannot enforce, retries transient creation
failures a bounded number of times, and always destroys what it created. When
Forge itself dies first, the lease ends the sandbox: providers stop it on
their own, and `reap_expired` removes any that remain.
"""
from __future__ import annotations

import logging
import secrets
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager

from forge.contracts.sandbox import CommandResult, SandboxCommand, SandboxFacts, SandboxPolicy, WorkspaceProvider
from forge.logging_utils import log_event
from forge.sandbox.errors import IsolationUnsupported, SandboxCancelled, SandboxFailure, TransientSandboxError

logger = logging.getLogger("forge.sandbox")

LEASE_LABEL = "forge.lease-expires"
KIND_LABEL = "forge.sandbox"
KIND = "workspace"

_BACKOFF_S = 1.0
_CONTROL_TIMEOUT_S = 10.0
_DESTROY_TRIES = 3


class OpenSandbox:
    """A live sandbox. Every call stops first if the caller has cancelled."""

    def __init__(self, provider: WorkspaceProvider, facts: SandboxFacts, cancelled: Callable[[], bool]) -> None:
        self.facts = facts
        self._provider = provider
        self._cancelled = cancelled

    def write_workspace(self, archive: bytes) -> None:
        self._stop_if_cancelled()
        self._provider.write_workspace(self.facts.sandbox_id, archive)

    def read_workspace(self, max_bytes: int) -> bytes:
        self._stop_if_cancelled()
        return self._provider.read_workspace(self.facts.sandbox_id, max_bytes)

    def write_scratch(self, folder: str, archive: bytes) -> None:
        self._stop_if_cancelled()
        self._provider.write_scratch(self.facts.sandbox_id, folder, archive)

    def run(self, command: SandboxCommand) -> CommandResult:
        self._stop_if_cancelled()
        return self._provider.run(self.facts.sandbox_id, command)

    def answers(self) -> bool:
        """Whether the sandbox still runs a control command correctly.

        This separates "the candidate failed" from "the sandbox failed". The
        value is random, so an old or canned answer does not count.
        """
        value = secrets.token_hex(8)
        try:
            result = self.run(SandboxCommand(argv=("echo", value), timeout_s=_CONTROL_TIMEOUT_S, cwd="/"))
        except SandboxCancelled:
            raise
        except SandboxFailure:
            return False
        return result.exit_code == 0 and result.stdout.strip() == value

    def _stop_if_cancelled(self) -> None:
        if self._cancelled():
            raise SandboxCancelled("cancelled by the caller")


class SandboxLifecycle:
    def __init__(
        self,
        provider: WorkspaceProvider,
        *,
        create_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._provider = provider
        self._create_retries = create_retries
        self._sleep = sleep
        self._clock = clock

    @contextmanager
    def open(
        self,
        policy: SandboxPolicy,
        *,
        correlation: Mapping[str, str] | None = None,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> Iterator[OpenSandbox]:
        """A new sandbox under `policy`, destroyed when the block ends. `correlation` goes on every event."""
        fields = {"provider": self._provider.name, "role": policy.role, **(correlation or {})}
        problems = self._provider.unsupported(policy)
        if problems:
            raise IsolationUnsupported(f"{self._provider.name} cannot enforce this policy: {'; '.join(problems)}")
        started = time.monotonic()
        facts = self._create(policy, fields, cancelled)
        fields["sandbox_id"] = facts.sandbox_id
        log_event(logger, "sandbox.created", duration_s=time.monotonic() - started, image_id=facts.image_id, **fields)
        try:
            if facts.image != policy.image:
                raise IsolationUnsupported(f"asked for image {policy.image} and got {facts.image}")
            yield OpenSandbox(self._provider, facts, cancelled)
        finally:
            cleanup = "done" if self._destroy(facts.sandbox_id) else "failed"
            log_event(logger, "sandbox.destroyed", cleanup=cleanup, duration_s=time.monotonic() - started, **fields)

    def reap_expired(self) -> list[str]:
        """Destroy sandboxes whose lease ended, left by a process that died. Returns the ones destroyed."""
        return [sandbox_id for sandbox_id in self._provider.expired(self._clock()) if self._destroy(sandbox_id)]

    def _create(self, policy: SandboxPolicy, fields: dict, cancelled: Callable[[], bool]) -> SandboxFacts:
        for tries_left in range(self._create_retries, -1, -1):
            if cancelled():
                raise SandboxCancelled("cancelled before the sandbox was created")
            labels = {KIND_LABEL: KIND, "forge.role": policy.role, LEASE_LABEL: str(int(self._clock() + policy.lifetime_s))}
            try:
                return self._provider.create(policy, labels)
            except TransientSandboxError as exc:
                log_event(logger, "sandbox.create_failed", reason=str(exc), tries_left=tries_left, **fields)
                if not tries_left:
                    raise
                self._sleep(_BACKOFF_S * 2 ** (self._create_retries - tries_left))
        raise AssertionError("unreachable: the last try returns or raises")

    def _destroy(self, sandbox_id: str) -> bool:
        """Whether the sandbox is gone. A failure is left to the lease, so it never hides the caller's result."""
        for _ in range(_DESTROY_TRIES):
            try:
                self._provider.destroy(sandbox_id)
                return True
            except SandboxFailure:
                self._sleep(_BACKOFF_S)
        return False
