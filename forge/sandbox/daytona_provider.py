"""Workspace sandboxes on Daytona, through the SDK's v2 API. Nothing else in Forge imports the SDK.

The adapter asks for the whole policy and then reads back what Daytona
applied. An account that cannot block the network, or an image name that maps
to another build, is refused with the reason.
"""
from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from daytona import Daytona, DaytonaConfig
from daytona.v2 import errors
from daytona.v2.types import Resources

from forge.contracts.sandbox import SCRATCH, WORKSPACE, CommandResult, SandboxCommand, SandboxFacts, SandboxPolicy
from forge.credentials import DAYTONA_API_KEY, require_credential
from forge.logging_utils import redact_sensitive_text
from forge.sandbox.errors import (
    IsolationUnsupported,
    SandboxFailure,
    SandboxUnavailable,
    TransientSandboxError,
    WorkspaceUnreadable,
)
from forge.sandbox.lifecycle import KIND, KIND_LABEL, LEASE_LABEL

_RUN_USER = "nobody"
_TRANSFER_TIMEOUT_S = 60.0
_GRACE_S = 15.0
_POLICY_READS = 5
_TRANSIENT = (
    errors.ServiceUnavailableError, errors.RateLimitError, errors.RequestTimeoutError,
    errors.ConnectionError, errors.InternalServerError, errors.ClientTimeoutError,
)
# A shell limit the command inherits and, being unprivileged, cannot raise.
_LIMITED = ("bash", "-c", 'ulimit -u "$1" && shift && exec "$@"', "forge-limits")
_UNPACK = 'mkdir -p "$1" && find "$1" -mindepth 1 -delete && tar -xpf "$0" -C "$1" --no-same-owner; code=$?; rm -f "$0"; exit $code'


def daytona_provider_from_env() -> "DaytonaProvider":
    """A provider using DAYTONA_API_KEY. The key stays in this process and is never sent to a sandbox."""
    return DaytonaProvider(Daytona(DaytonaConfig(api_key=require_credential(DAYTONA_API_KEY))).v2)


@contextmanager
def _sdk_errors(action: str) -> Iterator[None]:
    try:
        yield
    except errors.DaytonaError as exc:
        kind = TransientSandboxError if isinstance(exc, _TRANSIENT) else SandboxUnavailable
        raise kind(f"Daytona could not {action}: {type(exc).__name__}: {redact_sensitive_text(exc)}") from exc


class DaytonaProvider:
    name = "daytona"

    def __init__(self, client, *, sleep: Callable[[float], None] = time.sleep) -> None:
        self._client = client
        self._sleep = sleep
        self._open: dict[str, tuple[Any, SandboxPolicy]] = {}

    def unsupported(self, policy: SandboxPolicy) -> list[str]:
        # What an account can enforce is only known once a sandbox exists, so `create` checks it.
        return []

    def create(self, policy: SandboxPolicy, labels: dict[str, str]) -> SandboxFacts:
        image = self._registered_image(policy.image)
        with _sdk_errors("create a sandbox"):
            sandbox = self._client.create(
                image.id, labels=labels, env={"TZ": "UTC", "HOME": SCRATCH, **policy.env}, persistent=False,
                resources=Resources(
                    cpu=policy.cpus, cpu_max=policy.cpus, memory_mib=policy.memory_mb, memory_max_mib=policy.memory_mb,
                    disk_mib=policy.disk_mb, disk_max_mib=policy.disk_mb,
                ),
                lifecycle_policy={"timeout_seconds": policy.lifetime_s, "on_timeout": "delete"},
                network_policy={"block_all": True},
            )
        self._open[sandbox.id] = (sandbox, policy)
        try:
            return self._establish(sandbox, policy, image)
        except SandboxFailure:
            self.destroy(sandbox.id)
            raise

    def _registered_image(self, ref: str):
        """The Daytona image imported from `ref`. Its recorded source must be that exact reference, digest included."""
        with _sdk_errors(f"import {ref}"):
            image = self._client.images.pull(ref, name=f"forge-{ref.rsplit(':', 1)[1][:32]}")
        source = image.source
        if image.status != "ready" or source is None or source.type != "registry" or source.ref != ref:
            raise IsolationUnsupported(
                f"Daytona image {image.name} was not built from the registry reference {ref}. "
                "Delete that image in Daytona and try again"
            )
        return image

    def _establish(self, sandbox, policy: SandboxPolicy, image) -> SandboxFacts:
        self._require_closed_network(sandbox)
        self._as_root(sandbox, f'mkdir -p "$0" "$1" && chown {_RUN_USER} "$1"', WORKSPACE, SCRATCH)
        with _sdk_errors("describe the sandbox"):
            sandbox.refresh_data()
        if sandbox.image is None or sandbox.image.id != image.id:
            raise IsolationUnsupported(f"the sandbox does not run image {image.id}")
        return SandboxFacts(
            provider=self.name, sandbox_id=sandbox.id, image=policy.image, image_id=image.id, simulated=False,
            enforced={
                "network_block_all": True, "cpus": sandbox.cpu_max, "memory_mb": sandbox.memory_max_mib,
                "disk_mb": sandbox.disk_max_mib, "pids": f"{policy.pids} per user, by ulimit",
                "command_user": _RUN_USER, "workspace_writable": policy.workspace_writable,
            },
        )

    def _require_closed_network(self, sandbox) -> None:
        for _ in range(_POLICY_READS):
            with _sdk_errors("read the network policy"):
                applied = sandbox.get_network_policy().applied
            if applied is not None:
                break
            self._sleep(1.0)
        if applied is None or not applied.block_all or applied.allow_cidrs or applied.allow_domains:
            raise IsolationUnsupported(
                "Daytona did not apply a closed network to the sandbox. "
                "Check that the organization's tier allows sandbox network policies"
            )

    def write_workspace(self, sandbox_id: str, archive: bytes) -> None:
        self._unpack(sandbox_id, WORKSPACE, archive, give_away=self._open[sandbox_id][1].workspace_writable)

    def write_scratch(self, sandbox_id: str, folder: str, archive: bytes) -> None:
        self._unpack(sandbox_id, f"{SCRATCH}/{folder}", archive, give_away=True)

    def _unpack(self, sandbox_id: str, target: str, archive: bytes, *, give_away: bool) -> None:
        sandbox, _ = self._open[sandbox_id]
        upload = f"/tmp/forge-{secrets.token_hex(8)}.tar"
        with _sdk_errors("upload files"):
            sandbox.fs.write_bytes(upload, archive)
        self._as_root(sandbox, _UNPACK, upload, target)
        if give_away:
            self._as_root(sandbox, f'chown -R {_RUN_USER} "$0"', target)

    def read_workspace(self, sandbox_id: str, max_bytes: int) -> bytes:
        sandbox, _ = self._open[sandbox_id]
        packed = f"/tmp/forge-{secrets.token_hex(8)}.tar"
        try:
            self._as_root(sandbox, 'tar -cf "$0" -C "$1" .', packed, WORKSPACE)
            with _sdk_errors("download files"):
                return sandbox.fs.read_bytes(packed, max_response_bytes=max_bytes)
        except SandboxUnavailable as exc:
            raise WorkspaceUnreadable(exc.detail) from exc

    def _as_root(self, sandbox, script: str, *arguments: str) -> None:
        with _sdk_errors("prepare files"):
            done = sandbox.process.run(
                argv=["sh", "-c", script, *arguments], cwd="/", user="root",
                execution_timeout=_TRANSFER_TIMEOUT_S, timeout=_TRANSFER_TIMEOUT_S + _GRACE_S,
            )
        if done.exit_code != 0:
            raise SandboxUnavailable(f"a file step in the sandbox failed: {done.stderr[:300]}")

    def run(self, sandbox_id: str, command: SandboxCommand) -> CommandResult:
        sandbox, policy = self._open[sandbox_id]
        with _sdk_errors("run a command"):
            done = sandbox.process.run(
                argv=[*_LIMITED, str(policy.pids), *command.argv], cwd=command.cwd, user=_RUN_USER,
                execution_timeout=command.timeout_s, timeout=command.timeout_s + _GRACE_S,
            )
        if done.reason == "timed_out":
            return CommandResult("timed_out", None, "", "")
        if done.reason not in ("exited", "signaled"):
            raise TransientSandboxError(f"Daytona lost the command: {done.reason}")
        if max(len(done.stdout.encode()), len(done.stderr.encode())) > policy.output_bytes:
            return CommandResult("output_limit", None, "", "")
        # A signal leaves no exit code. -1 matches no expected code, so the command counts as failed.
        return CommandResult("exited", -1 if done.exit_code is None else done.exit_code, done.stdout, done.stderr)

    def destroy(self, sandbox_id: str) -> None:
        with _sdk_errors("delete the sandbox"):
            try:
                self._client.delete(sandbox_id)
            except errors.NotFoundError:
                pass
        self._open.pop(sandbox_id, None)

    def expired(self, now: float) -> list[str]:
        found: list[str] = []
        cursor = None
        while True:
            with _sdk_errors("list sandboxes"):
                page = self._client.search(labels={KIND_LABEL: KIND}, cursor=cursor)
            found += [s.id for s in page.items if float((s.labels or {}).get(LEASE_LABEL, "inf")) < now]
            cursor = page.next_cursor
            if cursor is None:
                return found
