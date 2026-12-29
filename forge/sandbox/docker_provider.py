"""Workspace sandboxes as local Docker containers.

The container has no network, no capabilities, a read-only root, and tmpfs
folders for the workspace and scratch space, so its disk use counts against
its memory limit. Commands run as an unprivileged user. In a verifier sandbox
root owns the workspace, so the candidate cannot change what is being checked.
"""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

import docker
from docker.errors import APIError, DockerException, NotFound

from forge.contracts.sandbox import SCRATCH, WORKSPACE, CommandResult, SandboxCommand, SandboxFacts, SandboxPolicy
from forge.envgen.container_specs import HARDENED
from forge.envgen.docker_images import pull_image
from forge.sandbox.errors import (
    IsolationUnsupported,
    SandboxUnavailable,
    TransientSandboxError,
    WorkspaceUnreadable,
)
from forge.sandbox.lifecycle import KIND, KIND_LABEL, LEASE_LABEL

_RUN_USER = "1000"
_ROOT = "0"
_MB = 1024 * 1024
_TMP_MB = 16
_TRANSFER_TIMEOUT_S = 60.0
# How long Docker may take past the command's own deadline before it counts as not answering.
_GRACE_S = 15.0
_KILLED = {124, 137}
_DAEMON_LIMITS = ("MemoryLimit", "PidsLimit", "CpuCfsQuota")
_UNPACK = 'find "$0" -mindepth 1 -delete && tar -xf - -C "$0" --no-same-owner -p'


def policy_gaps(policy: SandboxPolicy, host_config: dict) -> list[str]:
    """Every setting of a created container that is weaker than the policy asks."""
    memory = policy.memory_mb * _MB
    wanted = {
        "NetworkMode": policy.network, "ReadonlyRootfs": True, "CapDrop": HARDENED["cap_drop"],
        "SecurityOpt": HARDENED["security_opt"], "Memory": memory, "MemorySwap": memory,
        "NanoCpus": int(policy.cpus * 1e9), "PidsLimit": policy.pids,
    }
    return [f"{key} is {host_config.get(key)!r}, not {value!r}" for key, value in wanted.items() if host_config.get(key) != value]


def docker_provider_from_env() -> "DockerProvider":
    try:
        return DockerProvider(docker.from_env())
    except DockerException as exc:
        raise SandboxUnavailable(f"Docker is not reachable. Start it and try again: {exc}") from exc


class DockerProvider:
    name = "docker"

    def __init__(self, client: docker.DockerClient) -> None:
        self._client = client
        self._policies: dict[str, SandboxPolicy] = {}

    def unsupported(self, policy: SandboxPolicy) -> list[str]:
        try:
            info = self._client.info()
        except DockerException as exc:
            raise SandboxUnavailable(f"Docker is not reachable. Start it and try again: {exc}") from exc
        return [
            f"the Docker daemon reports no {limit}. Use a daemon with cgroup limits enabled"
            for limit in _DAEMON_LIMITS if not info.get(limit)
        ]

    def create(self, policy: SandboxPolicy, labels: dict[str, str]) -> SandboxFacts:
        owner = _RUN_USER if policy.workspace_writable else _ROOT
        memory = f"{policy.memory_mb}m"
        try:
            pull_image(policy.image)
            container = self._client.containers.run(
                policy.image, ["sleep", str(policy.lifetime_s)], detach=True, auto_remove=True, init=True,
                user=_RUN_USER, network_mode=policy.network, read_only=True, labels=labels,
                mem_limit=memory, memswap_limit=memory, nano_cpus=int(policy.cpus * 1e9), pids_limit=policy.pids,
                environment={"TZ": "UTC", "HOME": SCRATCH, **policy.env}, working_dir=WORKSPACE,
                tmpfs={
                    WORKSPACE: f"size={policy.disk_mb}m,mode=0755,uid={owner},gid={owner}",
                    SCRATCH: f"size={policy.disk_mb}m,mode=0755,uid={_RUN_USER},gid={_RUN_USER}",
                    "/tmp": f"size={_TMP_MB}m,mode=1777",
                },
                **HARDENED,
            )
        except (RuntimeError, DockerException) as exc:
            raise TransientSandboxError(f"could not start a container from {policy.image}: {exc}") from exc
        self._policies[container.id] = policy
        return self._facts(container, policy)

    def _facts(self, container, policy: SandboxPolicy) -> SandboxFacts:
        """Read back what Docker set. A container weaker than its policy is removed."""
        container.reload()
        gaps = policy_gaps(policy, container.attrs["HostConfig"])
        digest = policy.image.split("@")[1]
        image = container.image
        if image.id != digest and not any(known.endswith(digest) for known in image.attrs.get("RepoDigests", [])):
            gaps.append(f"the running image {image.id} is not {digest}")
        if gaps:
            self.destroy(container.id)
            raise IsolationUnsupported("Docker did not apply the policy: " + "; ".join(gaps))
        return SandboxFacts(
            provider=self.name, sandbox_id=container.id, image=policy.image, image_id=image.id, simulated=False,
            enforced={
                "network": policy.network, "cpus": policy.cpus, "memory_mb": policy.memory_mb, "pids": policy.pids,
                "disk": "tmpfs, counted against memory", "read_only_root": True, "capabilities": "none",
                "command_user": _RUN_USER, "workspace_writable": policy.workspace_writable,
            },
        )

    def write_workspace(self, sandbox_id: str, archive: bytes) -> None:
        owner = _RUN_USER if self._policies[sandbox_id].workspace_writable else _ROOT
        self._transfer(sandbox_id, owner, ["sh", "-c", _UNPACK, WORKSPACE], archive, max_bytes=_MB)

    def read_workspace(self, sandbox_id: str, max_bytes: int) -> bytes:
        try:
            return self._transfer(sandbox_id, _RUN_USER, ["tar", "-cf", "-", "-C", WORKSPACE, "."], None, max_bytes=max_bytes)
        except SandboxUnavailable as exc:
            raise WorkspaceUnreadable(exc.detail) from exc

    def write_scratch(self, sandbox_id: str, folder: str, archive: bytes) -> None:
        target = f"{SCRATCH}/{folder}"
        self._transfer(sandbox_id, _RUN_USER, ["sh", "-c", f'mkdir "$0" && {_UNPACK}', target], archive, max_bytes=_MB)

    def _transfer(self, sandbox_id: str, user: str, argv: list[str], stdin: bytes | None, *, max_bytes: int) -> bytes:
        done = _run_bounded(_exec(sandbox_id, user, "/", argv), stdin, _TRANSFER_TIMEOUT_S, max_bytes)
        if done.exit_code != 0:
            why = "it did not finish in time" if done.expired else "it is too large" if done.overflowed else done.stderr[:300].decode(errors="replace")
            raise SandboxUnavailable(f"moving files to or from the sandbox failed: {why}")
        return done.stdout

    def run(self, sandbox_id: str, command: SandboxCommand) -> CommandResult:
        # `timeout` stops the command inside the container. Docker only stops its own client.
        argv = ["timeout", "-k", "1", str(command.timeout_s), *command.argv]
        limit = self._policies[sandbox_id].output_bytes
        done = _run_bounded(_exec(sandbox_id, _RUN_USER, command.cwd, argv), None, command.timeout_s + _GRACE_S, limit)
        if done.expired:
            raise TransientSandboxError(f"the sandbox did not answer {_GRACE_S:.0f}s after the command's deadline")
        if done.overflowed:
            return CommandResult("output_limit", None, "", "")
        # A command can exit 124 by itself, so the clock here decides whether it ran out of time.
        if done.exit_code in _KILLED and done.duration_s >= command.timeout_s:
            return CommandResult("timed_out", None, "", "")
        return CommandResult("exited", done.exit_code, done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace"))

    def destroy(self, sandbox_id: str) -> None:
        try:
            self._client.containers.get(sandbox_id).remove(force=True)
        except NotFound:
            pass
        except APIError as exc:
            # 409: Docker is already removing it.
            if exc.status_code != 409:
                raise TransientSandboxError(f"could not remove container {sandbox_id[:12]}: {exc}") from exc
        except DockerException as exc:
            raise TransientSandboxError(f"could not remove container {sandbox_id[:12]}: {exc}") from exc
        self._policies.pop(sandbox_id, None)

    def expired(self, now: float) -> list[str]:
        held = self._client.containers.list(all=True, filters={"label": f"{KIND_LABEL}={KIND}"})
        return [container.id for container in held if float(container.labels[LEASE_LABEL]) < now]


def _exec(sandbox_id: str, user: str, cwd: str, argv: list[str]) -> list[str]:
    return ["docker", "exec", "-i", "-u", user, "-w", cwd, sandbox_id, *argv]


@dataclass(frozen=True)
class _Finished:
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    duration_s: float
    expired: bool
    overflowed: bool


def _run_bounded(argv: list[str], stdin: bytes | None, deadline_s: float, max_bytes: int) -> _Finished:
    """Run a local command, keeping at most `max_bytes` of each stream. It is killed past either bound."""
    started = time.monotonic()
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    kept: dict[str, bytes] = {}
    overflowed = threading.Event()

    def drain(name: str, stream) -> None:
        content = stream.read(max_bytes + 1)
        kept[name] = content[:max_bytes]
        if len(content) > max_bytes:
            overflowed.set()
            process.kill()

    def feed() -> None:
        try:
            with process.stdin as pipe:
                pipe.write(stdin or b"")
        except BrokenPipeError:
            pass  # The command ended without reading. Its exit code says why.

    workers = [
        threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True),
        threading.Thread(target=feed, daemon=True),
    ]
    for worker in workers:
        worker.start()
    expired = False
    try:
        process.wait(deadline_s)
    except subprocess.TimeoutExpired:
        expired = True
        process.kill()
        process.wait()
    for worker in workers:
        worker.join()
    process.stdout.close()
    process.stderr.close()
    return _Finished(
        process.returncode, kept["stdout"], kept["stderr"], time.monotonic() - started, expired, overflowed.is_set(),
    )
