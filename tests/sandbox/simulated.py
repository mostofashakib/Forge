"""A workspace provider with no isolation: each sandbox is a folder on this machine. Tests only.

It runs commands for real, so checks and rollouts behave as they do in Docker,
and it says `simulated`, so nothing it produces counts as training data.
"""
from __future__ import annotations

import io
import itertools
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from forge.contracts.sandbox import SCRATCH, WORKSPACE, CommandResult, SandboxCommand, SandboxFacts, SandboxPolicy
from forge.sandbox.errors import SandboxUnavailable, TransientSandboxError, WorkspaceUnreadable

LEASE = "forge.lease-expires"


class LocalMachine:
    """One folder standing in for a sandbox's disk. Sandbox paths in commands are mapped onto it."""

    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="forge-simulated-"))
        for mount in (WORKSPACE, SCRATCH):
            (self.root / mount[1:]).mkdir()

    def path(self, sandbox_path: str) -> Path:
        return self.root / sandbox_path.removeprefix("/")

    def local(self, text: str) -> str:
        for mount in (WORKSPACE, SCRATCH):
            text = text.replace(mount, str(self.path(mount)))
        return text

    def run(self, argv, cwd: str, env: dict[str, str], timeout_s: float) -> subprocess.CompletedProcess:
        argv = [sys.executable if part == "python" else self.local(part) for part in argv]
        env = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", **{k: self.local(v) for k, v in env.items()}}
        return subprocess.run(argv, cwd=self.path(cwd), env=env, capture_output=True, timeout=timeout_s)

    def remove(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class SimulatedProvider:
    name = "simulated"

    def __init__(self) -> None:
        self.machines: dict[str, LocalMachine] = {}
        self.policies: dict[str, SandboxPolicy] = {}
        self.labels: dict[str, dict[str, str]] = {}
        self.refusals: list[str] = []
        self.create_failures = 0
        # Commands to answer before the sandbox stops answering at all.
        self.dies_after: int | None = None
        # Docker reports a container that is gone as a command that exited with 1.
        self.dies_like_docker = False
        self.created: list[SandboxPolicy] = []
        self._ids = itertools.count(1)

    def unsupported(self, policy: SandboxPolicy) -> list[str]:
        return list(self.refusals)

    def create(self, policy: SandboxPolicy, labels: dict[str, str]) -> SandboxFacts:
        if self.create_failures:
            self.create_failures -= 1
            raise TransientSandboxError("no capacity")
        sandbox_id = f"sim-{next(self._ids)}"
        self.machines[sandbox_id] = LocalMachine()
        self.policies[sandbox_id], self.labels[sandbox_id] = policy, labels
        self.created.append(policy)
        return SandboxFacts(
            provider=self.name, sandbox_id=sandbox_id, image=policy.image,
            image_id=policy.image.split("@")[1], simulated=True, enforced={},
        )

    def _machine(self, sandbox_id: str) -> LocalMachine:
        if sandbox_id not in self.machines or self.dies_after == 0:
            raise SandboxUnavailable(f"{sandbox_id} is gone")
        return self.machines[sandbox_id]

    def write_workspace(self, sandbox_id: str, archive: bytes) -> None:
        workspace = self._machine(sandbox_id).path(WORKSPACE)
        shutil.rmtree(workspace)
        workspace.mkdir()
        self._unpack(archive, workspace)

    def read_workspace(self, sandbox_id: str, max_bytes: int) -> bytes:
        if self.dies_after == 0 and self.dies_like_docker:
            raise WorkspaceUnreadable("No such container")
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            archive.add(self._machine(sandbox_id).path(WORKSPACE), arcname=".")
        if len(buffer.getvalue()) > max_bytes:
            raise WorkspaceUnreadable(f"the workspace archive is larger than {max_bytes} bytes")
        return buffer.getvalue()

    def write_scratch(self, sandbox_id: str, folder: str, archive: bytes) -> None:
        target = self._machine(sandbox_id).path(SCRATCH) / folder
        target.mkdir()
        self._unpack(archive, target)

    @staticmethod
    def _unpack(archive: bytes, target: Path) -> None:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(target, filter="data")

    def run(self, sandbox_id: str, command: SandboxCommand) -> CommandResult:
        if self.dies_after == 0 and self.dies_like_docker:
            return CommandResult("exited", 1, "", "No such container")
        machine, policy = self._machine(sandbox_id), self.policies[sandbox_id]
        if self.dies_after is not None:
            self.dies_after -= 1
        try:
            done = machine.run(command.argv, command.cwd, policy.env, command.timeout_s)
        except subprocess.TimeoutExpired:
            return CommandResult("timed_out", None, "", "")
        except FileNotFoundError as exc:
            return CommandResult("exited", 127, "", str(exc))
        if len(done.stdout) > policy.output_bytes:
            return CommandResult("output_limit", None, "", "")
        return CommandResult("exited", done.returncode, done.stdout.decode(errors="replace"), done.stderr.decode(errors="replace"))

    def destroy(self, sandbox_id: str) -> None:
        machine = self.machines.pop(sandbox_id, None)
        if machine:
            machine.remove()

    def expired(self, now: float) -> list[str]:
        return [i for i in self.machines if float(self.labels[i][LEASE]) < now]
