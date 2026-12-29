"""Contracts for sandbox execution and microVM isolation.

Provides ports for container and hardware-isolated microVM runtimes (Firecracker).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class IsolationBackendType(str, Enum):
    """Supported sandbox isolation technologies."""

    FIRECRACKER = "firecracker"
    DOCKER = "docker"


@dataclass(frozen=True)
class SandboxInstance:
    """Active sandbox instance metadata."""

    instance_id: str
    backend_type: IsolationBackendType
    port: int
    env_name: str
    socket_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FirecrackerVMConfig:
    """Configuration for booting a Firecracker microVM instance."""

    vcpu_count: int = 2
    mem_size_mib: int = 1024
    kernel_image_path: str = "/tmp/forge-firecracker/vmlinux"
    rootfs_path: str = "/tmp/forge-firecracker/rootfs.ext4"
    boot_args: str = "console=ttyS0 reboot=k panic=1 pci=off init=/init root=/dev/vda rw"
    jailer_uid: int | None = 1000
    jailer_gid: int | None = 1000
    chroot_base: str = "/tmp/forge-jailer"
    net_host_dev: str = "tap0"
    guest_mac: str = "AA:FC:00:00:00:01"
    guest_ip: str = "172.16.0.2"
    host_ip: str = "172.16.0.1"
    netmask: str = "255.255.255.0"


@runtime_checkable
class SandboxIsolationBackend(Protocol):
    """Protocol for environment isolation providers (MicroVMs vs Containers)."""

    @property
    def backend_type(self) -> IsolationBackendType:
        """The active isolation technology."""
        ...

    def run(self, env_name: str, image_or_rootfs: str) -> tuple[str, int]:
        """Start an HTTP app sandbox and return (instance_id, bound_port)."""
        ...

    def run_cli(self, env_name: str) -> tuple[str, int]:
        """Start a sandboxed CLI shell environment."""
        ...

    def run_browser(self, env_name: str) -> tuple[str, int]:
        """Start an isolated browser environment with CDP relay."""
        ...

    def stop(self, instance_id: str) -> None:
        """Terminate and clean up a sandbox instance."""
        ...

    def is_healthy(self, instance_id: str) -> bool:
        """Check if the sandbox instance is active and responding."""
        ...


# ---------------------------------------------------------------------------
# Disposable workspaces
# ---------------------------------------------------------------------------
#
# The backends above run long-lived environments. A workspace sandbox runs
# commands against one file tree and is then destroyed. `forge.sandbox` owns
# its lifecycle. A provider only knows how to do each step.

WORKSPACE = "/workspace"
SCRATCH = "/scratch"


# Name and digest, as in python:3.12-slim@sha256:<64 hex digits>. A tag alone can move.
ImageRef = Annotated[str, Field(pattern=r"@sha256:[0-9a-f]{64}$")]


class SandboxResources(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    cpus: float = Field(gt=0)
    memory_mb: int = Field(gt=0)
    disk_mb: int = Field(gt=0)
    pids: int = Field(gt=0)
    # The sandbox ends itself after this long, even when Forge has crashed.
    lifetime_s: int = Field(gt=0)
    output_bytes: int = Field(gt=0)


class SandboxPolicy(SandboxResources):
    """What a workspace sandbox must enforce. A provider that cannot enforce all of it refuses."""

    role: Literal["agent", "verifier"]
    image: ImageRef
    # Whether commands may change the workspace. A verifier's candidate may not.
    workspace_writable: bool
    network: Literal["none"] = "none"
    env: dict[str, str] = Field(default_factory=dict)


class SandboxFacts(BaseModel):
    """What the provider reports it established, read back after creation."""

    model_config = ConfigDict(frozen=True)

    provider: str
    sandbox_id: str
    image: str
    # The provider's own identity for the image that is running.
    image_id: str
    # True for a stand-in with no real isolation. Its results are never training data by default.
    simulated: bool
    enforced: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class SandboxCommand:
    argv: tuple[str, ...]
    timeout_s: float
    cwd: str = WORKSPACE


@dataclass(frozen=True)
class CommandResult:
    ended: Literal["exited", "timed_out", "output_limit"]
    exit_code: int | None
    stdout: str
    stderr: str


class WorkspaceProvider(Protocol):
    """One way to run a disposable workspace. Raises the errors in `forge.sandbox.errors`."""

    name: str

    def unsupported(self, policy: SandboxPolicy) -> list[str]:
        """Every part of the policy this provider cannot enforce, each with what to do about it."""
        ...

    def create(self, policy: SandboxPolicy, labels: dict[str, str]) -> SandboxFacts: ...

    def write_workspace(self, sandbox_id: str, archive: bytes) -> None:
        """Make the workspace hold exactly the files in the tar archive."""
        ...

    def read_workspace(self, sandbox_id: str, max_bytes: int) -> bytes:
        """The workspace as a tar archive."""
        ...

    def write_scratch(self, sandbox_id: str, folder: str, archive: bytes) -> None:
        """Unpack the archive into a new scratch folder that commands may write."""
        ...

    def run(self, sandbox_id: str, command: SandboxCommand) -> CommandResult:
        """Run a command as an unprivileged user."""
        ...

    def destroy(self, sandbox_id: str) -> None:
        """Remove the sandbox. Removing one that is gone is not an error."""
        ...

    def expired(self, now: float) -> list[str]:
        """Sandboxes this provider still holds whose lease ended before `now`."""
        ...
