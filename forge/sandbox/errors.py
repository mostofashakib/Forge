"""What goes wrong with a sandbox. All of it is infrastructure, never the submission's fault."""
from __future__ import annotations

from forge.runtime.reliability.failures import InfrastructureCrash

REASON_SANDBOX_FAILED = "sandbox_failed"


class SandboxFailure(InfrastructureCrash):
    def __init__(self, detail: str) -> None:
        super().__init__(REASON_SANDBOX_FAILED, detail)


class TransientSandboxError(SandboxFailure):
    """The provider may succeed if asked again: a timeout, a rate limit, no capacity."""


class SandboxUnavailable(SandboxFailure):
    """The provider refused or the sandbox is gone. Asking again will not help."""


class IsolationUnsupported(SandboxFailure):
    """The provider cannot enforce the policy. Nothing runs under a weaker one."""


class WorkspaceUnreadable(SandboxFailure):
    """The workspace could not be collected, for example because it is too large."""


class SandboxCancelled(SandboxFailure):
    """The caller asked to stop."""
