"""Which provider this deployment runs sandboxes on. FORGE_REPAIR_SANDBOX names it, with no default."""
from __future__ import annotations

import os

from forge.contracts.sandbox import WorkspaceProvider

VARIABLE = "FORGE_REPAIR_SANDBOX"


class SandboxNotConfigured(RuntimeError):
    """No usable sandbox provider was chosen."""


def workspace_provider() -> WorkspaceProvider:
    """The configured provider. Each SDK is imported only when it is the one chosen."""
    choice = os.environ.get(VARIABLE, "").strip()
    if choice == "docker":
        from forge.sandbox.docker_provider import docker_provider_from_env
        return docker_provider_from_env()
    if choice == "daytona":
        from forge.sandbox.daytona_provider import daytona_provider_from_env
        return daytona_provider_from_env()
    raise SandboxNotConfigured(f"set {VARIABLE} to one of docker, daytona. It is {choice!r}.")
