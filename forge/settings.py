from __future__ import annotations

import os
from pathlib import Path

from forge.config import get_config


DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_DATABASE_URL = "sqlite:///./forge.db"
DEFAULT_GENERATED_ENVS_DIR = "generated_envs"
DEFAULT_SANDBOX_LIMIT = 10
DEFAULT_REPAIR_SUBMISSIONS_PER_HOUR = 30
DEFAULT_SANDBOX_HOST = "127.0.0.1"


def determinism_enabled() -> bool:
    """Return the experiment determinism mode (on by default)."""
    val = os.environ.get("FORGE_DETERMINISM")
    if val is not None:
        val = val.strip().lower()
        if val not in {"on", "off"}:
            raise ValueError("FORGE_DETERMINISM must be 'on' or 'off'")
        return val == "on"
    return get_config().evaluation.determinism_enabled


def experiment_seed(seed: int) -> int | None:
    """Drop configured seeds when running the determinism-off ablation."""
    return seed if determinism_enabled() else None


def redis_url() -> str:
    return os.environ.get("REDIS_URL", get_config().storage.redis_url)


def generated_envs_root() -> Path:
    return Path(os.environ.get("FORGE_GENERATED_ENVS_DIR", get_config().storage.generated_envs_dir))


def repair_tasks_root() -> Path:
    """The folder of repair tasks. FORGE_REPAIR_TASKS_DIR replaces the example tasks in this repository."""
    default = Path(__file__).resolve().parents[1] / "examples" / "repair_tasks"
    return Path(os.environ.get("FORGE_REPAIR_TASKS_DIR") or default)


def repair_submissions_per_hour() -> int:
    """New outside submissions one repair task takes in an hour, from FORGE_REPAIR_SUBMISSIONS_PER_HOUR."""
    raw = os.environ.get("FORGE_REPAIR_SUBMISSIONS_PER_HOUR", "").strip() or str(DEFAULT_REPAIR_SUBMISSIONS_PER_HOUR)
    if not raw.isdecimal():
        raise ValueError(f"FORGE_REPAIR_SUBMISSIONS_PER_HOUR must be a whole number, got {raw!r}")
    return int(raw)


def database_url() -> str:
    return os.environ.get("FORGE_DB_URL", get_config().storage.database_url)


def sandbox_limit() -> int:
    return int(os.environ.get("FORGE_SANDBOX_LIMIT", str(get_config().sandbox.sandbox_limit)))


def sandbox_url(port: int, scheme: str = "http") -> str:
    """The URL of a sandbox port. FORGE_SANDBOX_HOST names the machine sandboxes run on."""
    if not isinstance(port, int) or not 0 < port < 65536:
        raise ValueError(f"sandbox port must be 1-65535, got {port!r}")
    host = os.environ.get("FORGE_SANDBOX_HOST", "").strip() or DEFAULT_SANDBOX_HOST
    return f"{scheme}://{host}:{port}"
