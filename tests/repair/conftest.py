from __future__ import annotations

import pytest

from tests.sandbox.simulated import SimulatedProvider


@pytest.fixture
def provider():
    provider = SimulatedProvider()
    yield provider
    for sandbox_id in list(provider.machines):
        provider.destroy(sandbox_id)


@pytest.fixture
def session_factory(tmp_path, monkeypatch):
    """A new database, reached the way the API, the worker, and the CLI reach it."""
    monkeypatch.setenv("FORGE_DB_URL", f"sqlite:///{tmp_path}/test.db")
    from backend.app import database

    monkeypatch.setattr(database, "_engine", None)
    monkeypatch.setattr(database, "_SessionLocal", None)
    database.init_db()
    return database.get_session_factory()


@pytest.fixture
def db(session_factory):
    with session_factory() as session:
        yield session


@pytest.fixture
def service(provider):
    from backend.app.services.repair_service import RepairService
    from forge.sandbox.lifecycle import SandboxLifecycle
    from tests.repair.support import catalog

    return RepairService(catalog(), SandboxLifecycle(provider, create_retries=0, sleep=lambda s: None))
