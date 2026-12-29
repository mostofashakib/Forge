from __future__ import annotations

import pytest

from tests.sandbox.simulated import SimulatedProvider


@pytest.fixture
def provider():
    provider = SimulatedProvider()
    yield provider
    for sandbox_id in list(provider.machines):
        provider.destroy(sandbox_id)
