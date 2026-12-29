"""The pilot script: an outage costs one rollout, and never the ones after it."""
from __future__ import annotations

import pytest

from examples.repair_pilot import _run
from forge.repair.rollout import RolloutRequest
from tests.repair.support import DIRECT, ScriptedPolicy, approved


def test_a_lost_sandbox_is_printed_and_the_next_rollout_still_runs(service, db, provider, capsys):
    provider.dies_after, provider.dies_like_docker = 1, True
    _run(service, db, approved(), ScriptedPolicy(*DIRECT), RolloutRequest("lost", "scripted:test"))
    provider.dies_after = None
    _run(service, db, approved(), ScriptedPolicy(*DIRECT), RolloutRequest("next", "scripted:test"))
    lost, following = capsys.readouterr().out.splitlines()
    assert lost.startswith("lost: stopped by SandboxUnavailable")
    assert following == "next-a1: public tests passed, verdict accepted []"


def test_a_bug_is_not_passed_off_as_an_outage(service, db, capsys):
    broken = ScriptedPolicy(KeyError("a bug in the policy"))
    with pytest.raises(KeyError, match="a bug in the policy"):
        _run(service, db, approved(), broken, RolloutRequest("broken", "scripted:test"))
    assert capsys.readouterr().out == ""
