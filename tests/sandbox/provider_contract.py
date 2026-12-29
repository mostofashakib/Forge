"""What every workspace provider must do. Each provider's test module runs this whole suite."""
from __future__ import annotations

import pytest

from forge.contracts.sandbox import SandboxCommand, SandboxPolicy
from forge.repair.trees import FileEntry, archive_tree, unpack_tree
from forge.sandbox.errors import WorkspaceUnreadable
from forge.sandbox.lifecycle import SandboxLifecycle

IMAGE = "python:3.12-slim@sha256:f77ac9e44ae96ef2c90b8053ea08c31f8be030f824196b0ae4db6d462c84e51f"
TREE = {"src/a.py": FileEntry(b"print('hi')\n"), "run.sh": FileEntry(b"echo run\n", executable=True)}


def policy(role: str = "agent", **changes) -> SandboxPolicy:
    fields = {
        "role": role, "image": IMAGE, "workspace_writable": role == "agent", "cpus": 1.0, "memory_mb": 1024,
        "disk_mb": 3072, "pids": 64, "lifetime_s": 120, "output_bytes": 10_000,
        "env": {"PYTHONPATH": "/workspace/src", "PYTHONDONTWRITEBYTECODE": "1"},
    }
    return SandboxPolicy(**{**fields, **changes})


def command(*argv: str, timeout_s: float = 20, **fields) -> SandboxCommand:
    return SandboxCommand(argv=argv, timeout_s=timeout_s, **fields)


class ProviderContract:
    """Subclasses define a `provider` fixture."""

    @pytest.fixture
    def lifecycle(self, provider):
        return SandboxLifecycle(provider)

    def test_the_facts_name_the_image_that_was_asked_for(self, lifecycle):
        with lifecycle.open(policy()) as box:
            assert box.facts.image == IMAGE
            assert box.facts.image_id and box.facts.provider

    def test_a_workspace_is_replaced_whole_and_read_back(self, lifecycle):
        with lifecycle.open(policy()) as box:
            box.write_workspace(archive_tree({"old.py": FileEntry(b"old")}))
            box.write_workspace(archive_tree(TREE))
            assert unpack_tree(box.read_workspace(1_000_000), max_bytes=1_000_000) == TREE

    def test_an_agent_edit_shows_in_the_workspace(self, lifecycle):
        with lifecycle.open(policy()) as box:
            box.write_workspace(archive_tree(TREE))
            assert box.run(command("bash", "-c", "echo 'x = 1' > src/a.py")).exit_code == 0
            tree = unpack_tree(box.read_workspace(1_000_000), max_bytes=1_000_000)
            assert tree["src/a.py"].content == b"x = 1\n"

    def test_commands_report_their_output_and_exit_code(self, lifecycle):
        with lifecycle.open(policy()) as box:
            box.write_workspace(archive_tree(TREE))
            assert box.run(command("python", "src/a.py")).stdout == "hi\n"
            failed = box.run(command("python", "-c", "import sys; print('why', file=sys.stderr); sys.exit(3)"))
            assert (failed.ended, failed.exit_code, failed.stderr) == ("exited", 3, "why\n")

    def test_scratch_folders_are_writable_and_separate(self, lifecycle):
        with lifecycle.open(policy("verifier")) as box:
            for folder in ("one", "two"):
                box.write_scratch(folder, archive_tree({"in.txt": FileEntry(folder.encode())}))
            first = box.run(command("bash", "-c", "cat in.txt && touch made && ls", cwd="/scratch/one"))
            second = box.run(command("ls", cwd="/scratch/two"))
            assert first.stdout == "onein.txt\nmade\n"
            assert second.stdout == "in.txt\n"

    def test_a_command_past_its_deadline_is_stopped_and_the_sandbox_still_answers(self, lifecycle):
        with lifecycle.open(policy()) as box:
            assert box.run(command("sleep", "30", timeout_s=1)).ended == "timed_out"
            assert box.answers()

    def test_output_past_the_limit_is_cut_off(self, lifecycle):
        with lifecycle.open(policy()) as box:
            assert box.run(command("python", "-c", "print('x' * 50_000)")).ended == "output_limit"

    def test_a_workspace_past_the_limit_cannot_be_collected(self, lifecycle):
        with lifecycle.open(policy()) as box:
            box.write_workspace(archive_tree({"big.py": FileEntry(b"x" * 50_000)}))
            with pytest.raises(WorkspaceUnreadable):
                box.read_workspace(20_000)

    def test_the_sandbox_is_gone_after_the_block_even_when_it_raises(self, lifecycle, provider):
        with pytest.raises(KeyError):
            with lifecycle.open(policy()) as box:
                sandbox_id = box.facts.sandbox_id
                raise KeyError("caller failed")
        assert sandbox_id not in provider.expired(now=float("inf"))
        provider.destroy(sandbox_id)

    def test_only_a_sandbox_past_its_lease_is_reaped(self, lifecycle, provider):
        with lifecycle.open(policy()) as box:
            assert box.facts.sandbox_id not in lifecycle.reap_expired()
            assert box.facts.sandbox_id in provider.expired(now=float("inf"))
