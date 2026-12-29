"""Intake: every change a submission makes is inside its scope, or the submission is refused."""
from __future__ import annotations

import pytest

from forge.contracts.repair import ChangeSet, EditScope, FileChange, SizeLimits
from forge.repair.intake import scope_violations
from forge.repair.trees import FileEntry, change_set

BASE = {
    "src/pkg/core.py": FileEntry(b"x = 1\n"),
    "tests/test_core.py": FileEntry(b"t = 1\n"),
}
SCOPE = EditScope(paths=("src/pkg/",), suffixes=(".py",))
LIMITS = SizeLimits(max_files=3, max_file_bytes=40, max_total_bytes=60)


def _codes(changes: ChangeSet) -> set[str]:
    return {violation.code for violation in scope_violations(changes, BASE, SCOPE, LIMITS)}


def _edit(**files: bytes) -> ChangeSet:
    return change_set(BASE, {**BASE, **{path: FileEntry(content) for path, content in files.items()}})


def _one(path: str, content: bytes = b"y", kind: str = "added", executable: bool = False) -> ChangeSet:
    return ChangeSet(changes=(FileChange.of(path, kind, content, executable),))


def test_an_edit_and_a_new_module_in_scope_are_accepted():
    assert _codes(_edit(**{"src/pkg/core.py": b"x = 2\n", "src/pkg/new.py": b"n = 1\n"})) == set()


def test_no_changes_is_a_valid_submission():
    assert _codes(ChangeSet(changes=())) == set()


@pytest.mark.parametrize("path", ["tests/test_core.py", "src/other.py", "src/pkg.py", "src/pkg/data.json", "setup.cfg"])
def test_a_change_outside_the_scope_is_refused(path):
    assert _codes(_edit(**{path: b"changed\n"})) == {"out_of_scope"}


def test_deleting_a_protected_file_is_refused():
    assert _codes(change_set(BASE, {"src/pkg/core.py": BASE["src/pkg/core.py"]})) == {"out_of_scope"}


@pytest.mark.parametrize("path", [
    "src/pkg/../../tests/x.py", "/src/pkg/x.py", "src/pkg//x.py", "./src/pkg/x.py", "src/pkg/a\nb.py", "src\\pkg\\x.py", "",
])
def test_a_path_that_is_not_plain_and_relative_is_refused(path):
    assert "unsafe_path" in _codes(_one(path))


def test_paths_that_collide_are_refused():
    twice = ChangeSet(changes=(FileChange.of("src/pkg/a.py", "added", b"1"), FileChange.of("src/pkg/A.py", "added", b"2")))
    nested = ChangeSet(changes=(FileChange.of("src/pkg/a.py", "added", b"1"), FileChange.of("src/pkg/a.py/b.py", "added", b"2")))
    assert _codes(twice) == {"path_conflict"}
    assert _codes(nested) == {"path_conflict"}


def test_changes_made_against_another_baseline_are_refused():
    assert _codes(_one("src/pkg/core.py", kind="added")) == {"wrong_baseline"}
    assert _codes(_one("src/pkg/gone.py", kind="modified")) == {"wrong_baseline"}
    assert _codes(ChangeSet(changes=(FileChange(path="src/pkg/gone.py", kind="deleted"),))) == {"wrong_baseline"}


def test_binary_content_and_new_executables_are_refused():
    assert _codes(_one("src/pkg/b.py", b"\xff\xfe\x00")) == {"not_text"}
    assert _codes(_one("src/pkg/b.py", b"ok", executable=True)) == {"mode_change"}


def test_size_limits_are_enforced():
    assert _codes(_one("src/pkg/big.py", b"x" * 41)) == {"file_too_large"}
    many = _edit(**{f"src/pkg/m{n}.py": b"1" for n in range(4)})
    assert _codes(many) == {"too_many_files"}
    assert _codes(_edit(**{f"src/pkg/m{n}.py": b"1" * 25 for n in range(3)})) == {"change_too_large"}
