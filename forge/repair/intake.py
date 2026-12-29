"""Whether a submission stays inside what its task lets it change.

Every change is judged. A submission with one bad change is refused whole: it
is never trimmed to its good part and graded on that.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import PurePosixPath

from forge.contracts.repair import ChangeSet, EditScope, FileChange, SizeLimits, Violation
from forge.repair.trees import Tree, apply_changes, is_plain_path


def scope_violations(changes: ChangeSet, baseline: Tree, scope: EditScope, limits: SizeLimits) -> list[Violation]:
    """Every rule the submission breaks. An empty list means it may be verified."""
    found = [violation for change in changes.changes for violation in _change_violations(change, baseline, scope, limits)]
    if len(changes.changes) > limits.max_files:
        found.append(Violation(code="too_many_files", path=""))
    if sum(len(change.content) for change in changes.changes) > limits.max_total_bytes:
        found.append(Violation(code="change_too_large", path=""))
    return found + _conflicts(changes, baseline)


def _change_violations(
    change: FileChange, baseline: Tree, scope: EditScope, limits: SizeLimits
) -> Iterator[Violation]:
    def broken(code: str) -> Violation:
        return Violation(code=code, path=change.path)

    if not is_plain_path(change.path):
        yield broken("unsafe_path")
        return
    if not _in_scope(change.path, scope):
        yield broken("out_of_scope")
        return
    if (change.path in baseline) != (change.kind != "added"):
        yield broken("wrong_baseline")
    if change.kind == "deleted":
        return
    if len(change.content) > limits.max_file_bytes:
        yield broken("file_too_large")
    if not _is_text(change.content):
        yield broken("not_text")
    if change.executable != (change.path in baseline and baseline[change.path].executable):
        yield broken("mode_change")


def _in_scope(path: str, scope: EditScope) -> bool:
    covered = any(path.startswith(allowed) if allowed.endswith("/") else path == allowed for allowed in scope.paths)
    return covered and path.endswith(scope.suffixes)


def _is_text(content: bytes) -> bool:
    try:
        return "\x00" not in content.decode("utf-8")
    except UnicodeDecodeError:
        return False


def _conflicts(changes: ChangeSet, baseline: Tree) -> list[Violation]:
    """Changed paths that name one file twice, differ only by case, or put a file inside another file."""
    result = apply_changes(baseline, changes).keys()
    repeats = Counter(change.path for change in changes.changes)
    folded = Counter(path.casefold() for path in result)
    folders = {str(parent) for path in result for parent in PurePosixPath(path).parents}
    return [
        Violation(code="path_conflict", path=path)
        for path in repeats
        if repeats[path] > 1 or (path in result and (folded[path.casefold()] > 1 or path in folders))
    ]
