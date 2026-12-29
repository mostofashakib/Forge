"""File trees as values: digests, change sets, and tar archives.

A tree maps a relative path to a file. Folders are not recorded, as in git.
Archives come out of sandboxes an agent controlled, so nothing in them is
trusted: anything other than a plain file under a plain path is refused.
"""
from __future__ import annotations

import hashlib
import io
import os
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from forge.contracts.repair import ChangeKind, ChangeSet, FileChange
from forge.runtime.canonical import canonical_hash


@dataclass(frozen=True)
class FileEntry:
    content: bytes
    executable: bool = False


Tree = Mapping[str, FileEntry]


class UnsafeArchive(ValueError):
    """A workspace holds something that cannot be collected: a link, a device, an escape, or too much data."""


def content_digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def tree_digest(tree: Tree) -> str:
    return canonical_hash({path: [content_digest(entry.content), entry.executable] for path, entry in tree.items()})


def changes_digest(changes: ChangeSet) -> str:
    return canonical_hash(changes.model_dump(mode="json"))


def is_plain_path(path: str) -> bool:
    """Whether the path is relative, normalized, and printable, so it means the same file everywhere."""
    if not path or "\\" in path or not path.isprintable() or path.startswith("/"):
        return False
    return ".." not in PurePosixPath(path).parts and str(PurePosixPath(path)) == path != "."


def change_set(baseline: Tree, tree: Tree) -> ChangeSet:
    """Every file that differs, in path order."""
    changes = []
    for path in sorted(baseline.keys() | tree.keys()):
        if path not in tree:
            changes.append(FileChange(path=path, kind="deleted"))
        elif baseline.get(path) != tree[path]:
            kind: ChangeKind = "modified" if path in baseline else "added"
            changes.append(FileChange.of(path, kind, tree[path].content, tree[path].executable))
    return ChangeSet(changes=tuple(changes))


def apply_changes(baseline: Tree, changes: ChangeSet) -> dict[str, FileEntry]:
    """A new tree. The baseline is left as it was."""
    tree = dict(baseline)
    for change in changes.changes:
        if change.kind == "deleted":
            tree.pop(change.path, None)
        else:
            tree[change.path] = FileEntry(change.content, change.executable)
    return tree


def read_directory(root: Path) -> dict[str, FileEntry]:
    """Every file under a folder on this machine. A link is refused, since it can point outside the folder."""
    tree: dict[str, FileEntry] = {}
    for folder, subfolders, names in os.walk(root):
        for name in sorted([*names, *subfolders]):
            path = Path(folder) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise UnsafeArchive(f"{relative} is not a plain file")
            if path.is_file():
                tree[relative] = FileEntry(path.read_bytes(), bool(path.stat().st_mode & 0o111))
    return tree


def archive_tree(tree: Tree) -> bytes:
    """A tar of the tree. The same tree always gives the same bytes."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(tree):
            info = tarfile.TarInfo(path)
            info.size = len(tree[path].content)
            info.mode = 0o755 if tree[path].executable else 0o644
            archive.addfile(info, io.BytesIO(tree[path].content))
    return buffer.getvalue()


def unpack_tree(archive: bytes, *, max_bytes: int) -> dict[str, FileEntry]:
    """The files in a tar from an untrusted workspace. Raises UnsafeArchive for anything but plain files."""
    tree: dict[str, FileEntry] = {}
    remaining = max_bytes
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            for member in tar:
                path = member.name.removeprefix("./")
                if member.isdir():
                    continue
                file = tar.extractfile(member) if member.isreg() else None
                if file is None:
                    raise UnsafeArchive(f"{member.name} is not a plain file")
                if not is_plain_path(path):
                    raise UnsafeArchive(f"{member.name!r} is not a plain relative path")
                if path in tree:
                    raise UnsafeArchive(f"{path} appears twice")
                remaining -= member.size
                if remaining < 0:
                    raise UnsafeArchive(f"the workspace is larger than {max_bytes} bytes")
                tree[path] = FileEntry(file.read(), bool(member.mode & 0o111))
    except tarfile.TarError as exc:
        raise UnsafeArchive(f"unreadable workspace archive: {exc}") from exc
    return tree
