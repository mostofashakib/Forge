"""File trees: digests, change sets, and archives that came from an untrusted workspace."""
from __future__ import annotations

import io
import tarfile

import pytest

from forge.repair.trees import (
    FileEntry,
    UnsafeArchive,
    apply_changes,
    archive_tree,
    change_set,
    changes_digest,
    read_directory,
    tree_digest,
    unpack_tree,
)

BASE = {"src/a.py": FileEntry(b"a = 1\n"), "src/b.py": FileEntry(b"b = 1\n")}
EDITED = {"src/a.py": FileEntry(b"a = 2\n"), "src/c.py": FileEntry(b"c = 1\n", executable=True)}


def _tar(*members: tuple[tarfile.TarInfo, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for info, content in members:
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _member(name: str, kind: bytes = tarfile.REGTYPE, link: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, link
    return info


def test_changes_applied_to_the_baseline_give_the_edited_tree():
    changes = change_set(BASE, EDITED)

    assert [(c.path, c.kind) for c in changes.changes] == [
        ("src/a.py", "modified"), ("src/b.py", "deleted"), ("src/c.py", "added"),
    ]
    assert apply_changes(BASE, changes) == EDITED


def test_applying_changes_does_not_alter_the_parent_tree():
    before = dict(BASE)
    apply_changes(BASE, change_set(BASE, EDITED))
    assert BASE == before


def test_an_unchanged_tree_has_no_changes():
    assert change_set(BASE, dict(BASE)).changes == ()


def test_the_digest_covers_content_path_and_mode_but_not_order():
    assert tree_digest(BASE) == tree_digest(dict(reversed(BASE.items())))
    assert tree_digest(BASE) != tree_digest({**BASE, "src/a.py": FileEntry(b"a = 1\n", executable=True)})
    assert tree_digest({"x": FileEntry(b"")}) != tree_digest({"y": FileEntry(b"")})
    assert changes_digest(change_set(BASE, EDITED)) != changes_digest(change_set(BASE, BASE))


def test_an_archive_round_trips():
    assert unpack_tree(archive_tree(EDITED), max_bytes=1000) == EDITED


@pytest.mark.parametrize("member", [
    _member("src/link", tarfile.SYMTYPE, "/etc/passwd"),
    _member("src/hard", tarfile.LNKTYPE, "src/a.py"),
    _member("src/pipe", tarfile.FIFOTYPE),
    _member("../escape.py"),
    _member("/etc/cron.d/x"),
])
def test_an_archive_with_an_unsafe_member_is_refused_by_name(member):
    with pytest.raises(UnsafeArchive, match=member.name.replace(".", r"\.")):
        unpack_tree(_tar((member, b"")), max_bytes=1000)


def test_an_archive_naming_one_path_twice_is_refused():
    with pytest.raises(UnsafeArchive, match="twice"):
        unpack_tree(_tar((_member("a.py"), b"1"), (_member("./a.py"), b"2")), max_bytes=1000)


def test_an_archive_over_the_size_limit_is_refused():
    with pytest.raises(UnsafeArchive, match="larger"):
        unpack_tree(_tar((_member("a.py"), b"x" * 50)), max_bytes=49)


def test_bytes_that_are_not_an_archive_are_refused():
    with pytest.raises(UnsafeArchive):
        unpack_tree(b"not a tar" * 100, max_bytes=1000)


def test_a_directory_with_a_symlink_is_refused(tmp_path):
    (tmp_path / "real.py").write_text("x = 1\n")
    assert set(read_directory(tmp_path)) == {"real.py"}
    (tmp_path / "link.py").symlink_to("real.py")
    with pytest.raises(UnsafeArchive, match="link.py"):
        read_directory(tmp_path)
