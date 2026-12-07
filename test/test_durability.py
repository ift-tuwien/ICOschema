"""`convert`, `compact` and the in-place writers sync what they wrote to the disk before they publish it, and
`compact` keeps the old file locked until the new one has replaced it."""

import os
import shutil
import stat
from pathlib import Path

import numpy as np
import pytest

import icoschema
from icoschema import _convert, _durable, v2

ROOT = Path(__file__).resolve().parent
PACKETS = ROOT / "v2" / "data" / "hdf5_2.0_3ch.hdf5"
# Windows can't sync a directory (see `fsync_directory`)
DIRECTORY_SYNC = [] if os.name == "nt" else ["fsync directory"]


@pytest.fixture
def events(monkeypatch) -> list[str]:
    """What happens to the disk, in order: `fsync file <name>`, `fsync directory`, `link`, `rename`, `replace`."""
    log: list[str] = []
    real_fsync = os.fsync

    def fsync(descriptor: int) -> None:
        info = os.fstat(descriptor)
        if stat.S_ISDIR(info.st_mode):
            log.append("fsync directory")
        else:
            log.append(f"fsync file {info.st_ino}")
        real_fsync(descriptor)

    monkeypatch.setattr(_durable.os, "fsync", fsync)
    for name in ("link", "rename", "replace"):
        real = getattr(os, name)

        def wrapped(source, target, *args, _real=real, _name=name, **kwargs):
            log.append(f"{_name} {os.stat(source).st_ino}")
            return _real(source, target, *args, **kwargs)

        monkeypatch.setattr(_convert.os, name, wrapped)
    return log


def test_convert_syncs_the_file_before_it_publishes_it_and_the_directory_after(tmp_path: Path, events: list[str]) -> None:
    destination = tmp_path / "out.hdf5"
    icoschema.convert(PACKETS, destination)
    inode = os.stat(destination).st_ino
    assert events == [f"fsync file {inode}", f"link {inode}", *DIRECTORY_SYNC]


def test_convert_without_hard_links_renames_after_the_sync(tmp_path: Path, events: list[str], monkeypatch) -> None:
    def no_links(*_args, **_kwargs):
        raise OSError("no hard links here")

    monkeypatch.setattr(_convert.os, "link", no_links)
    destination = tmp_path / "out.hdf5"
    icoschema.convert(PACKETS, destination)
    inode = os.stat(destination).st_ino
    assert events == [f"fsync file {inode}", f"rename {inode}", *DIRECTORY_SYNC]


def test_compact_syncs_the_file_before_the_replace_and_the_directory_after(tmp_path: Path, events: list[str]) -> None:
    path = tmp_path / "file.hdf5"
    shutil.copy(PACKETS, path)
    icoschema.compact(path)
    inode = os.stat(path).st_ino
    assert events == [f"fsync file {inode}", f"replace {inode}", *DIRECTORY_SYNC]


@pytest.mark.skipif(os.name == "nt", reason="Windows can't replace an open file, so compact closes it first")
def test_compact_keeps_the_old_file_locked_until_it_is_replaced(tmp_path: Path, monkeypatch) -> None:
    """An in-place write that came between the conversion and the replace would be lost: it can't start."""
    path = tmp_path / "file.hdf5"
    shutil.copy(PACKETS, path)
    real_replace = os.replace
    blocked = []

    def replace(source, target):
        with pytest.raises(OSError):
            v2.append_computation(path, "late", np.ones(3))
        blocked.append(True)
        real_replace(source, target)

    monkeypatch.setattr(_convert.os, "replace", replace)
    icoschema.compact(path)
    assert blocked == [True]
    v2.append_computation(path, "after", np.ones(3))  # released afterwards
    assert "after" in {item.key for item in icoschema.read_header(path).computations}


def test_an_in_place_write_is_synced_when_it_returns(tmp_path: Path, events: list[str]) -> None:
    path = tmp_path / "file.hdf5"
    shutil.copy(PACKETS, path)
    inode = os.stat(path).st_ino
    icoschema.append_computation(path, "x", np.ones(3))
    v2.attachments.add_file(path, "report", b"%PDF")
    v2.attachments.remove_file(path, "report")
    assert events == [f"fsync file {inode}"] * 3


def test_the_directory_is_not_synced_on_windows(tmp_path: Path, monkeypatch) -> None:
    opened = []
    monkeypatch.setattr(_durable.os, "name", "nt")
    monkeypatch.setattr(_durable.os, "open", lambda *args, **kwargs: opened.append(args))
    _durable.fsync_directory(str(tmp_path))
    assert opened == []


def test_a_file_system_that_cannot_sync_a_directory_is_no_error(tmp_path: Path, monkeypatch) -> None:
    def refuse(_descriptor: int) -> None:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(_durable.os, "fsync", refuse)
    _durable.fsync_directory(str(tmp_path))
