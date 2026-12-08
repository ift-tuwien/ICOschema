"""A file in use is a `FileBusyError` (an `OSError`), so an application can tell "busy, try again" from a real I/O
error; nothing waits and nothing is changed."""

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Self

import numpy as np
import pytest

import icoschema
from icoschema import _safety

PACKETS = Path(__file__).resolve().parent / "v2" / "data" / "hdf5_2.0_3ch.hdf5"


def test_it_is_an_os_error_and_exported() -> None:
    assert issubclass(icoschema.FileBusyError, OSError)
    assert "FileBusyError" in icoschema.__all__


def test_a_write_while_a_reader_has_the_file_open_is_busy(tmp_path: Path) -> None:
    path = tmp_path / "f.hdf5"
    shutil.copy(PACKETS, path)
    before = path.read_bytes()
    with icoschema.open_arrays(path):
        with pytest.raises(icoschema.FileBusyError):
            icoschema.append_computation(path, "new", np.ones(3))
        with pytest.raises(icoschema.FileBusyError):
            icoschema.remove_computation(path, "rms/ch1")
    assert path.read_bytes() == before
    icoschema.append_computation(path, "new", np.ones(3))  # the reader is closed: it works


def test_a_read_while_another_process_writes_is_busy(tmp_path: Path) -> None:
    path = tmp_path / "f.hdf5"
    shutil.copy(PACKETS, path)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys, h5py
                f = h5py.File(sys.argv[1], "a")
                print("ready", flush=True)
                sys.stdin.read()
                """
            ),
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "ready"
        with pytest.raises(icoschema.FileBusyError):
            icoschema.read_header(path)
        with pytest.raises(icoschema.FileBusyError):
            icoschema.append_computation(path, "new", np.ones(3))
    finally:
        assert holder.stdin is not None
        holder.stdin.close()
        holder.wait(timeout=30)
    assert icoschema.read_header(path).computations


def test_other_os_errors_stay_what_they_were(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as caught:
        icoschema.read_header(tmp_path / "missing.hdf5")
    assert not isinstance(caught.value, icoschema.FileBusyError)


class _Locked:
    """A file whose read is refused as on Windows when a writer holds the mandatory lock"""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    @staticmethod
    def read(*_args: object) -> bytes:
        raise PermissionError(13, "Permission denied")


def test_a_head_refused_on_windows_is_answered_by_hdf5_when_this_process_has_the_file_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "f.hdf5"
    shutil.copy(PACKETS, path)
    monkeypatch.setattr(_safety, "_IS_WINDOWS", True)
    monkeypatch.setattr("builtins.open", lambda *_a, **_k: _Locked())
    assert _safety.read_head(path) == _safety._HDF5_SIGNATURE


def test_a_head_refused_on_windows_stays_busy_when_hdf5_cannot_open_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "not_hdf5.bin"
    path.write_bytes(b"x" * 64)
    monkeypatch.setattr(_safety, "_IS_WINDOWS", True)
    monkeypatch.setattr("builtins.open", lambda *_a, **_k: _Locked())
    with pytest.raises(icoschema.FileBusyError):
        _safety.read_head(path)
