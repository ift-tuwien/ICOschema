"""A file in use is a `FileBusyError` (an `OSError`), so an application can tell "busy, try again" from a real I/O
error; nothing waits and nothing is changed."""

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import icoschema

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
