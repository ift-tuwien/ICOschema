"""Making a write survive a power loss: `fsync` of a file and of its directory, before and after the rename (or
link) that publishes it. Used by `icoschema.convert`/`compact` and the in-place writers.
"""

from __future__ import annotations

import os


def fsync_file(path: str) -> None:
    """Have the operating system write the file `path` to the disk (`os.fsync`), so a rename that publishes it
    can't survive a power loss without its content."""
    descriptor = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))  # Windows needs a writable handle
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_directory(directory: str) -> None:
    """Have the operating system write the entries of `directory` (a rename or link in it) to the disk. Skipped
    on Windows, which can't open a directory for that (NTFS journals its metadata), and on a file system that
    can't (`OSError` from `fsync`, e.g. some network shares)."""
    if os.name == "nt":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    except OSError:  # EINVAL on a file system that can't sync a directory
        pass
    finally:
        os.close(descriptor)
