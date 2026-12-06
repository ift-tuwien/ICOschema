"""Convert a file of any schema version to a file of the latest one, chunk by chunk (`icoschema.convert`), and
rewrite a file of the latest one to give back the space of removed nodes (`icoschema.compact`).

Version-neutral, like `_lazy.py`: the file is read with `icoschema.open_arrays` (a file of an older schema version
as the latest one, by the rules of `icoschema.migrate`), what the latest version doesn't model is found with the
latest version's `Layout` of the file (for a file of an older version, as `_LAYOUTS` says), and the latest version
writes it (`icoschema.vN.storage.convert`, `vN` the latest). When a schema version becomes the latest, add the
layout of its predecessor's files to `_LAYOUTS`. See doc/converting.md.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import os
import uuid
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from . import _schemas, migrate
from ._durable import fsync_directory, fsync_file
from ._lazy import open_arrays
from ._safety import Limits, default_limits, open_hdf5

if TYPE_CHECKING:
    from .v2 import FileHeader

DEFAULT_CHUNK_ROWS = 1 << 18
"""Rows of a source read and written at a time by `convert` (262 144: about 8 MB of a three channel table)."""

Progress = Callable[[int, int], object]


def _latest_storage(module: str) -> Any:
    """A module of the latest schema version's `storage` package (`hdf5`, `preserved`, `convert`)."""
    return importlib.import_module(f"{_schemas.SCHEMA_MODULES[_schemas.LATEST]}.storage.{module}")


def _v1_layout(f: Any, _path: str, header: FileHeader) -> Any:
    return migrate.v1_layout(f, header.source_names)


# (schema version of an HDF5 file, latest schema version) -> where the file keeps what its version models, as
# the latest version's `Layout` (a file of the latest version has its `hdf5.layout_of`)
_LAYOUTS: dict[tuple[int, int], Callable[[Any, str, Any], Any]] = {
    (1, 2): _v1_layout,
}


def _layout(f: Any, path: str, header: FileHeader, version: int) -> Any:
    if version == _schemas.LATEST:
        return _latest_storage("hdf5").layout_of(f, path, header.source_names)
    try:
        layout = _LAYOUTS[(version, _schemas.LATEST)]
    except KeyError:
        raise ValueError(f"No migration from schema version {version} to {_schemas.LATEST}") from None
    return layout(f, path, header)


@contextlib.contextmanager
def _extras(path: str, header: FileHeader, version: int, limits: Limits) -> Iterator[Any]:
    """The pictures, embedded files and preserved nodes of the HDF5 file `path` (`None` for TDMS), with the
    preserved datasets left in the file (open until the block ends) to be copied in pieces."""
    if header.file_format != "hdf5":
        yield None
        return
    hdf5, preserved = _latest_storage("hdf5"), _latest_storage("preserved")
    with open_hdf5(path, "r", limits) as f:  # open until the deferred datasets are written; checked (again)
        with preserved.deferred_datasets():
            layout = _layout(f, path, header, version)
            computations = {computation.key for computation in header.computations}
            steps = {step.node for step in header.steps}
            extras = hdf5.extras_of(f, layout, computations, steps)
        yield extras


def _temporary_name(destination: str) -> str:
    directory, name = os.path.split(destination)
    return os.path.join(directory, f".{name}.{uuid.uuid4().hex}.converting")


def _publish(temporary: str, destination: str) -> None:
    """Give the finished `temporary` the name `destination`, refusing to replace a file that appeared since. The
    content is on the disk before the name is (`fsync_file`), and the name before this returns."""
    fsync_file(temporary)
    directory = os.path.dirname(os.path.abspath(destination))
    try:
        os.link(temporary, destination)  # atomic, and fails if `destination` exists
    except FileExistsError:
        raise FileExistsError(f"{destination!r} exists already") from None
    except OSError:  # a file system without hard links
        if os.path.lexists(destination):
            raise FileExistsError(f"{destination!r} exists already") from None
        os.rename(temporary, destination)  # refuses an existing file on Windows; replaces it on POSIX
        fsync_directory(directory)
        return
    os.remove(temporary)
    fsync_directory(directory)


def _limits(limits: Limits | None) -> Limits:
    """`limits` for a conversion: every attribute is read, whatever its size (a converted file loses nothing)."""
    return dataclasses.replace(limits or default_limits(), max_attribute_bytes=None, max_attributes=None)


def _write(source: str, temporary: str, chunk_rows: int, progress: Progress | None, limits: Limits) -> None:
    writer = _latest_storage("convert")
    version = _schemas.file_schema_version(source)
    with open_arrays(source, limits=limits) as arrays:
        writer.check_writable(arrays)
        with _extras(source, arrays.header, version, limits) as extras:
            writer.write_arrays(arrays, extras, temporary, chunk_rows=chunk_rows, progress=progress)


def convert(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    progress: Progress | None = None,
    limits: Limits | None = None,
) -> None:
    """Write the HDF5 or TDMS file `source` (any schema version) to `destination` as an HDF5 file of the latest
    schema version (format 2.0), reading and writing `chunk_rows` rows of a source at a time. The result is the
    file `icoschema.read(source).to_hdf5(destination)` writes (for a file of schema version 1,
    `icoschema.migrate.convert_file`): the same values, conversions, sensors, MACs, ADC settings, metadata,
    quality, preprocessed tables, computations, steps, pictures, embedded files and preserved nodes; only the
    chunking of the datasets may differ.

    `progress(done, total)` is called after each piece with the rows written so far and in all (rows of the
    tables and qualities, entries of the computations' first axis); an exception it raises stops the conversion.

    The file is written under a temporary name in the directory of `destination`, synced to the disk, and
    renamed when it is complete: `destination` never holds a part of a file, also after a power loss. Raises
    `FileExistsError` if `destination` exists (also if it appears while converting), `ValueError` for a file the
    latest schema version can't hold (where `to_hdf5` would refuse it) or for a file that is neither HDF5 nor
    TDMS, and `icoschema.UnsafeFileError` (a `ValueError`) for an HDF5 file with a node whose values or target
    are outside the file (external storage, a virtual dataset, an external or soft link) or more nodes than
    `limits.max_nodes`: nothing of such a file is copied. Every attribute is copied, whatever
    `limits.max_attribute_bytes` says. Memory: see doc/converting.md."""
    source = os.fspath(source)
    destination = os.fspath(destination)
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    if os.path.lexists(destination):
        raise FileExistsError(f"{destination!r} exists already")
    directory = os.path.dirname(os.path.abspath(destination))
    os.makedirs(directory, exist_ok=True)
    temporary = _temporary_name(os.path.abspath(destination))
    try:
        _write(source, temporary, chunk_rows, progress, _limits(limits))
        _publish(temporary, destination)
    finally:
        if os.path.lexists(temporary):
            os.remove(temporary)


def compact(path: str | os.PathLike[str], *, chunk_rows: int = DEFAULT_CHUNK_ROWS, limits: Limits | None = None) -> None:
    """Rewrite the HDF5 file `path` of the latest schema version with `convert`, so the space that removed or
    replaced nodes (`remove_step`, `remove_computation`, `overwrite=True`, ...) still take is given back. The
    new file replaces `path` by a rename when it is complete; readers that have `path` open keep reading the old
    one. A file of an older schema version or a TDMS file is refused (`ValueError`): convert it to a new name
    instead, and so is a file `convert` refuses (`icoschema.UnsafeFileError`). Needs the space of a second copy
    while it runs. Like every write, it needs no other writer at work on the file; it keeps `path` open for
    reading until the new file has replaced it, so that (with HDF5's file locking) an in-place writer can't
    write to the old file in the meantime and have its write lost. The new file is synced to the disk before
    the rename, and the directory after it (except on Windows, see `fsync_directory`)."""
    path = os.fspath(path)
    with open(path, "rb") as file:
        head = file.read(8)
    if head != _schemas._HDF5_SIGNATURE or _schemas.file_schema_version(path) != _schemas.LATEST:
        raise ValueError(f"{path!r} is not an HDF5 file of schema version {_schemas.LATEST}: convert it instead")
    limits = _limits(limits)
    temporary = _temporary_name(os.path.abspath(path))
    try:
        guard = open_hdf5(path, "r", limits)  # held until the replace: no writer can change the old file meanwhile
        try:
            _write(path, temporary, chunk_rows, None, limits)
            fsync_file(temporary)
            if os.name == "nt":  # Windows can't replace a file that is open
                guard.close()
            os.replace(temporary, path)
        finally:
            guard.close()
        fsync_directory(os.path.dirname(os.path.abspath(path)))
    finally:
        if os.path.lexists(temporary):
            os.remove(temporary)
