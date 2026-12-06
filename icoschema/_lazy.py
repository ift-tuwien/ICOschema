"""Header-only reads and lazy numpy access to a file of any schema version, as the latest one
(`icoschema.read_header`, `icoschema.open_arrays`).

Version-neutral, like `_read.py`: a file of the latest schema version is read by that version's
`read_header`/`open_arrays`; an older one by its own version's, and its header migrated by `icoschema.migrate`
(for v1 -> v2: every channel's conversion becomes a `LinearConversion` by the rules of `migrate.v1_to_v2`). The
values are never changed by a migration, so an older file's arrays are read as they are. When a schema version
becomes the latest, add the migrations from its predecessor to `_HEADER_MIGRATIONS` and `_ARRAY_MIGRATIONS`.
See doc/lazy-access.md.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from . import _schemas, migrate
from ._safety import Limits

if TYPE_CHECKING:
    # For the annotations only; moves with `LATEST` in `_schemas.py` (like the import in `_read.py`).
    from .v2 import ArrayFile, FileHeader


def _v1_header_as_v2(path: str, limits: Limits | None) -> FileHeader:
    from . import v1

    return migrate.header_v1_to_v2(v1.read_header(path, limits=limits))


def _v1_arrays_as_v2(path: str, limits: Limits | None) -> ArrayFile:
    from . import v1

    arrays = v1.open_arrays(path, limits=limits)
    try:
        return migrate.arrays_v1_as_v2(arrays)
    except BaseException:
        arrays.close()
        raise


# (schema version of the file, latest schema version) -> reads the file as the latest
_HEADER_MIGRATIONS: dict[tuple[int, int], Callable[[str, Limits | None], Any]] = {
    (1, 2): _v1_header_as_v2,
}
_ARRAY_MIGRATIONS: dict[tuple[int, int], Callable[[str, Limits | None], Any]] = {
    (1, 2): _v1_arrays_as_v2,
}


def _dispatch(
    path: str, name: str, migrations: dict[tuple[int, int], Callable[[str, Limits | None], Any]], limits: Limits | None
) -> Any:
    version = _schemas.file_schema_version(path)
    if version == _schemas.LATEST:
        return getattr(_schemas.schema(version), name)(path, limits=limits)
    try:
        migration = migrations[(version, _schemas.LATEST)]
    except KeyError:
        raise ValueError(
            f"No migration from schema version {version} to {_schemas.LATEST}; use icoschema.v{version}.{name}"
        ) from None
    return migration(path, limits)


def read_header(path: str | os.PathLike[str], *, limits: Limits | None = None) -> FileHeader:
    """The header of the HDF5 or TDMS file at `path` (any schema version) as the latest schema version's
    `FileHeader`: sources, channels, sensors, conversions, ADC settings, start times, MACs, computations, steps,
    pictures, files, preserved nodes, without reading the samples. A file of an older schema version gets the
    conversions `icoschema.read` would give it. To keep a file's own version, use that version's
    `read_header` (`icoschema.v1.read_header`, ...).

    Raises `icoschema.UnsafeFileError` (a `ValueError`) for an HDF5 file with a node whose values or target are
    outside the file (external storage, a virtual dataset, an external or soft link) or with more nodes or deeper
    nesting than `limits` allow. An attribute larger than `limits.max_attribute_bytes` is not read (the field it
    would give is `None`; see `FileHeader.skipped_attributes`). `limits` defaults to `icoschema.Limits()`."""
    return _dispatch(os.fspath(path), "read_header", _HEADER_MIGRATIONS, limits)


def open_arrays(path: str | os.PathLike[str], *, limits: Limits | None = None) -> ArrayFile:
    """The HDF5 or TDMS file at `path` (any schema version) open for slice reads, as the latest schema
    version's `ArrayFile` (its `header` is what `read_header` gives). Use it as a context manager:

        with icoschema.open_arrays(path) as arrays:
            source = arrays.only_source()
            for start, stop in source.chunks(1_000_000):
                values = source.channel(1, start, stop)

    Refuses a file, and reads its header within `limits`, as `read_header` does.
    """
    return _dispatch(os.fspath(path), "open_arrays", _ARRAY_MIGRATIONS, limits)
