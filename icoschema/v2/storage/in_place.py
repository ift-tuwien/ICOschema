"""Add computations, steps and preprocessed tables to a file on disk, in place, without loading the rest of it.

`DatasetBundle.to_hdf5` rewrites the whole file from a bundle that holds every sample as a Python object; these
functions open the file, write one node from numpy arrays, and close it. They write the layout of `hdf5.py`
(format 2.0): what they write reads back with `DatasetBundle.from_hdf5`, `icoschema.read`, `read_header` and
`open_arrays` exactly as if `to_hdf5` had written it. They need a file of schema version 2 (a file of schema
version 1 is refused: convert it with `icoschema.migrate.convert_file`).

**Crash safety.** A node is built under `/.icoschema_staging/` and moved to its place (an HDF5 link operation)
only when it is complete, attributes included; an exception while it is built removes it, so the file is as it
was. A step is checked against the computations in the file, so a caller writes its computations first and its
step last: the file never has a step whose outputs are missing (the readers would leave such a step out anyway).
A process killed while writing leaves at most the staging group, which the readers ignore and the next in-place
write removes. (HDF5 has no journal: a kill while the library itself is writing its metadata can still damage
a file. The space of a removed or abandoned node is not given back to the file system; `h5repack` does.)

**One writer at a time.** These functions open the file in h5py's append mode, with HDF5's file locking (on by
default): while one of them writes, another process can neither read nor write the file (opening it raises
`icoschema.FileBusyError`, "unable to lock file"), and while a reader has it open (`open_arrays`,
`h5py.File(path, "r")`), a write raises `FileBusyError` instead of changing it under the reader. `FileBusyError`
is an `OSError` that only the file locking raises, so "busy, try again later" differs from a real I/O error (no
such file, no permission, a full disk: the plain `OSError`s). Nothing waits or retries: an application that reads and
writes the same file from several threads or processes serialises the writes (one job per file) and closes its
readers before it writes. On a file system without locks (some network shares, or with
`HDF5_USE_FILE_LOCKING=FALSE`) nothing stops a second writer: do not let two run.

This module is an internal implementation detail; use the functions via `icoschema.v2` (or `icoschema`).
"""

from __future__ import annotations

import dataclasses
import math
import os
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Literal

import h5py
import numpy as np
import numpy.typing as npt

from icoschema._durable import fsync_file

from ..model.dataset_bundle import check_step
from ..schema.generated.dataset import ComputationStep, SamplingFrequencySource
from .attachments import _open
from .hdf5 import (
    _CHANNEL_SLOTS,
    _COMPRESSION,
    _COMPUTATIONS_GROUP,
    _DEFAULT_SOURCE_NAME,
    _PREPROCESSED_TABLE,
    _SOURCE_NAME_ATTR,
    _SOURCES_GROUP,
    _STEPS_GROUP,
    STAGING_GROUP,
    FormatSpec,
    _decode,
    _file_format,
    _has_sources_layout,
    _read_step,
    _write_derived_attrs,
    _write_step_attrs,
)
from .lazy import ArraySource, _hdf5_scan, hdf5_sources

_NUMERIC_KINDS = "biuf"
"""The dtypes a computation can have: a `DerivedDataset` holds its values as floats, so the reader can read
booleans, integers and floats only."""

_CHUNK_BYTES = 1 << 20
"""About the size of a chunk of a dataset written in pieces (`append_computation_chunks`)."""

_BLOCK_ROWS = 1 << 20
"""Rows of a preprocessed table put together in memory at a time."""


# ── opening, staging ─────────────────────────────────────────────────────────


@contextmanager
def _writable(path: str | os.PathLike[str], need: str) -> Iterator[tuple[h5py.File, FormatSpec]]:
    """The file at `path`, open for writing, and its format; `need` names the part of the format the write
    needs (`steps`, `preprocessed`), or is empty. Removes what a killed write left in the staging group."""
    path = os.fspath(path)
    with _open(path, "a") as f:
        spec = _file_format(f, path)
        if need and not getattr(spec, need):
            raise ValueError(f"format {spec.version!r} of {path!r} has no place for {need}")
        if STAGING_GROUP in f:
            del f[STAGING_GROUP]  # only a killed writer leaves it, and no other writer can be at work now
        yield f, spec
    fsync_file(path)  # closed: what HDF5 wrote is on the disk when the function returns


@contextmanager
def _staged(f: h5py.File) -> Iterator[str]:
    """A free path in the staging group to build a node at; the staging group is removed afterwards, whatever
    happens (a node that was moved to its place is not in it any more)."""
    group = f.require_group(STAGING_GROUP)
    f.flush()  # on disk the file is now the old one plus the staging group, whatever a kill leaves of the rest
    try:
        yield f"{group.name}/{uuid.uuid4().hex}"
    finally:
        if STAGING_GROUP in f:
            del f[STAGING_GROUP]


def _source_names(f: h5py.File, spec: FormatSpec) -> list[str]:
    if _has_sources_layout(f, spec):
        return [_decode(name) for name in np.atleast_1d(f.attrs["sources"])]
    table = f.get(_decode(f.attrs["primary_table"]))
    if table is not None and _SOURCE_NAME_ATTR in table.attrs:
        return [_decode(table.attrs[_SOURCE_NAME_ATTR])]
    return [_DEFAULT_SOURCE_NAME]


def _text(name: str, value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a str (opaque text, e.g. JSON), got {type(value).__name__}")
    return value


def _required_text(name: str, value: object) -> str:
    text = _text(name, value)
    if text is None:
        raise TypeError(f"{name} is required")
    return text


# ── computations ─────────────────────────────────────────────────────────────


def check_computation_key(key: str) -> str:
    """`key` if it can be the key of a computation: a path below `/computations/` whose segments are each a
    single HDF5 path segment (non-empty, not starting with "."), e.g. "wavelet/channel1/details"."""
    if not isinstance(key, str) or not key or any(not part or part.startswith(".") for part in key.split("/")):
        raise ValueError(
            f"computation key {key!r} must be '/'-separated names, each non-empty and not starting with '.'"
        )
    return key


def _computation_place(f: h5py.File, key: str, overwrite: bool) -> None:
    """Raises unless `key` can be (re)written in `f`: no computation of that key unless `overwrite`, and none of
    its parents a computation or its place a group of others."""
    check_computation_key(key)
    parts = key.split("/")
    prefixes = ["/".join(parts[:depth]) for depth in range(1, len(parts))]
    above = [prefix for prefix in prefixes if isinstance(f.get(f"{_COMPUTATIONS_GROUP}/{prefix}"), h5py.Dataset)]
    if above:
        raise ValueError(f"computation key {key!r} is below the computation {above[0]!r}")
    existing = f.get(f"{_COMPUTATIONS_GROUP}/{key}")
    is_group = isinstance(existing, h5py.Group)
    if is_group:
        raise ValueError(f"computation key {key!r} is a group of other computations")
    if existing is not None and not overwrite:
        raise ValueError(f"computation {key!r} already exists (pass overwrite=True to replace it)")


def _check_values(dtype: np.dtype, shape: tuple[int, ...], key: str) -> None:
    if dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(f"computation {key!r} has dtype {dtype}: only booleans, integers and floats can be read back")
    if len(shape) == 0 or math.prod(shape) == 0:
        raise ValueError(f"computation {key!r} has shape {shape}: it needs at least one axis and one value")


def _derived_attrs(
    f: h5py.File,
    spec: FormatSpec,
    *,
    source: str | None,
    unit: str | None,
    produced_by: str | None,
    produced_at: str | None,
    params: str | None,
    description: str | None,
) -> dict[str, str | None]:
    if source is not None and source not in _source_names(f, spec):
        raise KeyError(f"no such source: {source!r} (the file has {_source_names(f, spec)})")
    attrs = {
        "unit": unit,
        "produced_by": produced_by,
        "produced_at": produced_at,
        "params": params,
        "description": description,
        "source": source,
    }
    return {name: _text(name, value) for name, value in attrs.items()}


def _place(f: h5py.File, staged: str, target: str) -> None:
    """Move the node at `staged` to `target`, replacing what is there, creating the groups above it. What is
    replaced is moved into the staging group first (and removed with it), not deleted: until the new node is in
    place, the old one is still in the file, and an exception while the new one is moved puts the old one back
    (a process killed in between leaves the old node in the staging group, whose next cleaning removes it)."""
    replaced = f"{staged}.replaced"
    if target in f:
        f.move(target, replaced)
    try:
        parent = target.rpartition("/")[0]
        if parent:
            f.require_group(parent)
        f.move(staged, target)
    except BaseException:
        if replaced in f and target not in f:
            f.move(replaced, target)
        raise
    f.flush()


def append_computation(
    path: str | os.PathLike[str],
    key: str,
    values: np.ndarray,
    *,
    unit: str | None = None,
    produced_by: str | None = None,
    produced_at: str | None = None,
    params: str | None = None,
    description: str | None = None,
    source: str | None = None,
    overwrite: bool = False,
) -> None:
    """Write `values` (a numpy array of any shape, of booleans, integers or floats) as the computation `key`
    (`/computations/<key>`) of the file at `path`, in place, compressed, with the attributes `to_hdf5` gives a
    `DerivedDataset` (`unit`, `produced_by`, `produced_at`, `params`: opaque text such as JSON, `description`),
    and `source` (the name of the source it belongs to, if one). The array is written as it is, never turned
    into Python objects.

    Raises `ValueError` for a key that isn't '/'-separated names (see `check_computation_key`), for a
    computation that exists already (unless `overwrite`), for an unknown `source`, for a dtype the reader can't
    read back, or for an array without values (the reader can't read those either). Write the computations of a
    step before the step (`append_step`)."""
    array = np.asarray(values)
    _check_values(array.dtype, array.shape, key)
    with _writable(path, "") as (f, spec):
        _computation_place(f, key, overwrite)
        attrs = _derived_attrs(
            f,
            spec,
            source=source,
            unit=unit,
            produced_by=produced_by,
            produced_at=produced_at,
            params=params,
            description=description,
        )
        with _staged(f) as staged:
            ds = f.create_dataset(staged, data=array, **(_COMPRESSION if array.size > 1 else {}))
            _write_derived_attrs(ds, attrs)
            _place(f, staged, f"{_COMPUTATIONS_GROUP}/{key}")


def append_computation_chunks(
    path: str | os.PathLike[str],
    key: str,
    chunks: Iterable[np.ndarray],
    *,
    shape: tuple[int, ...] | None = None,
    dtype: npt.DTypeLike = None,
    unit: str | None = None,
    produced_by: str | None = None,
    produced_at: str | None = None,
    params: str | None = None,
    description: str | None = None,
    source: str | None = None,
    overwrite: bool = False,
) -> tuple[int, ...]:
    """`append_computation` for an array that comes in pieces along its first axis (the frames of an STFT,
    say): each of `chunks` is an array of one or more rows of the same trailing shape (a single frame `x` is
    `x[np.newaxis]`), written as it comes, so only one piece is in memory at a time. Returns the shape written.

    `shape`, if given, is the shape of the whole array: the pieces must fill it exactly. Without it the dataset
    grows with every piece. `dtype` is the dtype stored (default: that of the first piece; every piece is cast
    to it). The computation appears in the file only when the last piece is written; if the iterator raises,
    or the pieces don't fit, nothing of it stays. Raises like `append_computation`, and `ValueError` for no
    pieces at all."""
    pieces = iter(chunks)
    with _writable(path, "") as (f, spec):
        _computation_place(f, key, overwrite)
        attrs = _derived_attrs(
            f,
            spec,
            source=source,
            unit=unit,
            produced_by=produced_by,
            produced_at=produced_at,
            params=params,
            description=description,
        )
        with _staged(f) as staged:
            first = next(pieces, None)
            if first is None:
                raise ValueError(f"computation {key!r}: no pieces to write")
            first = np.asarray(first, dtype=dtype)
            if first.ndim == 0:
                raise ValueError(f"computation {key!r}: a piece needs an axis of rows (got a scalar)")
            stored = first.dtype
            rest = tuple(first.shape[1:])
            if shape is not None:
                shape = tuple(int(n) for n in shape)
                if shape[1:] != rest:
                    raise ValueError(f"computation {key!r}: a piece of shape {first.shape} doesn't fit {shape}")
            _check_values(stored, shape if shape is not None else (1, *rest), key)
            row_bytes = max(1, math.prod(rest) * stored.itemsize)
            chunk_rows = max(1, _CHUNK_BYTES // row_bytes)
            if shape is not None:
                chunk_rows = min(chunk_rows, shape[0])
            ds = f.create_dataset(
                staged,
                shape=shape if shape is not None else (0, *rest),
                maxshape=shape if shape is not None else (None, *rest),
                dtype=stored,
                chunks=(chunk_rows, *rest),
                **_COMPRESSION,
            )
            rows = 0
            for piece in _with_first(first, pieces):
                piece = np.asarray(piece, dtype=stored)
                if piece.ndim != len(rest) + 1 or tuple(piece.shape[1:]) != rest:
                    raise ValueError(f"computation {key!r}: a piece of shape {piece.shape} doesn't fit (n, *{rest})")
                end = rows + piece.shape[0]
                if shape is None:
                    ds.resize(end, axis=0)
                elif end > shape[0]:
                    raise ValueError(f"computation {key!r}: the pieces have more than the {shape[0]} rows of {shape}")
                ds[rows:end] = piece
                rows = end
            if shape is not None and rows != shape[0]:
                raise ValueError(f"computation {key!r}: the pieces have {rows} rows, the shape {shape} needs {shape[0]}")
            _check_values(stored, ds.shape, key)
            _write_derived_attrs(ds, attrs)
            written = tuple(ds.shape)
            _place(f, staged, f"{_COMPUTATIONS_GROUP}/{key}")
    return written


def _with_first(first: np.ndarray, rest: Iterator[np.ndarray]) -> Iterator[np.ndarray]:
    yield first
    yield from rest


def _steps_listing(f: h5py.File, key: str) -> list[str]:
    group = f.get(_STEPS_GROUP)
    if not isinstance(group, h5py.Group):
        return []
    found = []
    for node, step_group in group.items():
        outputs = step_group.attrs.get("output_keys") if isinstance(step_group, h5py.Group) else None
        if outputs is not None and key in [_decode(value) for value in np.atleast_1d(outputs)]:
            found.append(node)
    return found


def _remove_computation(f: h5py.File, key: str) -> None:
    del f[f"{_COMPUTATIONS_GROUP}/{key}"]
    # groups left empty would be kept as unknown nodes by the reader: remove them, up to /computations/
    parts = key.split("/")[:-1]
    while parts:
        group_path = f"{_COMPUTATIONS_GROUP}/{'/'.join(parts)}"
        if len(f[group_path]) or f[group_path].attrs.keys():
            break
        del f[group_path]
        parts.pop()


def remove_computation(path: str | os.PathLike[str], key: str) -> None:
    """Remove the computation `key` from the file at `path`. Raises `KeyError` if there is none, and
    `ValueError` if a step lists it in its `output_keys` (remove that step with `remove_step`, which removes its
    computations too)."""
    with _writable(path, "") as (f, _spec):
        check_computation_key(key)
        if not isinstance(f.get(f"{_COMPUTATIONS_GROUP}/{key}"), h5py.Dataset):
            raise KeyError(key)
        steps = _steps_listing(f, key)
        if steps:
            raise ValueError(f"computation {key!r} is an output of step(s) {steps}: remove them with remove_step")
        _remove_computation(f, key)


# ── steps ────────────────────────────────────────────────────────────────────


def _stored_steps(f: h5py.File) -> dict[str, ComputationStep]:
    """The steps of the file that can be read, by node (a malformed one is left to the readers to report)."""
    group = f.get(_STEPS_GROUP)
    steps: dict[str, ComputationStep] = {}
    if isinstance(group, h5py.Group):
        for node, step_group in group.items():
            step = _readable_step(step_group, node)
            if step is not None:
                steps[node] = step
    return steps


def _readable_step(step_group: object, node: str) -> ComputationStep | None:
    if not isinstance(step_group, h5py.Group):
        return None
    try:
        return _read_step(step_group, node)
    except (KeyError, TypeError, ValueError):  # malformed: the readers leave it out and report it
        return None


def append_step(
    path: str | os.PathLike[str],
    step: ComputationStep,
    *,
    step_index: int | None = None,
    overwrite: bool = False,
) -> ComputationStep:
    """Write `step` as `/steps/<node>` of the file at `path`, in place, and return it as written. Its
    `step_index` is `step_index`, or by default the next free one (one more than the largest in the file; the
    readers number the steps 0, 1, 2, ... in that order); `step.step_index` is not used (as in
    `DatasetBundle.with_step`). Replacing a step (`overwrite=True`) keeps its place unless `step_index` is given.

    Raises `ValueError` if the step doesn't pass the checks of `DatasetBundle.to_hdf5`: a node that isn't a
    single path segment or names a source or a preprocessed table, an `output_keys` entry that isn't a
    computation in the file (write the computations first), a `source_node` "preprocessed:<source>" of an unknown
    source; or if there is a step of that name already (unless `overwrite`)."""
    node = str(step.node)
    with _writable(path, "steps") as (f, spec):
        stored = _stored_steps(f)
        computations = f.get(_COMPUTATIONS_GROUP)
        keys = {
            str(key)
            for key in step.output_keys
            if isinstance(computations, h5py.Group) and isinstance(computations.get(str(key)), h5py.Dataset)
        }
        check_step(step, keys, set(_source_names(f, spec)))
        target = f"{_STEPS_GROUP}/{node}"
        if target in f and not overwrite:
            raise ValueError(f"step {node!r} already exists (pass overwrite=True to replace it)")
        if step_index is None:
            if node in stored:
                step_index = stored[node].step_index
            else:
                step_index = max((other.step_index for other in stored.values()), default=-1) + 1
        written = dataclasses.replace(step, step_index=int(step_index))
        with _staged(f) as staged:
            _write_step_attrs(f.create_group(staged), written)
            _place(f, staged, target)
    return written


def remove_step(path: str | os.PathLike[str], node: str, *, remove_outputs: bool = True) -> None:
    """Remove the step `node` from the file at `path`, and (by default) the computations it lists in
    `output_keys` that no other step lists, as `DatasetBundle.without_steps` does. The step goes first, so the
    file never has a step without its outputs. Raises `KeyError` if there is no such step."""
    with _writable(path, "") as (f, _spec):
        target = f"{_STEPS_GROUP}/{node}"
        if "/" in node or not isinstance(f.get(target), h5py.Group):
            raise KeyError(node)
        outputs = f[target].attrs.get("output_keys")
        keys = [_decode(value) for value in np.atleast_1d(outputs)] if outputs is not None else []
        del f[target]
        if not remove_outputs:
            return
        for key in keys:
            if isinstance(f.get(f"{_COMPUTATIONS_GROUP}/{key}"), h5py.Dataset) and not _steps_listing(f, key):
                _remove_computation(f, key)


# ── preprocessed tables ──────────────────────────────────────────────────────


def _preprocessed_attrs(
    channel_sampling_frequency: float, sampling_frequency_source: str, fill_method: str, producer: str
) -> dict[str, object]:
    if not (math.isfinite(channel_sampling_frequency) and channel_sampling_frequency > 0):
        raise ValueError(
            f"preprocessed channel_sampling_frequency must be positive and finite, got {channel_sampling_frequency}"
        )
    return {
        "channel_sampling_frequency": float(channel_sampling_frequency),
        "sampling_frequency_source": str(SamplingFrequencySource(sampling_frequency_source)).encode().decode(),
        "fill_method": _required_text("fill_method", fill_method),
        "producer": _required_text("producer", producer),
    }


@contextmanager
def _preprocessed_place(
    path: str | os.PathLike[str], source: str | None, overwrite: bool
) -> Iterator[tuple[h5py.File, ArraySource, str, str]]:
    """The file open for writing, the source the table is for (by default the only one), the path of its table
    and the name of the tables; raises if the source has one already, unless `overwrite`."""
    with _writable(path, "preprocessed") as (f, spec):
        sources = hdf5_sources(_hdf5_scan(f, os.fspath(path)))
        if source is None:
            if len(sources) != 1:
                raise ValueError(f"the file has {len(sources)} sources ({list(sources)}); say which one the table is for")
            source = next(iter(sources))
        if source not in sources:
            raise KeyError(f"no such source: {source!r}")
        table_name = _decode(f.attrs["preprocessed_table"]) if "preprocessed_table" in f.attrs else _PREPROCESSED_TABLE
        parent = f"{_SOURCES_GROUP}/{source}" if _has_sources_layout(f, spec) else ""
        target = f"{parent}/{table_name}" if parent else table_name
        if target in f and not overwrite:
            raise ValueError(f"source {source!r} has a preprocessed table already (pass overwrite=True to replace it)")
        yield f, sources[source], target, table_name


def _place_table(f: h5py.File, target: str, table_name: str, attrs: dict[str, object], write: Callable[[str], None]) -> None:
    """Build the table with `write(staged_path)` in the staging group, give it `attrs`, move it to `target`, and
    only then declare it (a file that declares a table it doesn't have can't be read)."""
    with _staged(f) as staged:
        write(staged)
        for name, value in attrs.items():
            f[staged].attrs[name] = value
        _place(f, staged, f"/{target}")
        f.attrs["preprocessed_table"] = table_name


def append_preprocessed(
    path: str | os.PathLike[str],
    *,
    timestamp: np.ndarray,
    channels: Mapping[str, np.ndarray],
    channel_sampling_frequency: float,
    sampling_frequency_source: str,
    fill_method: str,
    producer: str,
    source: str | None = None,
    overwrite: bool = False,
    grid: Literal["counter", "rows"] = "counter",
) -> None:
    """Write the preprocessed table of `source` (default: the only source) to the file at `path`, in place:
    `timestamp` (microseconds, stored as `<u8`) and `channels` (by slot, `{"channel1": ..., ...}`, stored as
    `<f4`), one value per position of the source's gap-free grid, with the attributes of a
    `PreprocessedRecording`. The arrays are written in blocks of rows, never turned into Python objects.

    Raises `ValueError` if the table doesn't fit its source as `DatasetBundle.with_preprocessed` checks it (one
    row per grid position, the source's channels and no others, a positive finite `channel_sampling_frequency`),
    for a `sampling_frequency_source` that isn't one of `SamplingFrequencySource`, for an unknown source or a
    file with several and none named, or if the source has a table already (unless `overwrite`: the steps that
    were computed from the old table are not touched). `grid` says what a position is, see `_grid_length`. See
    `append_preprocessed_chunks` to write it in pieces."""
    columns = {"timestamp": np.asarray(timestamp)}
    for slot, values in channels.items():
        if slot not in _CHANNEL_SLOTS:
            raise ValueError(f"unknown channel {slot!r}; channels are {list(_CHANNEL_SLOTS)}")
        columns[slot] = np.asarray(values)
    attrs = _preprocessed_attrs(channel_sampling_frequency, sampling_frequency_source, fill_method, producer)
    with _preprocessed_place(path, source, overwrite) as (f, array_source, target, table_name):
        _check_table(columns, list(array_source.channels), _grid_length(array_source, grid))
        _place_table(f, target, table_name, attrs, lambda staged: _write_table(f, staged, columns))


def append_preprocessed_chunks(
    path: str | os.PathLike[str],
    chunks: Iterable[Mapping[str, np.ndarray]],
    *,
    channel_sampling_frequency: float,
    sampling_frequency_source: str,
    fill_method: str,
    producer: str,
    source: str | None = None,
    overwrite: bool = False,
    grid: Literal["counter", "rows"] = "counter",
) -> int:
    """`append_preprocessed` from pieces of rows: each item of `chunks` is a mapping with the columns of some
    rows, `{"timestamp": ..., "channel1": ..., ...}` (the source's channels, no others, all of one length), in
    order. Only one piece is in memory at a time (and the counter of the source is read in blocks to find its grid
    length first). Returns the number of rows written, the grid length.

    Raises `ValueError` as `append_preprocessed` does, for a piece with other columns or of unequal lengths, and
    when the pieces have more or fewer rows than the grid; then nothing is written (the table is built in the
    staging group and moved to its place only when complete). An exception the iterator raises leaves the file
    as it was too."""
    attrs = _preprocessed_attrs(channel_sampling_frequency, sampling_frequency_source, fill_method, producer)
    with _preprocessed_place(path, source, overwrite) as (f, array_source, target, table_name):
        raw = list(array_source.channels)
        grid_length = _grid_length(array_source, grid)
        if grid_length == 0:
            raise ValueError("the source has no rows to preprocess")
        _place_table(f, target, table_name, attrs, lambda staged: _write_chunks(f, staged, chunks, raw, grid_length))
    return grid_length


def _grid_length(array_source: ArraySource, grid: str) -> int:
    """The rows a preprocessed table must have. `grid="counter"`: one per position of the gap-free grid the packet
    counter gives (`ArraySource.grid_length()`; raises `ValueError` when the counter is not consistent). `grid="rows"`:
    one per row, every row being the next sample and nothing standing for a lost packet; for a recording whose counter
    cannot be trusted, which the counter mode refuses. Such a table is read with `open_arrays` and `read_header`;
    `ArraySource.sample_index` and `filled_mask` still follow the counter."""
    if grid == "rows":
        return int(array_source.row_count)
    if grid == "counter":
        return array_source.grid_length()
    raise ValueError(f"grid must be 'counter' or 'rows', not {grid!r}")


def _write_chunks(
    f: h5py.File, name: str, chunks: Iterable[Mapping[str, np.ndarray]], raw_channels: list[str], grid_length: int
) -> None:
    dtype = np.dtype([("timestamp", "<u8")] + [(slot, "<f4") for slot in raw_channels])
    ds = f.create_dataset(name, shape=(grid_length,), dtype=dtype, **(_COMPRESSION if grid_length > 1 else {}))
    written = 0
    expected = ["timestamp", *raw_channels]
    for chunk in chunks:
        columns = {str(column): np.asarray(values) for column, values in chunk.items()}
        unknown = sorted(set(columns) - {"timestamp", *_CHANNEL_SLOTS})
        if unknown:
            raise ValueError(f"unknown column(s) {unknown}; columns are {['timestamp', *_CHANNEL_SLOTS]}")
        if sorted(columns) != sorted(expected):
            raise ValueError(f"preprocessed table has columns {sorted(columns)}, but the recording needs {expected}")
        rows = len(columns["timestamp"])
        if not rows and not any(np.size(values) for values in columns.values()):
            continue  # an empty piece
        if written + rows > grid_length:
            raise ValueError(
                f"preprocessed pieces have more than {grid_length} rows, the length of the recording's gap-free grid"
            )
        _check_table(columns, raw_channels, rows)
        block = np.empty(rows, dtype=dtype)
        for column in expected:
            block[column] = columns[column]
        ds[written : written + rows] = block
        written += rows
    if written != grid_length:
        raise ValueError(
            f"preprocessed pieces have {written} rows, but the recording's gap-free grid has {grid_length}"
        )


def remove_preprocessed(path: str | os.PathLike[str], source: str | None = None) -> None:
    """Remove the preprocessed table of `source` (default: the only source) from the file at `path`. Steps that
    were computed from it are not touched (as when it is replaced). Raises `KeyError` if the source is unknown or has no table,
    `ValueError` for a file with several sources and none named."""
    with _writable(path, "") as (f, spec):
        names = _source_names(f, spec)
        if source is None:
            if len(names) != 1:
                raise ValueError(f"the file has {len(names)} sources ({names}); say which one")
            source = names[0]
        if source not in names:
            raise KeyError(f"no such source: {source!r}")
        if "preprocessed_table" not in f.attrs:
            raise KeyError(f"source {source!r} has no preprocessed table")
        table_name = _decode(f.attrs["preprocessed_table"])
        multiple = _has_sources_layout(f, spec)
        target = f"{_SOURCES_GROUP}/{source}/{table_name}" if multiple else table_name
        if not isinstance(f.get(target), h5py.Dataset):
            raise KeyError(f"source {source!r} has no preprocessed table")
        others = [
            name for name in names if name != source and multiple and isinstance(f.get(f"{_SOURCES_GROUP}/{name}/{table_name}"), h5py.Dataset)
        ]
        if not others:
            # undeclared first: a kill in between leaves an unknown node (kept by the readers), not a file that
            # declares a table it doesn't have (which can't be read)
            del f.attrs["preprocessed_table"]
            f.flush()
        del f[target]
        f.flush()


def _check_table(columns: dict[str, np.ndarray], raw_channels: list[str], grid_length: int) -> None:
    channels = [slot for slot in _CHANNEL_SLOTS if slot in columns]
    if channels != raw_channels:
        raise ValueError(f"preprocessed table has channels {channels}, but the recording has {raw_channels}")
    for name, values in columns.items():
        if values.ndim != 1:
            raise ValueError(f"preprocessed {name} must be one-dimensional, got shape {values.shape}")
        if values.dtype.kind not in _NUMERIC_KINDS:
            raise ValueError(f"preprocessed {name} has dtype {values.dtype}: it needs numbers")
        if name == "timestamp" and len(values) and values.dtype.kind in "if" and values.min() < 0:
            raise ValueError("preprocessed timestamps can't be negative (they are stored as <u8)")
        if len(values) != grid_length:
            raise ValueError(
                f"preprocessed {name} has {len(values)} rows, but the recording's gap-free grid has {grid_length}"
            )
    if grid_length == 0:
        raise ValueError("the source has no rows to preprocess")


def _write_table(f: h5py.File, name: str, columns: dict[str, np.ndarray]) -> None:
    dtype = np.dtype([("timestamp", "<u8")] + [(slot, "<f4") for slot in _CHANNEL_SLOTS if slot in columns])
    rows = len(columns["timestamp"])
    options = _COMPRESSION if rows > 1 else {}
    ds = f.create_dataset(name, shape=(rows,), dtype=dtype, **options)
    for start in range(0, rows, _BLOCK_ROWS):
        stop = min(rows, start + _BLOCK_ROWS)
        block = np.empty(stop - start, dtype=dtype)
        for column in dtype.names or ():
            block[column] = columns[column][start:stop]
        ds[start:stop] = block
