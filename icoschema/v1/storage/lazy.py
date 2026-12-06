"""Header-only reads and lazy numpy access to the files of schema version 1 (HDF5 formats 1.0 to 1.4 and the
unversioned "legacy" one, and TDMS).

`read_header(path)` gives a `FileHeader`: everything a file holds except its samples. It reads attributes, the
small `sensors` tables, the shapes of datasets and the TDMS index; never a primary table, a preprocessed table or
a computation. (For a TDMS file the `signalQuality` channels are read: which one is a source's quality can depend
on their values, see `tdms.py`. They are small.)

`open_arrays(path)` gives an `ArrayFile` (a context manager that keeps the file open): per source an
`ArraySource` with slice reads (`start`, `stop`) of `timestamp`, `counter`, `channel1`..`channel3`, `quality` and
the preprocessed table, as numpy arrays, and the sample grid (`sample_index`, `filled_mask`, ...) computed in
chunks, so a caller can stream a recording of any length with memory in proportion to the slice it asks for. The
computations are `ArrayDataset`s, read by slices of their first axis.

What is read follows the layout of `hdf5.py`/`tdms.py` and makes the same checks as the full readers (a file
they refuse, this refuses). The values are those the full readers give: HDF5 columns as stored (`timestamp`
`<u8`, `counter` `u1`, channels `<f4`), TDMS channels as `float64` and TDMS timestamps computed from the rate as
`round(i * 1e6 / fs)`, quality as `float64`.

Schema version 1 doesn't model pictures, embedded files or anything else a file has besides the recording, the
preprocessed tables, the computations and the steps; the header lists them anyway (`icoschema.migrate` brings
them along to schema version 2).

This module is an internal implementation detail: use `icoschema.v1.read_header` / `icoschema.v1.open_arrays`.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable, Iterator, Mapping
from types import SimpleNamespace, TracebackType
from typing import Any, Literal, Self

import h5py
import numpy as np

from icoschema._safety import (
    AttributeReader,
    CappedAttributes,
    Limits,
    default_limits,
    open_hdf5,
)
from icoschema._version import software_id

from ..model.header import (
    ChannelHeader,
    ConversionHeader,
    DatasetHeader,
    EmbeddedFileHeader,
    FileHeader,
    FrequencySource,
    PictureHeader,
    PreprocessedHeader,
    ProvenanceHeader,
    QualityHeader,
    SensorHeader,
    SourceHeader,
    StepHeader,
    json_safe,
    legacy_tdms_section,
)
from ..model.source import _lost_packets
from ..schema.generated.dataset import ComputationStep, LinearConversion
from . import tdms as tdms_storage
from .hdf5 import (
    _CHANNEL_SLOTS,
    _COMPUTATIONS_GROUP,
    _DEFAULT_SOURCE_NAME,
    _LEGACY_PRIMARY_TABLE,
    _NON_CHANNEL_COLUMNS,
    _PREPROCESSED_ATTRS,
    _PREPROCESSED_TABLE,
    _QUALITY_DATASET,
    _SOURCE_NAME_ATTR,
    _SOURCES_GROUP,
    _STEPS_GROUP,
    LEGACY_VERSION,
    FormatSpec,
    _decode,
    _file_format,
    _has_sources_layout,
    _load_channel_metadata,
    _optional_float,
    _optional_int,
    _optional_str,
    _read_provenance,
    _read_step,
    _sensor_from_range,
)

# Where the data acquisition and schema version 2 keep pictures and embedded files; schema version 1 doesn't
# read them, the header lists them.
PICTURES_GROUP = "pictures"
FILES_GROUP = "files"
LEGACY_FILES_GROUP = "embedded_files"
DEFAULT_MIME = "application/octet-stream"

_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_TDMS_SIGNATURE = b"TDSm"
_SCHEMA_VERSION = 1
_TDMS_SCHEMA_VERSION = 1  # a TDMS file without a format version counts as schema version 1 (see _schemas.py)

SCAN_ROWS = 1 << 16
"""Rows of the packet counter read at a time when the sample grid is computed (see `ArraySource`)."""

_MAX_RUN_LENGTHS = 16  # distinct packet sizes kept for the error message of an inconsistent counter

ColumnReader = Callable[[str, int, int], np.ndarray]
"""Reads rows `start` to `stop` (valid, `start <= stop`) of a column (`timestamp`, `counter`, `channel1`, ...)."""

RangeReader = Callable[[int, int], np.ndarray]
"""Reads values `start` to `stop` (valid, `start <= stop`) of a one-dimensional channel (quality)."""


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _bounds(start: int, stop: int | None, length: int) -> tuple[int, int]:
    """`start`/`stop` as a valid range of `0..length` (like a slice, clamped to the length; `stop=None` is the
    end). Raises `ValueError` for a negative bound."""
    if start < 0 or (stop is not None and stop < 0):
        raise ValueError(f"start and stop must not be negative, got {start} and {stop}")
    stop = length if stop is None else min(stop, length)
    start = min(start, length)
    return start, max(start, stop)


def _chunks(length: int, size: int) -> Iterator[tuple[int, int]]:
    if size <= 0:
        raise ValueError(f"chunk size must be positive, got {size}")
    for start in range(0, length, size):
        yield start, min(start + size, length)


def _length(ds: h5py.Dataset) -> int:
    """The length of the first axis of `ds` (0 for an empty or scalar one)."""
    shape = ds.shape
    return int(shape[0]) if shape else 0


def attributes_of(attrs: CappedAttributes, max_attributes: int | None = None) -> dict[str, Any]:
    """The attributes `attrs` (of a node) as JSON-safe values (`None` for one that can't be read or is larger
    than the limit of `attrs`), at most `max_attributes` of them (`None`: all)."""
    result: dict[str, Any] = {}
    for count, name in enumerate(attrs):
        if max_attributes is not None and count >= max_attributes:
            attrs.skip_rest(count)
            break
        try:
            result[str(name)] = json_safe(attrs[name]) if name in attrs else None
        except Exception:  # noqa: BLE001 -- an HDF5 type numpy can't hold: unknown
            result[str(name)] = None
    return result


def _file_kind(path: str) -> Literal["hdf5", "tdms"]:
    with open(path, "rb") as file:
        head = file.read(8)
    if head == _HDF5_SIGNATURE:
        return "hdf5"
    if head.startswith(_TDMS_SIGNATURE):
        return "tdms"
    raise ValueError(f"{path!r} is neither an HDF5 nor a TDMS file")


# ── the sample grid, in chunks ───────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class _CounterScan:
    """What one pass over a packet counter found (in chunks of `chunk_rows`).

    `lost_at[k]` is the number of packets lost before row `k * chunk_rows` (counting the gap right before it);
    a row's position on the grid is `row + rows_per_packet * (packets lost before it)`. `boundaries` counts the
    rows whose counter differs from the one before (a new packet), `first`/`last` are the first and last of
    them, and `interior` the distinct distances between consecutive ones (the packet sizes, see
    `Source.rows_per_packet`)."""

    chunk_rows: int
    lost_at: np.ndarray
    lost: int
    boundaries: int
    first: int | None
    last: int | None
    interior: frozenset[int]


def _scan_counter(read: RangeReader, rows: int, chunk_rows: int) -> _CounterScan:
    lost_at: list[int] = []
    lost = 0
    previous: int | None = None
    first: int | None = None
    last: int | None = None
    boundaries = 0
    interior: set[int] = set()
    for begin, end in _chunks(rows, chunk_rows):
        values = np.asarray(read(begin, end)).astype(np.int64)
        if values.size == 0:
            break
        if previous is None:
            extended = values
            per_row = np.concatenate((np.zeros(1, dtype=np.int64), _lost_packets(extended)))
            offset = begin
        else:
            extended = np.concatenate((np.array([previous], dtype=np.int64), values))
            per_row = _lost_packets(extended)
            offset = begin - 1
        lost_at.append(lost + int(per_row[0]))
        lost += int(per_row.sum())
        changes = np.flatnonzero(np.diff(extended) != 0).astype(np.int64) + 1 + offset
        if changes.size:
            sequence = changes if last is None else np.concatenate((np.array([last], dtype=np.int64), changes))
            if sequence.size > 1 and len(interior) <= _MAX_RUN_LENGTHS:
                interior.update(int(value) for value in np.unique(np.diff(sequence)))
            if first is None:
                first = int(changes[0])
            last = int(changes[-1])
            boundaries += int(changes.size)
        previous = int(values[-1])
    return _CounterScan(
        chunk_rows=chunk_rows,
        lost_at=np.asarray(lost_at, dtype=np.int64),
        lost=lost,
        boundaries=boundaries,
        first=first,
        last=last,
        interior=frozenset(interior),
    )


# ── lazy access ──────────────────────────────────────────────────────────────


class ArrayTable:
    """A preprocessed table, read by slices: `timestamp` and the channel columns of `header.channels`."""

    def __init__(self, header: PreprocessedHeader, column_reader: ColumnReader) -> None:
        self.header = header
        self.column_reader = column_reader

    @property
    def row_count(self) -> int:
        return self.header.row_count

    def __len__(self) -> int:
        return self.header.row_count

    @property
    def columns(self) -> tuple[str, ...]:
        return ("timestamp", *self.header.channels)

    def column(self, name: str, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Rows `start` to `stop` (default: to the end) of the column `name`. Raises `KeyError` for a column the
        table doesn't have."""
        if name not in self.columns:
            raise KeyError(f"the preprocessed table has no column {name!r} (it has {list(self.columns)})")
        start, stop = _bounds(start, stop, self.row_count)
        return self.column_reader(name, start, stop)

    def timestamp(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        return self.column("timestamp", start, stop)

    def channel(self, channel: str | int, start: int = 0, stop: int | None = None) -> np.ndarray:
        """`channel` is a slot name (`"channel1"`) or its number (1 to 3)."""
        return self.column(f"channel{channel}" if isinstance(channel, int) else channel, start, stop)

    def chunks(self, size: int) -> Iterator[tuple[int, int]]:
        """`(start, stop)` of consecutive slices of at most `size` rows that cover the table."""
        return _chunks(self.row_count, size)


class ArraySource:
    """One source of an open file, read by slices of rows.

    Every read takes `start` and `stop` (rows, `stop=None` is the end; clamped to the length, never negative)
    and returns a new numpy array of just that slice. The sample grid (`rows_per_packet`, `sample_index`,
    `grid_length`, `filled_mask`) and the packet loss (`signal_loss_percentage`) follow the rules of `Source`;
    they need one pass over the packet counter (one byte per row, read `SCAN_ROWS` rows at a time), done the
    first time one of them is asked for and kept (a few integers per `SCAN_ROWS` rows). After that a slice of
    the grid reads only the counter of that slice (and at most `SCAN_ROWS` rows before it).

    `column_reader` and `quality_reader` read the file; they are public so that a source can be given another
    header (`icoschema.migrate` does that to read these files as schema version 2).
    """

    def __init__(
        self,
        header: SourceHeader,
        column_reader: ColumnReader,
        quality_reader: RangeReader | None = None,
        preprocessed: ArrayTable | None = None,
    ) -> None:
        self.header = header
        self.column_reader = column_reader
        self.quality_reader = quality_reader
        self.preprocessed = preprocessed
        self._scan: _CounterScan | None = None

    @property
    def name(self) -> str:
        return self.header.name

    @property
    def row_count(self) -> int:
        return self.header.row_count

    def __len__(self) -> int:
        return self.header.row_count

    @property
    def has_counter(self) -> bool:
        return self.header.has_counter

    @property
    def channels(self) -> tuple[str, ...]:
        """The channel slots of the source (`channel1`, ...)."""
        return tuple(channel.slot for channel in self.header.channels)

    @property
    def columns(self) -> tuple[str, ...]:
        """The columns `column` reads: `timestamp`, `counter` (if the source has one) and the channels."""
        return ("timestamp", *(("counter",) if self.has_counter else ()), *self.channels)

    def chunks(self, size: int) -> Iterator[tuple[int, int]]:
        """`(start, stop)` of consecutive slices of at most `size` rows that cover the source."""
        return _chunks(self.row_count, size)

    def column(self, name: str, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Rows `start` to `stop` of the column `name` (see `columns`). Raises `KeyError` for a column the source
        doesn't have."""
        if name not in self.columns:
            raise KeyError(f"source {self.name!r} has no column {name!r} (it has {list(self.columns)})")
        start, stop = _bounds(start, stop, self.row_count)
        return self.column_reader(name, start, stop)

    def timestamp(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Microseconds since the source's `start_time`."""
        return self.column("timestamp", start, stop)

    def counter(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """The 8-bit wrapping packet counter. Raises `KeyError` for a source without one."""
        return self.column("counter", start, stop)

    def channel(self, channel: str | int, start: int = 0, stop: int | None = None) -> np.ndarray:
        """`channel` is a slot name (`"channel1"`) or its number (1 to 3). The values are as stored (see the
        channel's `conversion` in the header for what was applied to them)."""
        return self.column(f"channel{channel}" if isinstance(channel, int) else channel, start, stop)

    @property
    def quality_length(self) -> int:
        """The number of values of the quality channel (0 without one)."""
        return self.header.quality.length if self.header.quality is not None else 0

    def quality(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Values `start` to `stop` of the quality channel (percent, its own rate: see `header.quality`).
        Raises `ValueError` for a source without one."""
        if self.quality_reader is None or self.header.quality is None:
            raise ValueError(f"source {self.name!r} has no quality channel")
        start, stop = _bounds(start, stop, self.header.quality.length)
        return self.quality_reader(start, stop)

    # ── frequencies and loss ─────────────────────────────────────────────

    def total_sampling_frequency(self) -> tuple[float, FrequencySource]:
        """As `Source.total_sampling_frequency` (see `SourceHeader.total_sampling_frequency`)."""
        return self.header.total_sampling_frequency()

    def channel_sampling_frequency(self) -> tuple[float, FrequencySource]:
        """As `Source.channel_sampling_frequency` (see `SourceHeader.channel_sampling_frequency`)."""
        return self.header.channel_sampling_frequency()

    def _quality_loss(self) -> float | None:
        if self.quality_reader is None or self.header.quality is None:
            return None
        values = np.asarray(self.quality(), dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return None
        return float(np.clip(100.0 - values.mean(), 0.0, 100.0))

    def signal_loss_percentage(self) -> float:
        """As `Source.signal_loss_percentage`: from the quality channel if there is one, else from a legacy TDMS
        section of `post_metadata`, else 0 without a counter, else from the gaps in the counter."""
        from_quality = self._quality_loss()
        if from_quality is not None:
            return from_quality
        legacy = legacy_tdms_section(self.header.post_metadata)
        if legacy is not None and "signal_loss_percentage" in legacy:
            return float(legacy["signal_loss_percentage"])
        if not self.has_counter:
            return 0.0
        scan = self._counter_scan()
        received = scan.boundaries + 1
        return (scan.lost / (received + scan.lost)) * 100

    def signal_loss_measured(self) -> bool:
        """As `Source.signal_loss_measured`."""
        if self._quality_loss() is not None:
            return True
        legacy = legacy_tdms_section(self.header.post_metadata)
        if legacy is not None and "signal_loss_percentage" in legacy:
            return bool(legacy.get("signal_loss_measured", False))
        return self.has_counter

    # ── the sample grid ──────────────────────────────────────────────────

    def _counter_values(self, start: int, stop: int) -> np.ndarray:
        return np.asarray(self.column_reader("counter", start, stop)).astype(np.int64)

    def _counter_scan(self) -> _CounterScan:
        if self._scan is None:
            self._scan = _scan_counter(self._counter_values, self.row_count, SCAN_ROWS)
        return self._scan

    def rows_per_packet(self) -> int:
        """As `Source.rows_per_packet`: how many rows one packet carries (1 without a counter). Raises
        `ValueError` for a source without rows or with packets of different sizes."""
        if not self.has_counter:
            if self.row_count > 0:
                return 1
            raise ValueError("cannot infer rows per packet from an empty counter")
        scan = self._counter_scan()
        if scan.boundaries < 2:
            if scan.first is None:
                return self.row_count
            return max(scan.first, self.row_count - scan.first)
        if len(scan.interior) != 1:
            raise ValueError(f"inconsistent rows per packet in counter: run lengths {sorted(scan.interior)}")
        return next(iter(scan.interior))

    def sample_index(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """The positions on the gap-free sample grid of rows `start` to `stop` (int64), as
        `Source.sample_index()[start:stop]`. Raises like `rows_per_packet`."""
        start, stop = _bounds(start, stop, self.row_count)
        if stop == start:
            return np.empty(0, dtype=np.int64)
        if not self.has_counter:
            return np.arange(start, stop, dtype=np.int64)
        per_packet = self.rows_per_packet()
        scan = self._counter_scan()
        chunk = start // scan.chunk_rows
        base = chunk * scan.chunk_rows
        values = self._counter_values(max(base - 1, 0), stop)
        gaps = _lost_packets(values)
        per_row = gaps if base > 0 else np.concatenate((np.zeros(1, dtype=np.int64), gaps))
        lost = scan.lost_at[chunk] - per_row[0] + np.cumsum(per_row)
        return np.arange(start, stop, dtype=np.int64) + per_packet * lost[start - base :]

    def grid_length(self) -> int:
        """The length of the gap-free sample grid (`sample_index()[-1] + 1`; 0 for a source without rows). The
        grid of a source and its preprocessed table have the same length."""
        if self.row_count == 0:
            return 0
        return int(self.sample_index(self.row_count - 1, self.row_count)[0]) + 1

    def filled_mask(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Positions `start` to `stop` of the grid (not rows: `stop=None` is `grid_length()`): `True` where no
        row was received (lost packets), as `Source.filled_mask()[start:stop]`."""
        start, stop = _bounds(start, stop, self.grid_length())
        mask = np.ones(stop - start, dtype=bool)
        if stop == start:
            return mask
        if not self.has_counter:
            mask[:] = False
            return mask
        per_packet = self.rows_per_packet()
        scan = self._counter_scan()
        grid_starts = np.arange(scan.lost_at.size, dtype=np.int64) * scan.chunk_rows + per_packet * scan.lost_at
        row = (int(np.searchsorted(grid_starts, start, side="right")) - 1) * scan.chunk_rows
        while row < self.row_count:
            end = min(row + scan.chunk_rows, self.row_count)
            index = self.sample_index(row, end)
            inside = index[(index >= start) & (index < stop)]
            mask[inside - start] = False
            if int(index[-1]) >= stop - 1:
                break
            row = end
        return mask


class ArrayDataset:
    """A computation (`DerivedDataset`), read by slices of its first axis."""

    def __init__(self, header: DatasetHeader, dataset: h5py.Dataset) -> None:
        self.header = header
        self.dataset = dataset
        self._closed: Callable[[], bool] = lambda: False  # set by the `ArrayFile` it belongs to

    @property
    def key(self) -> str:
        return self.header.key

    @property
    def shape(self) -> tuple[int, ...]:
        return self.header.shape

    @property
    def dtype(self) -> np.dtype:
        return self.dataset.dtype

    def __len__(self) -> int:
        """The length of the first axis (0 for a scalar)."""
        return self.shape[0] if self.shape else 0

    def read(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Entries `start` to `stop` of the first axis (all other axes whole); a scalar dataset as a 0-d array,
        whatever `start`/`stop` say. Raises `ValueError` once its `ArrayFile` is closed."""
        if self._closed():
            raise ValueError("the file is closed")
        if self.dataset.shape is None:  # an empty (null) dataspace
            return np.empty(0, dtype=self.dataset.dtype)
        if self.dataset.ndim == 0:
            return np.asarray(self.dataset[()])
        start, stop = _bounds(start, stop, self.shape[0])
        if stop == start:
            return np.empty((0, *self.shape[1:]), dtype=self.dataset.dtype)
        return np.asarray(self.dataset[start:stop])

    def chunks(self, size: int) -> Iterator[tuple[int, int]]:
        return _chunks(len(self), size)


class ArrayFile:
    """An open file for lazy reads: its `header`, its `sources` (by name) and its `computations` (by key).
    Use it as a context manager (or call `close`); nothing can be read after it is closed (a read raises
    `ValueError`)."""

    def __init__(
        self,
        header: FileHeader,
        sources: Mapping[str, ArraySource],
        computations: Mapping[str, ArrayDataset] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.header = header
        self.sources: dict[str, ArraySource] = dict(sources)
        self.computations: dict[str, ArrayDataset] = dict(computations or {})
        self._on_close = on_close
        self._closed = False
        # every read checks that the file is still open (HDF5 would fail with an opaque error, TDMS read on)
        for item in self.sources.values():
            item.column_reader = self._guarded(item.column_reader)
            if item.quality_reader is not None:
                item.quality_reader = self._guarded(item.quality_reader)
            if item.preprocessed is not None:
                item.preprocessed.column_reader = self._guarded(item.preprocessed.column_reader)
        for dataset in self.computations.values():
            dataset._closed = lambda: self._closed

    def _guarded(self, read: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
        def guarded(*args: Any) -> np.ndarray:
            if self._closed:
                raise ValueError("the file is closed")
            return read(*args)

        return guarded

    @property
    def path(self) -> str:
        return self.header.path

    def __getitem__(self, source: str) -> ArraySource:
        return self.sources[source]

    def only_source(self) -> ArraySource:
        """The one source of a single-source file. Raises `ValueError` naming the sources if there are several."""
        if len(self.sources) != 1:
            raise ValueError(f"the file has {len(self.sources)} sources, pick one of {list(self.sources)}")
        return next(iter(self.sources.values()))

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._on_close is not None:
            self._on_close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


# ── HDF5 ─────────────────────────────────────────────────────────────────────


@dataclasses.dataclass
class _Hdf5Source:
    header: SourceHeader
    table: h5py.Dataset
    columns: dict[str, str]  # column name of the model -> column in the file
    quality: h5py.Dataset | None
    preprocessed: h5py.Dataset | None


@dataclasses.dataclass
class _Hdf5Scan:
    header: FileHeader
    sources: list[_Hdf5Source]
    computations: dict[str, h5py.Dataset]


def _channel_header(
    slot: str, column: str, row: Any, already_converted: bool, fallback_sensor: Any
) -> ChannelHeader:
    """A channel as `hdf5._load_channel_metadata` reads it (`row` is `None` for a file without sensor rows), with
    the `scaling_factor`/`offset` of its sensor row."""
    metadata = _load_channel_metadata(row, already_converted, fallback_sensor)
    sensor = metadata.sensor
    compensation = metadata.compensations[0]
    if isinstance(compensation, LinearConversion):
        conversion = ConversionHeader("linear", float(compensation.gain), float(compensation.offset))
    else:
        conversion = ConversionHeader("none")
    names = row.dtype.names or () if row is not None else ()
    stored = (
        (float(row["scaling_factor"]), float(row["offset"]))
        if row is not None and "scaling_factor" in names and "offset" in names
        else None
    )
    return ChannelHeader(
        slot=slot,
        column=column,
        sensor=SensorHeader(
            sensor_id=_text(sensor.sensor_id),
            sensor_type=_text(sensor.sensor_type),
            name=_text(sensor.name),
            unit=_text(sensor.unit),
            dimension=_text(sensor.dimension),
            phys_min=_float_or_none(sensor.phys_min),
            phys_max=_float_or_none(sensor.phys_max),
            volt_min=_float_or_none(sensor.volt_min),
            volt_max=_float_or_none(sensor.volt_max),
        ),
        conversion=conversion,
        stored_scaling=stored,
    )


def _preprocessed_header(ds: h5py.Dataset, path: str, read_attrs: AttributeReader) -> PreprocessedHeader:
    """The header of a preprocessed table, with the checks of `hdf5._read_preprocessed_table`."""
    name = ds.name
    attrs = read_attrs(ds)
    missing = [attr for attr in _PREPROCESSED_ATTRS if attr not in attrs]
    if missing:
        raise ValueError(f"preprocessed table {name!r} in {path!r} lacks attributes {missing}")
    columns = set(ds.dtype.names or ())
    if "timestamp" not in columns or "channel1" not in columns:
        raise ValueError(f"preprocessed table {name!r} in {path!r} needs timestamp and channel1 columns")
    return PreprocessedHeader(
        row_count=_length(ds),
        channels=tuple(slot for slot in _CHANNEL_SLOTS if slot in columns),
        channel_sampling_frequency=float(attrs["channel_sampling_frequency"]),
        sampling_frequency_source=_decode(attrs["sampling_frequency_source"]),
        fill_method=_decode(attrs["fill_method"]),
        producer=_decode(attrs["producer"]),
    )


def _hdf5_source(
    group: h5py.Group,
    table_name: str,
    name: str | None,
    preprocessed_name: str | None,
    path: str,
    read_attrs: AttributeReader,
) -> _Hdf5Source:
    """A source (the primary table `table_name` and the `sensors` table in `group`), with the checks of
    `hdf5._load_source_from_table` (a file without sensor rows: see there)."""
    table = group[table_name]
    if not isinstance(table, h5py.Dataset) or table.dtype.names is None or table.ndim != 1:
        raise ValueError(f"{table.name!r} in {path!r} is not a table")
    attrs = read_attrs(table)
    names = table.dtype.names
    if "timestamp" not in names:
        raise ValueError(f"{table.name!r} in {path!r} has no timestamp column")
    channel_columns = [column for column in names if column not in _NON_CHANNEL_COLUMNS]
    sensors = group.get("sensors")
    # checked before the rows are read: a `sensors` table has one row per channel, not millions
    sensor_count = _length(sensors) if isinstance(sensors, h5py.Dataset) else 0
    if sensor_count > len(channel_columns):
        raise ValueError(
            f"Expected one sensor row per channel column, got "
            f"{len(channel_columns)} channel column(s) and {sensor_count} sensor row(s)."
        )
    sensor_rows: list[Any] = list(sensors[()]) if sensors is not None else []
    fallback_sensor = None
    if "conversion" in attrs:
        already_converted = _decode(attrs["conversion"]) == "true"
    elif len(sensor_rows) == 0:
        already_converted = True
    else:
        raise ValueError(
            f"Table {table_name!r} has sensor rows but no `conversion` attribute to say whether to apply their "
            f"scaling_factor/offset."
        )
    if channel_columns and len(sensor_rows) == 0:
        if not already_converted:
            raise ValueError(
                f"Table {table_name!r} is not converted (its `conversion` attribute is not 'true') but the file "
                f"has no sensor rows to take each channel's scaling_factor/offset from."
            )
        sensor_rows = [None] * len(channel_columns)
        fallback_sensor = _sensor_from_range(attrs)
    if len(channel_columns) != len(sensor_rows):
        raise ValueError(
            f"Expected one sensor row per channel column, got "
            f"{len(channel_columns)} channel column(s) and {len(sensor_rows)} sensor row(s)."
        )
    if len(channel_columns) > len(_CHANNEL_SLOTS):
        raise ValueError(
            f"Recording supports at most {len(_CHANNEL_SLOTS)} channels, got {len(channel_columns)}."
        )
    channels = tuple(
        _channel_header(slot, column, row, already_converted, fallback_sensor)
        for slot, column, row in zip(_CHANNEL_SLOTS, channel_columns, sensor_rows, strict=False)
    )
    rows = _length(table)
    columns = {"timestamp": "timestamp", **{channel.slot: channel.column for channel in channels}}
    has_counter = "counter" in names and rows > 0
    if has_counter:
        columns["counter"] = "counter"

    quality_ds = group.get(_QUALITY_DATASET) if _QUALITY_DATASET in group else None
    quality_ds = quality_ds if isinstance(quality_ds, h5py.Dataset) else None
    quality = (
        QualityHeader(
            length=_length(quality_ds),
            sampling_frequency=_optional_float(read_attrs(quality_ds), "sampling_frequency"),
        )
        if quality_ds is not None
        else None
    )
    preprocessed_ds = None
    preprocessed = None
    if preprocessed_name is not None and preprocessed_name in group:
        found = group[preprocessed_name]
        if not isinstance(found, h5py.Dataset):
            raise ValueError(f"preprocessed table {found.name!r} in {path!r} is not a table")
        preprocessed_ds, preprocessed = found, _preprocessed_header(found, path, read_attrs)

    if "Start_Time" not in attrs:
        raise ValueError(f"{table.name!r} in {path!r} has no Start_Time attribute")
    header = SourceHeader(
        name=name or _optional_str(attrs, _SOURCE_NAME_ATTR) or _DEFAULT_SOURCE_NAME,
        row_count=rows,
        has_counter=has_counter,
        channels=channels,
        start_time=_decode(attrs["Start_Time"]),
        stu_id=_optional_str(attrs, "stu_id"),
        sth_id=_optional_str(attrs, "sth_id"),
        sampling_frequency=_optional_float(attrs, "sampling_frequency"),
        adc_reference_voltage=_optional_str(attrs, "adc_reference_voltage"),
        adc_prescaler=_optional_int(attrs, "adc_prescaler"),
        adc_acquisition_time=_optional_int(attrs, "adc_acquisition_time"),
        adc_oversample_rate=_optional_int(attrs, "adc_oversample_rate"),
        pre_metadata=_optional_str(attrs, "pre_metadata"),
        post_metadata=_optional_str(attrs, "post_metadata"),
        additional_data=_optional_str(attrs, "additional_data"),
        quality=quality,
        preprocessed=preprocessed,
    )
    return _Hdf5Source(header, table, columns, quality_ds, preprocessed_ds)


def _source_places(
    f: h5py.File, root_attrs: CappedAttributes, multiple: bool
) -> list[tuple[str | None, h5py.Group]]:
    """`(name, group)` of every source: the root for a single source (its name is in the table), else the
    groups under `/sources/` listed by the root attribute `sources`, with the checks of the full reader."""
    if not multiple:
        return [(None, f)]
    if "sources" not in root_attrs or _SOURCES_GROUP not in f:
        raise ValueError("a file with several sources needs a `sources` attribute and a /sources/ group")
    names = [_decode(name) for name in np.atleast_1d(root_attrs["sources"])]
    if not names:
        raise ValueError("a file with a `sources` attribute must list at least one source")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate source names in `sources` attribute: {names}")
    group = f[_SOURCES_GROUP]
    missing = [name for name in names if name not in group]
    if missing:
        raise ValueError(f"sources {missing} are listed but have no group under /{_SOURCES_GROUP}/")
    return [(name, group[name]) for name in names]


def _computation_datasets(f: h5py.File) -> dict[str, h5py.Dataset]:
    """Every dataset below `/computations/`, by its path there (the key of its `DerivedDataset`)."""
    found: dict[str, h5py.Dataset] = {}
    group = f.get(_COMPUTATIONS_GROUP)
    if isinstance(group, h5py.Group):

        def visit(name: str, obj: object) -> None:
            if isinstance(obj, h5py.Dataset):
                found[name] = obj

        group.visititems(visit)
    return found


def _dataset_header(key: str, ds: h5py.Dataset, read_attrs: AttributeReader, max_attributes: int | None) -> DatasetHeader:
    attrs = read_attrs(ds)
    return DatasetHeader(
        key=key,
        shape=tuple(int(n) for n in (ds.shape or ())),
        dtype=str(ds.dtype),
        source=_optional_str(attrs, "source"),
        unit=_optional_str(attrs, "unit"),
        produced_by=_optional_str(attrs, "produced_by"),
        produced_at=_optional_str(attrs, "produced_at"),
        params=_optional_str(attrs, "params"),
        description=_optional_str(attrs, "description"),
        attributes=attributes_of(attrs, max_attributes),
    )


def _step_header(step: ComputationStep, index: int) -> StepHeader:
    return StepHeader(
        node=str(step.node),
        step_index=index,
        producer=_text(step.producer),
        params=_text(step.params),
        resolved_params=_text(step.resolved_params),
        source_node=_text(step.source_node),
        inputs=tuple(str(value) for value in (step.inputs or ())),
        status=_text(step.status),
        error=_text(step.error),
        summary=_text(step.summary),
        output_keys=tuple(str(value) for value in (step.output_keys or ())),
        started_at=_text(step.started_at),
        duration_s=None if step.duration_s is None else float(step.duration_s),
        environment=_text(step.environment),
    )


def _hdf5_steps(
    f: h5py.File, spec: FormatSpec, keys: set[str], read_attrs: AttributeReader
) -> tuple[list[StepHeader], list[str]]:
    """The steps as `hdf5._load_steps` reads them (ordered, renumbered, a malformed one or one whose outputs are
    missing left out), and the paths of the ones left out (a `DatasetBundle` preserves them)."""
    group = f.get(_STEPS_GROUP)
    if not isinstance(group, h5py.Group):
        return [], []
    if not spec.steps:
        return [], [f"{_STEPS_GROUP}/{node}" for node in group]
    steps: list[ComputationStep] = []
    malformed: list[str] = []
    for node in group:
        try:
            step_group = group.get(node)
            if not isinstance(step_group, h5py.Group):
                raise TypeError(f"step {node!r} is not a group")
            step = _read_step(SimpleNamespace(attrs=read_attrs(step_group)), node)
            if [key for key in step.output_keys if key not in keys]:
                raise ValueError(f"step {node!r} lists output_keys missing from computations")
        except Exception:  # noqa: BLE001 -- malformed: the full reader skips it too
            malformed.append(f"{_STEPS_GROUP}/{node}")
            continue
        steps.append(step)
    steps.sort(key=lambda step: (step.step_index, str(step.node)))
    return [_step_header(step, index) for index, step in enumerate(steps)], malformed


def _is_picture_set(obj: object) -> bool:
    return (
        isinstance(obj, h5py.Dataset)
        and obj.ndim == 1
        and (obj.dtype.kind == "S" or h5py.check_string_dtype(obj.dtype) is not None)
    )


def _is_embedded_file(obj: object) -> bool:
    return isinstance(obj, h5py.Dataset) and obj.ndim == 1 and obj.dtype == np.uint8


@dataclasses.dataclass
class _Attachments:
    pictures: dict[str, PictureHeader] = dataclasses.field(default_factory=dict)
    files: dict[str, EmbeddedFileHeader] = dataclasses.field(default_factory=dict)
    claimed: set[str] = dataclasses.field(default_factory=set)
    leftovers: list[str] = dataclasses.field(default_factory=list)


def _attachments(f: h5py.File, known_root: set[str], read_attrs: AttributeReader) -> _Attachments:
    """The pictures and embedded files where `attachments.load_attachments` finds them, from their shapes and
    attributes only (a picture set's images are not decoded)."""
    result = _Attachments()
    for group_name, take in ((PICTURES_GROUP, "pictures"), (FILES_GROUP, "files"), (LEGACY_FILES_GROUP, "files")):
        group = f.get(group_name)
        if not isinstance(group, h5py.Group):
            continue
        result.claimed.add(group_name)
        for name in group:
            obj = group.get(name)
            where = f"{group_name}/{name}"
            if take == "pictures" and name not in result.pictures and _is_picture_set(obj):
                result.pictures[name] = PictureHeader(name=name, path=where, count=_length(obj))
            elif take == "files" and name not in result.files and _is_embedded_file(obj):
                attrs = read_attrs(obj)
                size = attrs.get("size")
                result.files[name] = EmbeddedFileHeader(
                    name=name,
                    path=where,
                    size=int(size) if size is not None else _length(obj),
                    mime=_optional_str(attrs, "mime") or DEFAULT_MIME,
                    original_name=_optional_str(attrs, "original_name") or name,
                )
            else:
                result.leftovers.append(where)
    for name in f:
        if name in known_root or name in result.claimed or "picture" not in name.lower():
            continue
        obj = f.get(name)
        if name in result.pictures or not _is_picture_set(obj):
            continue
        result.pictures[name] = PictureHeader(name=name, path=name, count=_length(obj))
        result.claimed.add(name)
    return result


def _hdf5_scan(f: h5py.File, path: str, limits: Limits | None = None) -> _Hdf5Scan:
    """What `read_header` and `open_arrays` read of the open file `f`, within `limits` (see
    `icoschema.v2.storage.lazy._hdf5_scan`)."""
    read_attrs = AttributeReader(None if limits is None else limits.max_attribute_bytes)
    max_attributes = None if limits is None else limits.max_attributes
    root_attrs = read_attrs(f)
    root = SimpleNamespace(attrs=root_attrs)
    spec = _file_format(root, path)
    table_name = _decode(root_attrs["primary_table"]) if spec.version != LEGACY_VERSION else _LEGACY_PRIMARY_TABLE
    multiple = _has_sources_layout(root, spec)
    declared = (
        _decode(root_attrs["preprocessed_table"])
        if spec.preprocessed and "preprocessed_table" in root_attrs
        else None
    )
    sources = [
        _hdf5_source(group, table_name, name, declared, path, read_attrs)
        for name, group in _source_places(f, root_attrs, multiple)
    ]
    if declared is not None and all(source.preprocessed is None for source in sources):
        raise ValueError(f"preprocessed table {declared!r} declared in {path!r} does not exist")

    datasets = _computation_datasets(f)
    steps, malformed_steps = _hdf5_steps(f, spec, set(datasets), read_attrs)

    # what is not part of the layout (see `hdf5.Layout`, `hdf5.collect_preserved`)
    preprocessed_name = (
        _decode(root_attrs["preprocessed_table"]) if "preprocessed_table" in root_attrs else _PREPROCESSED_TABLE
    )
    source_children = {table_name, "sensors", _QUALITY_DATASET, preprocessed_name}
    known_root = {name for name in (_COMPUTATIONS_GROUP, _STEPS_GROUP) if isinstance(f.get(name), h5py.Group)}
    known_root |= {_SOURCES_GROUP} if multiple else source_children
    found = _attachments(f, known_root, read_attrs)
    preserved = [name for name in f if name not in known_root and name not in found.claimed]
    if multiple:
        names = {source.header.name for source in sources}
        group = f[_SOURCES_GROUP]
        for name in group:
            if name not in names:
                preserved.append(f"{_SOURCES_GROUP}/{name}")
                continue
            preserved += [f"{_SOURCES_GROUP}/{name}/{child}" for child in group[name] if child not in source_children]
    preserved += malformed_steps + found.leftovers

    provenance = _read_provenance(root, spec.version)
    header = FileHeader(
        path=path,
        file_size=os.path.getsize(path),
        file_format="hdf5",
        format_version=spec.version,
        schema_version=_SCHEMA_VERSION,
        provenance=ProvenanceHeader(
            source_format=_text(provenance.source_format),
            source_format_version=_text(provenance.source_format_version),
            reader=_text(provenance.reader),
            writer=_text(provenance.writer),
        ),
        sources=tuple(source.header for source in sources),
        computations=tuple(_dataset_header(key, ds, read_attrs, max_attributes) for key, ds in datasets.items()),
        steps=tuple(steps),
        pictures=tuple(found.pictures.values()),
        files=tuple(found.files.values()),
        preserved_nodes=tuple(sorted(set(preserved))),
        skipped_attributes=tuple(read_attrs.skipped),
    )
    return _Hdf5Scan(header, sources, datasets)


def _hdf5_columns(table: h5py.Dataset, columns: dict[str, str]) -> ColumnReader:
    def read(name: str, start: int, stop: int) -> np.ndarray:
        stored = columns[name]
        if stop <= start:
            return np.empty(0, dtype=table.dtype[stored])
        return np.asarray(table.fields(stored)[start:stop])

    return read


def _hdf5_range(ds: h5py.Dataset) -> RangeReader:
    def read(start: int, stop: int) -> np.ndarray:
        if stop <= start:
            return np.empty(0, dtype=np.float64)
        return np.asarray(ds[start:stop], dtype=np.float64)

    return read


def _hdf5_arrays(f: h5py.File, path: str, limits: Limits | None) -> ArrayFile:
    scan = _hdf5_scan(f, path, limits)
    sources: dict[str, ArraySource] = {}
    for source in scan.sources:
        table = None
        if source.preprocessed is not None and source.header.preprocessed is not None:
            names = ("timestamp", *source.header.preprocessed.channels)
            table = ArrayTable(source.header.preprocessed, _hdf5_columns(source.preprocessed, {n: n for n in names}))
        sources[source.header.name] = ArraySource(
            source.header,
            _hdf5_columns(source.table, source.columns),
            _hdf5_range(source.quality) if source.quality is not None else None,
            table,
        )
    computations = {
        computation.key: ArrayDataset(computation, scan.computations[computation.key])
        for computation in scan.header.computations
    }
    return ArrayFile(scan.header, sources, computations, on_close=f.close)


# ── TDMS ─────────────────────────────────────────────────────────────────────


@dataclasses.dataclass
class _TdmsSource:
    header: SourceHeader
    channels: list[Any]
    fs: float
    quality: Any | None  # the TDMS channel the quality is read from


def _tdms_source(
    name: str,
    stu_id: str | None,
    layout: tuple[float, int, str | None],
    channels: list[Any],
    quality_channel: Any | None,
    quality_header: QualityHeader | None,
    additional_data: dict[str, Any],
) -> _TdmsSource:
    """A source as `tdms._source` builds it, without its values."""
    fs, rows, start_time = layout

    def channel_header(index: int, channel: Any) -> ChannelHeader:
        unit = channel.properties.get("unit_string") or None
        return ChannelHeader(
            slot=f"channel{index + 1}",
            column=str(channel.name),
            sensor=SensorHeader(name=str(channel.name), unit=str(unit) if unit is not None else None),
            conversion=ConversionHeader("none"),
        )

    header = SourceHeader(
        name=name,
        stu_id=stu_id,
        row_count=rows,
        has_counter=False,
        channels=tuple(channel_header(index, channel) for index, channel in enumerate(channels)),
        start_time=start_time,
        sampling_frequency=fs,
        additional_data=json.dumps(additional_data),
        quality=quality_header,
    )
    return _TdmsSource(header, channels, fs, quality_channel)


def _tdms_scan(path: str) -> tuple[FileHeader, list[_TdmsSource]]:
    """The sources of a TDMS file as `tdms._load_recording_legacy` finds them, from the file's index (and its
    quality channels, see the module docstring)."""
    tdms = tdms_storage.open_file(path)
    version = tdms_storage.format_version(tdms, path)
    if version != tdms_storage.LEGACY_VERSION:  # (no other version exists yet)
        raise ValueError(f"{path}: TDMS format version {version!r} has no lazy reader")
    raw_group = tdms_storage.RAW_GROUP
    if raw_group not in [group.name for group in tdms.groups]:
        raise ValueError(f"{path}: no {raw_group!r} group (found {[group.name for group in tdms.groups]})")
    channels = list(tdms[raw_group].channels)
    if not channels:
        raise ValueError(f"{path}: group {raw_group!r} has no channels")

    def quality_header(quality: Any | None) -> QualityHeader | None:
        return None if quality is None else QualityHeader(len(quality.values), _float_or_none(quality.sampling_frequency))

    sources: list[_TdmsSource] = []
    members = tdms_storage._split_by_stu(tdms, channels)
    if members is not None:
        groups = {group.name: group for group in tdms.groups}
        data_groups = {raw_group, *members}
        taken: set[str] = set()
        for group, group_channels in members.items():
            layout = tdms_storage.channel_layout(path, f"{raw_group} ({group})", group_channels)
            quality_channel = groups[group][tdms_storage.QUALITY_CHANNEL]
            quality = tdms_storage._quality(quality_channel)
            sources.append(
                _tdms_source(
                    tdms_storage._source_name(group, taken),
                    group,
                    layout,
                    group_channels,
                    quality_channel if quality is not None else None,
                    quality_header(quality),
                    tdms_storage._additional_data(tdms, groups[group], group_channels, data_groups),
                )
            )
    else:
        layout = tdms_storage.channel_layout(path, raw_group, channels)
        quality_channel, quality, own_group = tdms_storage.file_quality_channel(tdms, len(channels))
        data_groups = {raw_group} | ({own_group.name} if own_group is not None else set())
        sources.append(
            _tdms_source(
                tdms_storage._DEFAULT_SOURCE_NAME,
                None,
                layout,
                channels,
                quality_channel,
                quality_header(quality),
                tdms_storage._additional_data(tdms, own_group, channels, data_groups),
            )
        )
    header = FileHeader(
        path=path,
        file_size=os.path.getsize(path),
        file_format="tdms",
        format_version=version,
        schema_version=_TDMS_SCHEMA_VERSION,
        provenance=ProvenanceHeader(source_format="tdms", source_format_version=version, reader=software_id()),
        sources=tuple(source.header for source in sources),
    )
    return header, sources


def _float_or_none(value: Any) -> float | None:
    return None if value is None else float(value)


def _tdms_columns(channels: list[Any], fs: float) -> ColumnReader:
    by_slot = {f"channel{index + 1}": channel for index, channel in enumerate(channels)}

    def read(name: str, start: int, stop: int) -> np.ndarray:
        if name == "timestamp":
            return np.rint(np.arange(start, stop) * 1e6 / fs).astype(np.int64)
        return np.asarray(by_slot[name].read(start, stop), dtype=np.float64)

    return read


def _tdms_range(channel: Any) -> RangeReader:
    def read(start: int, stop: int) -> np.ndarray:
        return np.asarray(channel.read(start, stop), dtype=np.float64)

    return read


def _tdms_arrays(path: str) -> ArrayFile:
    header, found = _tdms_scan(path)
    sources = {
        source.header.name: ArraySource(
            source.header,
            _tdms_columns(source.channels, source.fs),
            _tdms_range(source.quality) if source.quality is not None and source.header.quality is not None else None,
        )
        for source in found
    }
    return ArrayFile(header, sources)


# ── the API ──────────────────────────────────────────────────────────────────


def read_header(path: str | os.PathLike[str], *, limits: Limits | None = None) -> FileHeader:
    """The `FileHeader` of the HDF5 (format 1.x or legacy) or TDMS file at `path`, without reading its samples.
    Raises `ValueError` for a file the full reader refuses, and `icoschema.UnsafeFileError` as
    `icoschema.v2.read_header` does (`limits` as there)."""
    path = os.fspath(path)
    limits = limits or default_limits()
    if _file_kind(path) == "tdms":
        return _tdms_scan(path)[0]
    with open_hdf5(path, "r", limits) as f:
        return _hdf5_scan(f, path, limits).header


def open_arrays(path: str | os.PathLike[str], *, limits: Limits | None = None) -> ArrayFile:
    """The HDF5 (format 1.x or legacy) or TDMS file at `path`, open for slice reads (see `ArrayFile`, `ArraySource`).
    Use it as a context manager: `with open_arrays(path) as arrays: ...`. Refuses a file as `read_header` does."""
    path = os.fspath(path)
    limits = limits or default_limits()
    if _file_kind(path) == "tdms":
        return _tdms_arrays(path)
    f = open_hdf5(path, "r", limits)
    try:
        return _hdf5_arrays(f, path, limits)
    except BaseException:
        f.close()
        raise
