"""The gap-free sample grid of a packet-based source, shared by every schema version.

A packet-based source (HDF5) has an 8-bit wrapping packet counter: the number of packets lost between two
packets is the jump of the counter minus one, modulo 256. That is the only way packets are counted here: the
timestamps of a Bluetooth recording vary far too much to count anything from them.

The counter cannot see two kinds of loss, and `suspect_gaps` reports them as a warning (it never changes the
grid):

* a gap of exactly 256 * k lost packets looks like no gap at all, so the grid is too short and every later
  timestamp is shifted without any error. The only evidence is the time: a packet that arrives hundreds of
  packet intervals after the one before it, with a counter that explains much less. This is a heuristic (a
  stalled connection that delivers late without losing anything looks the same), which is why it is a warning
  and not a correction.
* a gap of 255 (mod 256) lost packets makes the counter repeat, so two packets look like one long one, and the
  runs of equal counter values have different lengths (`rows_per_packet` and the preprocessing then raise
  `ValueError`).

`ArraySource` (lazy, by slices) and `Source` (in memory) of every version use this module.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import numpy as np

SCAN_ROWS = 1 << 16
"""Rows of the packet counter read at a time when the sample grid is computed (see `ArraySource`)."""

_MAX_RUN_LENGTHS = 16  # distinct packet sizes kept for the error message of an inconsistent counter

RangeReader = Callable[[int, int], np.ndarray]
"""Reads values `start` to `stop` (valid, `start <= stop`) of a one-dimensional column or channel."""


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


def _lost_packets(counter: np.ndarray) -> np.ndarray:
    """Packets dropped between each pair of consecutive rows (length
    `len(counter) - 1`), from gaps in the 8-bit wrapping packet counter."""
    gaps = np.diff(counter) - 1
    gaps[gaps == -1] = 0  # counter repeated (no increment): same packet
    gaps[gaps == -256] = 0  # clean wraparound 255 -> 0
    gaps[gaps < 0] += 256  # wraparound with loss
    return gaps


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


_HIDDEN_MARGIN = 128
"""A packet interval is suspect when the time says at least this many more packets were lost than the counter
does: half of the counter's period, so that any jitter of the timestamps below that never raises the warning,
while a gap of 256 * k lost packets (256 and more) always does."""

_MIN_REFERENCE_PACKETS = 8  # packet intervals needed to know the usual one
_REFERENCE_ROWS = 4096  # rows at the start the usual interval is taken from (at least)


@dataclasses.dataclass(frozen=True)
class GapReport:
    """What `suspect_gaps` found: signs of lost packets that the 8-bit packet counter cannot count. It is a
    warning about the grid (`sample_index`, `filled_mask`, `signal_loss_percentage`); nothing in it is used to
    compute them."""

    inconsistent_run_lengths: tuple[int, ...] = ()
    """The different numbers of rows per packet found between the first and the last packet, when there is
    more than one (`rows_per_packet` raises then): the counter repeated across a gap of 255 (mod 256) lost
    packets, so that two packets look like one. Empty when the packets are all of one size."""
    hidden_gaps: int = 0
    """Packet intervals whose time says at least 128 more packets were lost than the counter does (a gap of
    256 * k lost packets looks like none): the grid is too short by about that many packets for each, and the
    timestamps after them are shifted."""
    first_hidden_row: int | None = None
    """The row after the first such interval."""
    timestamps_checked: bool = False
    """Whether the timestamps could be used (a counter and at least a few regular packets); without them only
    the packet sizes are checked."""

    @property
    def suspect(self) -> bool:
        """Whether there is any sign of a gap the counter cannot count."""
        return bool(self.inconsistent_run_lengths) or self.hidden_gaps > 0


def _packet_starts(counter: np.ndarray, previous: int | None, offset: int) -> np.ndarray:
    """The rows (numbers in the table: `offset` is the first row of `counter`) where a packet starts."""
    if previous is None:
        changes = np.flatnonzero(np.diff(counter) != 0) + 1
        return np.concatenate(([0], changes)).astype(np.int64) + offset
    extended = np.concatenate((np.array([previous], dtype=np.int64), counter))
    return (np.flatnonzero(np.diff(extended) != 0) + offset).astype(np.int64)


def _usual_interval(counter: RangeReader, timestamps: RangeReader, rows: int, chunk_rows: int) -> float | None:
    """The median time between two consecutive packets without loss at the start of the source, in the unit of the
    timestamps; `None` if there are too few of them (or the time does not advance)."""
    end = min(rows, max(chunk_rows, _REFERENCE_ROWS))
    values = np.asarray(counter(0, end)).astype(np.int64)
    starts = _packet_starts(values, None, 0)
    if starts.size < _MIN_REFERENCE_PACKETS + 1:
        return None
    times = np.asarray(timestamps(0, end), dtype=np.float64)[starts]
    counted = (np.diff(values[starts]) % 256) - 1
    intervals = np.diff(times)[(counted == 0) & (np.diff(times) > 0)]
    if intervals.size < _MIN_REFERENCE_PACKETS:
        return None
    return float(np.median(intervals))


def find_suspect_gaps(counter: RangeReader, timestamps: RangeReader | None, rows: int, chunk_rows: int) -> GapReport:
    """The `GapReport` of a source of `rows` rows whose counter and (microsecond) timestamps are read by the two
    readers: one pass over both in chunks of `chunk_rows`, after one over the first rows for the usual packet
    interval. The counter alone gives the packet sizes; the timestamps only the hidden gaps, and they never
    count a lost packet."""
    if rows == 0:
        return GapReport()
    reference = _usual_interval(counter, timestamps, rows, chunk_rows) if timestamps is not None else None
    run_lengths: set[int] = set()
    hidden = 0
    first_hidden: int | None = None
    previous_counter: int | None = None
    last: tuple[int, int, float] | None = None  # row, counter value and time of the last packet start so far
    for begin, end in _chunks(rows, chunk_rows):
        values = np.asarray(counter(begin, end)).astype(np.int64)
        starts = _packet_starts(values, previous_counter, begin)
        previous_counter = int(values[-1])
        if starts.size == 0:
            continue
        times = None
        if timestamps is not None and reference is not None:
            times = np.asarray(timestamps(begin, end), dtype=np.float64)[starts - begin]
        rows_of, counters = starts, values[starts - begin]
        if last is not None:
            rows_of = np.concatenate(([last[0]], rows_of))
            counters = np.concatenate(([last[1]], counters))
            if times is not None:
                times = np.concatenate(([last[2]], times))
        lengths = np.diff(rows_of)
        if last is None:
            lengths = lengths[1:]  # the first run can be cut: the recording can start mid-packet
        if len(run_lengths) <= _MAX_RUN_LENGTHS:
            run_lengths.update(int(n) for n in np.unique(lengths))
        if times is not None and reference is not None:
            counted = (np.diff(counters) % 256) - 1
            suspect = np.flatnonzero(np.diff(times) / reference - 1.0 - counted >= _HIDDEN_MARGIN)
            if suspect.size:
                hidden += int(suspect.size)
                if first_hidden is None:
                    first_hidden = int(rows_of[1:][suspect[0]])
        last = (int(rows_of[-1]), int(counters[-1]), float(times[-1]) if times is not None else 0.0)
    return GapReport(
        inconsistent_run_lengths=tuple(sorted(run_lengths)) if len(run_lengths) > 1 else (),
        hidden_gaps=hidden,
        first_hidden_row=first_hidden,
        timestamps_checked=reference is not None,
    )


def suspect_gaps_of(counter: np.ndarray, timestamps: np.ndarray) -> GapReport:
    """`find_suspect_gaps` of a counter and timestamps held in memory."""
    values = counter.astype(np.int64)
    return find_suspect_gaps(
        lambda start, stop: values[start:stop], lambda start, stop: timestamps[start:stop], values.size, SCAN_ROWS
    )


class GridMixin:
    """The sample grid and the gap warning of an `ArraySource` of any schema version: it needs `row_count`,
    `has_counter`, a `column_reader` and the attribute `_scan`."""

    if TYPE_CHECKING:
        column_reader: Callable[[str, int, int], np.ndarray]
        _scan: _CounterScan | None

        @property
        def row_count(self) -> int: ...

        @property
        def has_counter(self) -> bool: ...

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
            raise ValueError(
                f"inconsistent rows per packet in counter: run lengths {sorted(scan.interior)} "
                "(a gap of 255 mod 256 lost packets looks like this: see suspect_gaps())"
            )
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

    def suspect_gaps(self) -> GapReport:
        """Signs of lost packets the 8-bit counter cannot count (see `GapReport`): a gap of 256 * k lost packets
        (the grid is too short, later timestamps are shifted) and one of 255 (mod 256) (two packets look like
        one). A warning only; the grid is always counted from the counter. One pass over the counter and the
        timestamps; an empty report without a counter."""
        if not self.has_counter:
            return GapReport()
        return find_suspect_gaps(
            self._counter_values,
            lambda start, stop: self.column_reader("timestamp", start, stop),
            self.row_count,
            SCAN_ROWS,
        )
