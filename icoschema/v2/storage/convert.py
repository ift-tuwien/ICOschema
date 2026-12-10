"""Write an open file (`ArrayFile`) as a file of format 2.0, chunk by chunk (`icoschema.convert`).

`DatasetBundle.to_hdf5` writes a bundle that holds every sample as a Python object. `write_arrays` writes the same
file from the lazy readers instead: the samples of every source, its quality, its preprocessed table and every
computation are read and written a slice at a time, so memory is in proportion to the slice, not to the file. The
sources' tables are written by a `BundleWriter`, the rest with the functions `to_hdf5` uses, so the file is the
one `to_hdf5` writes for the bundle the readers would give (the values, attributes and nodes are the same; the
chunking of the datasets may differ).

This module is an internal implementation detail; use `icoschema.convert`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import h5py
import numpy as np

from icoschema._safety import _open_unlocked

from ..model.dataset_bundle import check_step
from ..model.header import ChannelHeader, FileHeader, SourceHeader
from ..schema.generated.dataset import (
    ChannelMetadata,
    ComputationStep,
    LinearConversion,
    NoConversion,
    Provenance,
    Sensor,
)
from . import attachments
from .hdf5 import (
    _COMPRESSION,
    _COMPUTATIONS_GROUP,
    _DERIVED_ATTRS,
    _PREPROCESSED_TABLE,
    _QUALITY_DATASET,
    _SOURCES_GROUP,
    PREPROCESSED_TOKEN,
    PRIMARY_TOKEN,
    Extras,
    _write_derived_attrs,
    _write_steps,
)
from .lazy import ArrayDataset, ArrayFile, ArraySource
from .preserved import COPY_BYTES, write_preserved
from .writer import DEFAULT_CHUNK_ROWS, BundleWriter, SourceSpec

TABLE_NAME = "recording"
"""The name of the primary tables in the written file (that of `DatasetBundle.to_hdf5`)."""

Progress = Callable[[int, int], object]


def _channel_metadata(channel: ChannelHeader) -> ChannelMetadata:
    sensor = channel.sensor
    conversion = channel.conversion
    return ChannelMetadata(
        sensor=Sensor(
            sensor_id=sensor.sensor_id,
            sensor_type=sensor.sensor_type,
            name=sensor.name,
            unit=sensor.unit,
            dimension=sensor.dimension,
        ),
        conversion=LinearConversion(gain=conversion.gain, offset=conversion.offset)
        if conversion.kind == "linear"
        else NoConversion(),
    )


def _spec(source: SourceHeader) -> SourceSpec:
    return SourceSpec(
        name=source.name,
        channels=[_channel_metadata(channel) for channel in source.channels],
        start_time=source.start_time,
        description=source.description,
        stu_mac=source.stu_mac,
        sth_mac=source.sth_mac,
        adc_reference_voltage=source.adc_reference_voltage,
        adc_prescaler=source.adc_prescaler,
        adc_acquisition_time=source.adc_acquisition_time,
        adc_oversample_rate=source.adc_oversample_rate,
        sampling_frequency=source.sampling_frequency,
        additional_data=source.additional_data,
        pre_metadata=source.pre_metadata,
        post_metadata=source.post_metadata,
        has_counter=source.has_counter,
    )


def _steps(header: FileHeader) -> list[ComputationStep]:
    return [
        ComputationStep(
            node=step.node,
            step_index=step.step_index,
            producer=step.producer,
            params=step.params,
            resolved_params=step.resolved_params,
            source_node=step.source_node,
            inputs=list(step.inputs),
            status=step.status,
            error=step.error,
            summary=step.summary,
            output_keys=list(step.output_keys),
            started_at=step.started_at,
            duration_s=step.duration_s,
            environment=step.environment,
        )
        for step in header.steps
    ]


def check_writable(arrays: ArrayFile) -> None:
    """Raises `ValueError` where `DatasetBundle.to_hdf5` would refuse the bundle of `arrays`: a preprocessed
    table that doesn't fit its source (its grid length is found from the packet counter, read in blocks), a
    step that doesn't pass `check_step`, or a source without rows or channels."""
    header = arrays.header
    for source in header.sources:
        if source.row_count == 0 or not source.channels:
            raise ValueError(f"source {source.name!r} has no rows: a file of format 2.0 can't hold it")
        table = source.preprocessed
        if table is None:
            continue
        raw = [channel.slot for channel in source.channels]
        if list(table.channels) != raw:
            raise ValueError(f"preprocessed table has channels {list(table.channels)}, but the recording has {raw}")
        try:
            grid_length = arrays[source.name].grid_length()
        except ValueError:  # the counter cannot place the rows: the table is the rows grid (`grid="rows"`)
            grid_length = source.row_count
        if table.row_count != grid_length:
            raise ValueError(
                f"preprocessed table of {source.name!r} has {table.row_count} rows, but the recording's gap-free "
                f"grid has {grid_length}"
            )
        frequency = table.channel_sampling_frequency
        if not (math.isfinite(frequency) and frequency > 0):
            raise ValueError(f"preprocessed channel_sampling_frequency must be positive and finite, got {frequency}")
    keys = {computation.key for computation in header.computations}
    names = set(header.source_names)
    for step in _steps(header):
        check_step(step, keys, names)


def total_rows(arrays: ArrayFile) -> int:
    """What `write_arrays` counts in its progress: the rows of the primary tables, the qualities and the
    preprocessed tables, and the entries of the first axis of the computations."""
    header = arrays.header
    total = 0
    for source in header.sources:
        total += source.row_count
        total += source.quality.length if source.quality is not None else 0
        total += source.preprocessed.row_count if source.preprocessed is not None else 0
    return total + sum(len(computation) for computation in arrays.computations.values())


class _Counter:
    def __init__(self, total: int, progress: Progress | None) -> None:
        self.done = 0
        self.total = total
        self._progress = progress

    def add(self, rows: int) -> None:
        self.done += rows
        if self._progress is not None:
            self._progress(self.done, self.total)


def _write_samples(writer: BundleWriter, source: ArraySource, chunk_rows: int, counter: _Counter) -> None:
    target = writer[source.name]
    for start, stop in source.chunks(chunk_rows):
        channels = np.column_stack([source.channel(slot, start, stop) for slot in source.channels])
        target.append(
            source.timestamp(start, stop),
            channels,
            source.counter(start, stop) if source.has_counter else None,
        )
        counter.add(stop - start)


def _write_quality(group: h5py.Group, source: ArraySource, chunk_rows: int, counter: _Counter) -> None:
    quality = source.header.quality
    if quality is None or quality.length == 0:
        return
    ds = group.create_dataset(
        _QUALITY_DATASET, shape=(quality.length,), dtype="<f4", **(_COMPRESSION if quality.length > 1 else {})
    )
    for start in range(0, quality.length, chunk_rows):
        stop = min(quality.length, start + chunk_rows)
        ds[start:stop] = source.quality(start, stop)
        counter.add(stop - start)
    if quality.sampling_frequency is not None:
        ds.attrs["sampling_frequency"] = float(quality.sampling_frequency)


def _write_preprocessed(group: h5py.Group, source: ArraySource, chunk_rows: int, counter: _Counter) -> None:
    table = source.preprocessed
    header = source.header.preprocessed
    if table is None or header is None:
        return
    dtype = np.dtype([("timestamp", "<u8")] + [(slot, "<f4") for slot in header.channels])
    rows = header.row_count
    ds = group.create_dataset(_PREPROCESSED_TABLE, shape=(rows,), dtype=dtype, **(_COMPRESSION if rows > 1 else {}))
    for start, stop in table.chunks(chunk_rows):
        block = np.empty(stop - start, dtype=dtype)
        block["timestamp"] = table.timestamp(start, stop)
        for slot in header.channels:
            block[slot] = table.channel(slot, start, stop)
        ds[start:stop] = block
        counter.add(stop - start)
    ds.attrs["channel_sampling_frequency"] = float(header.channel_sampling_frequency)
    ds.attrs["sampling_frequency_source"] = header.sampling_frequency_source
    ds.attrs["fill_method"] = header.fill_method
    ds.attrs["producer"] = header.producer


def _write_computation(group: h5py.Group, computation: ArrayDataset, counter: _Counter) -> None:
    header = computation.header
    stored = computation.dataset
    if not stored.shape:  # a scalar, or an empty (null) dataspace: as `to_hdf5` writes it
        ds = group.create_dataset(header.key, data=np.asarray(stored[()]))
    else:
        size = math.prod(stored.shape)
        ds = group.create_dataset(
            header.key, shape=stored.shape, dtype=stored.dtype, **(_COMPRESSION if size > 1 else {})
        )
        if size:
            step = max(1, COPY_BYTES // max(1, stored.dtype.itemsize * math.prod(stored.shape[1:])))
            for start, stop in computation.chunks(step):
                ds[start:stop] = computation.read(start, stop)
                counter.add(stop - start)
    _write_derived_attrs(ds, {name: getattr(header, name) for name in _DERIVED_ATTRS})


def write_arrays(
    arrays: ArrayFile,
    extras: Extras | None,
    path: str,
    *,
    chunk_rows: int = 1 << 18,
    progress: Progress | None = None,
) -> None:
    """Write the file `arrays` is open on to `path` (created, or replaced if it exists) in format 2.0: every
    source (`chunk_rows` rows at a time), its quality and preprocessed table, the steps, every computation (in
    pieces of about `preserved.COPY_BYTES`), and the pictures, embedded files and preserved nodes of `extras`
    (whose deferred datasets are copied from their file, which must still be open). `progress(done, total)` is
    called after each piece (see `total_rows`). Call `check_writable` first."""
    header = arrays.header
    counter = _Counter(total_rows(arrays), progress)
    provenance = Provenance(
        source_format=header.provenance.source_format,
        source_format_version=header.provenance.source_format_version,
        reader=header.provenance.reader,
    )
    specs = [_spec(source) for source in header.sources]
    with BundleWriter(path, specs, provenance=provenance, table_name=TABLE_NAME, chunk_rows=DEFAULT_CHUNK_ROWS) as writer:
        for source in header.sources:
            _write_samples(writer, arrays[source.name], chunk_rows, counter)

    with _open_unlocked(path, "a") as f:
        multiple = len(header.sources) > 1
        for source in header.sources:
            group = f[_SOURCES_GROUP][source.name] if multiple else f
            _write_quality(group, arrays[source.name], chunk_rows, counter)
        if any(source.preprocessed is not None for source in header.sources):
            f.attrs["preprocessed_table"] = _PREPROCESSED_TABLE
            for source in header.sources:
                group = f[_SOURCES_GROUP][source.name] if multiple else f
                _write_preprocessed(group, arrays[source.name], chunk_rows, counter)
        steps = _steps(header)
        if steps:
            _write_steps(f, steps)
        if arrays.computations:
            group = f.create_group(_COMPUTATIONS_GROUP)
            for computation in header.computations:
                _write_computation(group, arrays.computations[computation.key], counter)
        if extras is not None:
            attachments.write_attachments(f, extras.pictures, extras.files)
            if extras.preserved:
                write_preserved(f, extras.preserved, {PRIMARY_TOKEN: TABLE_NAME, PREPROCESSED_TOKEN: _PREPROCESSED_TABLE})
