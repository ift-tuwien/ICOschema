"""The header of a file: what it holds, without its samples (`read_header`, see `icoschema.v1.storage.lazy`).

Every class here is a frozen dataclass of plain values (`str`, `int`, `float`, `bool`, `None`, tuples and dicts
of those), and `to_dict()` gives a dict that `json.dumps` takes as it is (tuples become lists). Nothing here
holds sample data: a source says how many rows it has, a computation its shape and dtype.

A header describes the file in the terms of this schema version: a channel's `conversion` is its one
compensation as this version reads it (`"none"`: the values are in the sensor's unit already, or `"linear"`:
`scaling_factor`/`offset` still to apply, see `ChannelMetadata.compensations`), a sensor has its phys/volt range,
a source has `stu_id`/`sth_id`. The sampling frequencies follow the rules of `Source`
(`total_sampling_frequency`, `channel_sampling_frequency`), computed from the header alone.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .source import ADC_CLOCK_HZ, DEFAULT_ADC_SETTINGS, LEGACY_TDMS_KEY

FrequencySource = Literal["hardware", "default"]


def json_safe(value: Any) -> Any:
    """`value` (an HDF5 attribute, a TDMS property, ...) as something `json.dumps` takes: numpy scalars and
    arrays as Python values and lists, bytes as UTF-8 text (invalid bytes replaced), times as ISO text,
    non-finite floats as text ("nan", "inf"), anything else unknown as its `str`."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, int):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.datetime64):
        return str(value)
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "M":
            return [str(item) for item in value.ravel()]
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, datetime.datetime | datetime.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]
    if hasattr(value, "to_datetime64"):  # a tdmspy Timestamp
        return str(np.datetime_as_string(value.to_datetime64("us"), unit="us"))
    return str(value)


def _plain(value: Any) -> Any:
    """A dataclass (or what `dataclasses.asdict` made of one) with tuples as lists."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def legacy_tdms_section(post_metadata: str | None) -> dict[str, Any] | None:
    """The JSON section older icocompute versions kept in `post_metadata` for files read from TDMS (see
    `Source._legacy_tdms`), if present."""
    if not post_metadata:
        return None
    try:
        parsed = json.loads(post_metadata)
    except ValueError:
        return None
    section = parsed.get(LEGACY_TDMS_KEY) if isinstance(parsed, dict) else None
    return section if isinstance(section, dict) else None


@dataclass(frozen=True)
class SensorHeader:
    """The sensor of a channel (`Sensor`); an unset value is `None`."""

    sensor_id: str | None = None
    sensor_type: str | None = None
    name: str | None = None
    unit: str | None = None
    dimension: str | None = None
    phys_min: float | None = None
    phys_max: float | None = None
    volt_min: float | None = None
    volt_max: float | None = None


@dataclass(frozen=True)
class ConversionHeader:
    """The compensation of a channel as schema version 1 reads it (`compensations[0]`): `"none"` (`NoConversion`:
    the stored values are in the sensor's unit already) or `"linear"` (`LinearConversion`: the file says its
    values are not converted, `gain`/`offset` are the sensor row's `scaling_factor`/`offset`)."""

    kind: Literal["none", "linear"]
    gain: float | None = None
    offset: float | None = None


@dataclass(frozen=True)
class ChannelHeader:
    """One channel of a source: `slot` is its name in the model (`channel1` to `channel3`), `column` its name in
    the file (the HDF5 column, e.g. `ch1`, or the TDMS channel). `stored_scaling` is the `(scaling_factor,
    offset)` of the channel's row in the file's `sensors` table, whatever the table's `conversion` flag says
    (`None` without such a row or columns); `icoschema.migrate` uses it."""

    slot: str
    column: str
    sensor: SensorHeader
    conversion: ConversionHeader
    stored_scaling: tuple[float, float] | None = None


@dataclass(frozen=True)
class QualityHeader:
    """A source's signal quality channel (percent, 100 = nothing lost): its number of values and their rate."""

    length: int
    sampling_frequency: float | None = None


@dataclass(frozen=True)
class PreprocessedHeader:
    """A source's preprocessed table (`PreprocessedRecording`) without its rows: `channels` are the channel
    columns it has (`channel1`, ...)."""

    row_count: int
    channels: tuple[str, ...]
    channel_sampling_frequency: float
    sampling_frequency_source: str
    fill_method: str
    producer: str


@dataclass(frozen=True)
class SourceHeader:
    """One source (STU/STH combination) without its samples: everything a `Source` has except
    `recording_data` (of which `row_count` says how many rows there are) and the values of `quality`."""

    name: str
    row_count: int
    has_counter: bool
    channels: tuple[ChannelHeader, ...]
    start_time: str | None = None
    stu_id: str | None = None
    sth_id: str | None = None
    sampling_frequency: float | None = None
    adc_reference_voltage: str | None = None
    adc_prescaler: int | None = None
    adc_acquisition_time: int | None = None
    adc_oversample_rate: int | None = None
    pre_metadata: str | None = None
    post_metadata: str | None = None
    additional_data: str | None = None
    quality: QualityHeader | None = None
    preprocessed: PreprocessedHeader | None = None

    @property
    def channel_count(self) -> int:
        """Number of channels with data (0 for a source without rows), like `Source.channel_count`."""
        return len(self.channels) if self.row_count > 0 else 0

    def channel(self, slot: str) -> ChannelHeader:
        """The channel `slot` (`channel1`, ...). Raises `KeyError` if the source has none of that name."""
        for channel in self.channels:
            if channel.slot == slot:
                return channel
        raise KeyError(slot)

    def _own_sampling_frequency(self) -> float | None:
        if self.sampling_frequency is not None:
            return float(self.sampling_frequency)
        legacy = legacy_tdms_section(self.post_metadata)
        if legacy is not None and "sampling_frequency" in legacy:
            return float(legacy["sampling_frequency"])
        return None

    def total_sampling_frequency(self) -> tuple[float, FrequencySource]:
        """The ADC's total sampling frequency in Hz and where it came from, as `Source.total_sampling_frequency`
        computes it. Raises `ValueError` for incomplete or invalid ADC settings."""
        own = self._own_sampling_frequency()
        if own is not None:
            return own * max(self.channel_count, 1), "hardware"
        settings = (self.adc_prescaler, self.adc_acquisition_time, self.adc_oversample_rate)
        if all(value is None for value in settings):
            prescaler, acquisition_time, oversample_rate = DEFAULT_ADC_SETTINGS
            source: FrequencySource = "default"
        elif any(value is None for value in settings):
            raise ValueError(
                "incomplete ADC settings: adc_prescaler, adc_acquisition_time and "
                f"adc_oversample_rate must all be set or all be absent, got {settings}"
            )
        else:
            prescaler, acquisition_time, oversample_rate = (int(value) for value in settings)  # type: ignore[arg-type]
            source = "hardware"
        if prescaler < 0 or acquisition_time < 0 or oversample_rate <= 0:
            raise ValueError(
                "invalid ADC settings: need adc_prescaler >= 0, adc_acquisition_time >= 0 "
                f"and adc_oversample_rate > 0, got {(prescaler, acquisition_time, oversample_rate)}"
            )
        return ADC_CLOCK_HZ / ((prescaler + 1) * (acquisition_time + 13) * oversample_rate), source

    def channel_sampling_frequency(self) -> tuple[float, FrequencySource]:
        """The per-channel sampling frequency in Hz and where it came from, as
        `Source.channel_sampling_frequency` computes it. Raises `ValueError` for a source without channels or
        with incomplete or invalid ADC settings."""
        own = self._own_sampling_frequency()
        if own is not None:
            return own, "hardware"
        if self.channel_count == 0:
            raise ValueError("recording has no channels to split the sampling frequency across")
        total, source = self.total_sampling_frequency()
        return total / self.channel_count, source

    def to_dict(self) -> dict[str, Any]:
        """The header as a JSON-encodable dict, with the computed `channel_sampling_frequency` and
        `sampling_frequency_source` (`None` if they can't be computed, see `channel_sampling_frequency`)."""
        result = _plain(self)
        try:
            frequency, origin = self.channel_sampling_frequency()
        except ValueError:
            result["channel_sampling_frequency"], result["sampling_frequency_source"] = None, None
        else:
            result["channel_sampling_frequency"], result["sampling_frequency_source"] = frequency, origin
        return result


@dataclass(frozen=True)
class DatasetHeader:
    """A computation (`DerivedDataset`) without its values: `key` (its path below `/computations/`), shape,
    dtype, the attributes the schema knows (`source` is the source it belongs to, `None` for the recording as a
    whole) and every attribute of the dataset as JSON-safe values (`attributes`)."""

    key: str
    shape: tuple[int, ...]
    dtype: str
    source: str | None = None
    unit: str | None = None
    produced_by: str | None = None
    produced_at: str | None = None
    params: str | None = None
    description: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepHeader:
    """A `ComputationStep` as the file has it (steps are small: this is all of it)."""

    node: str
    step_index: int
    producer: str | None = None
    params: str | None = None
    resolved_params: str | None = None
    source_node: str | None = None
    inputs: tuple[str, ...] = ()
    status: str | None = None
    error: str | None = None
    summary: str | None = None
    output_keys: tuple[str, ...] = ()
    started_at: str | None = None
    duration_s: float | None = None
    environment: str | None = None


@dataclass(frozen=True)
class PictureHeader:
    """A picture set: its name, where it is in the file, and how many images it has."""

    name: str
    path: str
    count: int


@dataclass(frozen=True)
class EmbeddedFileHeader:
    """An embedded file without its content (like `EmbeddedFileInfo`), and where it is in the file."""

    name: str
    path: str
    size: int
    mime: str
    original_name: str


@dataclass(frozen=True)
class ProvenanceHeader:
    """Where the data was read from originally (`Provenance`)."""

    source_format: str | None = None
    source_format_version: str | None = None
    reader: str | None = None
    writer: str | None = None


@dataclass(frozen=True)
class FileHeader:
    """What a file holds, without its samples.

    `file_format` is `"hdf5"` or `"tdms"`, `format_version` the file's layout (`"1.0"` ... `"1.4"`, or
    `"legacy"` for a file without one) and `schema_version` the schema version the file is of (a TDMS file without a format
    version counts as 1). `computations`, `steps`, `pictures` and `files` are empty for a file without them;
    `preserved_nodes` are the paths of nodes schema version 1 has no model for (not interpreted; schema
    version 1 drops them, `icoschema.migrate` keeps them). `pictures` and `files` are listed although schema
    version 1 doesn't read them (`icoschema.migrate` brings them along)."""

    path: str
    file_size: int
    file_format: Literal["hdf5", "tdms"]
    format_version: str
    schema_version: int
    provenance: ProvenanceHeader
    sources: tuple[SourceHeader, ...]
    computations: tuple[DatasetHeader, ...] = ()
    steps: tuple[StepHeader, ...] = ()
    pictures: tuple[PictureHeader, ...] = ()
    files: tuple[EmbeddedFileHeader, ...] = ()
    preserved_nodes: tuple[str, ...] = ()
    skipped_attributes: tuple[str, ...] = ()
    """The attributes `read_header` did not read (see `icoschema.v2.FileHeader.skipped_attributes`)."""

    def source(self, name: str) -> SourceHeader:
        """The source `name`. Raises `KeyError` if there is none of that name."""
        for source in self.sources:
            if source.name == name:
                return source
        raise KeyError(name)

    @property
    def source_names(self) -> tuple[str, ...]:
        return tuple(source.name for source in self.sources)

    def to_dict(self) -> dict[str, Any]:
        """The header as a JSON-encodable dict (each source as `SourceHeader.to_dict` gives it)."""
        result = _plain(self)
        result["sources"] = [source.to_dict() for source in self.sources]
        return result
