"""`read_header` and `open_arrays` of this schema version (imported as `api`), checked against the full reader
(`DatasetBundle.from_file`) on every stored file, and on files with lost packets written by the package's own
writer.

This file is version-neutral where it can be: the copy for the next schema version only needs its imports and
the few names that changed (compensations, ids) adapted."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from icoschema import v1 as api
from icoschema.v1.storage import lazy

from .synthetic_files import DATA_DIR, hdf5_name

ROOT = Path(__file__).resolve().parent
FILES = sorted(DATA_DIR.iterdir()) + [ROOT / "test_with_sensors.hdf5", ROOT.parent / "test_dual_stu.tdms"]
SLOTS = ("channel1", "channel2", "channel3")
WITH_STEPS = DATA_DIR / hdf5_name("1.2", 3)


def conversion_of(metadata) -> tuple:
    compensation = metadata.compensations[0]
    if isinstance(compensation, api.LinearConversion):
        return ("linear", compensation.gain, compensation.offset)
    return ("none", None, None)


# ── the header ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_header_says_what_the_full_reader_reads(path: Path) -> None:
    bundle = api.DatasetBundle.from_file(str(path))
    header = api.read_header(path)

    assert header.path == str(path)
    assert header.file_size == path.stat().st_size
    assert header.file_format == ("tdms" if path.suffix == ".tdms" else "hdf5")
    assert header.schema_version == 1
    assert header.source_names == tuple(str(name) for name in bundle.recording.sources)
    for source in bundle.recording.source_list():
        found = header.source(str(source.name))
        assert found.row_count == len(source.recording_data.timestamp)
        assert found.has_counter == source.has_counter
        assert found.start_time == source.recording_metadata.start_time
        assert (found.stu_id, found.sth_id) == (source.stu_id, source.sth_id)
        assert found.sampling_frequency == source.sampling_frequency
        assert found.additional_data == source.additional_data
        hardware = source.hardware_metadata
        assert (
            found.adc_reference_voltage,
            found.adc_prescaler,
            found.adc_acquisition_time,
            found.adc_oversample_rate,
        ) == (
            hardware.adc_reference_voltage,
            hardware.adc_prescaler,
            hardware.adc_acquisition_time,
            hardware.adc_oversample_rate,
        )
        assert [channel.slot for channel in found.channels] == [
            slot for slot in SLOTS if getattr(source.recording_data, slot)
        ]
        for channel in found.channels:
            metadata = getattr(hardware, f"{channel.slot}_metadata")
            sensor = metadata.sensor
            assert channel.sensor == api.SensorHeader(
                sensor_id=sensor.sensor_id,
                sensor_type=sensor.sensor_type,
                name=sensor.name,
                unit=sensor.unit,
                dimension=sensor.dimension,
                phys_min=sensor.phys_min,
                phys_max=sensor.phys_max,
                volt_min=sensor.volt_min,
                volt_max=sensor.volt_max,
            )
            assert (channel.conversion.kind, channel.conversion.gain, channel.conversion.offset) == conversion_of(
                metadata
            )
        if source.quality is None:
            assert found.quality is None
        else:
            assert found.quality == api.QualityHeader(len(source.quality.values), source.quality.sampling_frequency)
        try:
            expected = source.channel_sampling_frequency()
        except ValueError:
            with pytest.raises(ValueError):
                found.channel_sampling_frequency()
        else:
            assert found.channel_sampling_frequency() == expected
        table = bundle.preprocessed_for(str(source.name))
        if table is None:
            assert found.preprocessed is None
        else:
            assert found.preprocessed is not None
            assert found.preprocessed.row_count == len(table.timestamp)
            assert found.preprocessed.channel_sampling_frequency == table.channel_sampling_frequency

    assert {item.key: item.shape for item in header.computations} == {
        key: tuple(derived.shape) for key, derived in bundle.computations.items()
    }
    assert [(step.node, step.step_index) for step in header.steps] == [
        (str(step.node), step.step_index) for step in bundle.steps
    ]
    provenance = bundle.provenance
    assert header.provenance == api.ProvenanceHeader(
        source_format=provenance.source_format,
        source_format_version=provenance.source_format_version,
        reader=provenance.reader,
        writer=provenance.writer,
    )
    json.dumps(header.to_dict())  # JSON-encodable as it is


def test_the_header_of_a_file_with_steps() -> None:
    header = api.read_header(WITH_STEPS)
    assert header.format_version == "1.2"
    (source,) = header.sources
    assert source.channels[0].sensor.phys_max == 100.0
    assert source.channels[0].conversion == api.ConversionHeader("none")  # the file says "converted"
    assert source.channels[0].stored_scaling == (1.0, 0.0)
    assert [step.node for step in header.steps] == ["rms"]
    assert header.computations[0].key == "rms/ch1"


def test_what_version_1_does_not_read_is_listed(tmp_path: Path) -> None:
    path = tmp_path / "file.hdf5"
    path.write_bytes(WITH_STEPS.read_bytes())
    with h5py.File(path, "a") as f:
        f.create_dataset("post__pictures", data=np.array([b"aGVsbG8=", b"d29ybGQ="]))
        f.create_group("embedded_files").create_dataset("report", data=np.frombuffer(b"abc", dtype=np.uint8))
        f.create_group("extra")
    header = api.read_header(path)
    assert header.pictures == (api.PictureHeader("post__pictures", "post__pictures", 2),)
    assert [(file.name, file.path, file.size) for file in header.files] == [("report", "embedded_files/report", 3)]
    assert "extra" in header.preserved_nodes


def test_a_file_of_another_schema_version_is_refused() -> None:
    newer = ROOT.parent / "v2" / "data" / "hdf5_2.0_1ch.hdf5"
    if not newer.exists():  # (in a copy of this file for the next schema version)
        pytest.skip("no file of a newer schema version")
    with pytest.raises(ValueError, match="Unsupported"):
        api.read_header(newer)


# ── the arrays ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_arrays_are_the_values_of_the_full_reader(path: Path) -> None:
    bundle = api.DatasetBundle.from_file(str(path))
    with api.open_arrays(path) as arrays:
        assert arrays.header == api.read_header(path)
        for source in bundle.recording.source_list():
            lazy_source = arrays[str(source.name)]
            assert len(lazy_source) == source.timestamps.size
            np.testing.assert_array_equal(lazy_source.timestamp(), source.timestamps)
            if source.has_counter:
                np.testing.assert_array_equal(lazy_source.counter(), source.counter)
            for slot in lazy_source.channels:
                full = getattr(source, slot)
                np.testing.assert_array_equal(np.asarray(lazy_source.channel(slot), dtype=np.float64), full)
                streamed = np.concatenate([lazy_source.channel(slot, a, b) for a, b in lazy_source.chunks(777)])
                np.testing.assert_array_equal(streamed.astype(np.float64), full)
            if source.quality is not None:
                np.testing.assert_array_equal(lazy_source.quality(), np.asarray(source.quality.values))
            np.testing.assert_array_equal(lazy_source.sample_index(), source.sample_index())
            np.testing.assert_array_equal(lazy_source.filled_mask(), source.filled_mask())
            assert lazy_source.rows_per_packet() == source.rows_per_packet()
            assert lazy_source.signal_loss_percentage() == pytest.approx(source.signal_loss_percentage)
            table = bundle.preprocessed_for(str(source.name))
            if table is not None:
                assert lazy_source.preprocessed is not None
                np.testing.assert_array_equal(lazy_source.preprocessed.timestamp(), table.timestamp)
                np.testing.assert_array_equal(
                    lazy_source.preprocessed.channel(1).astype(np.float64), table.channel1
                )
        for key, derived in bundle.computations.items():
            np.testing.assert_array_equal(arrays.computations[key].read().ravel(), np.asarray(derived.values))
    assert arrays.closed


# ── the sample grid with lost packets, in chunks ─────────────────────────────


def counter_with_losses(packets: int, rows_per_packet: int, lost: set[int]) -> list[int]:
    return [packet % 256 for packet in range(packets) if packet not in lost for _ in range(rows_per_packet)]


def write(path: Path, counter: list[int]) -> None:
    channel = api.ChannelMetadata(sensor=api.Sensor(name="s", unit="g"), compensations=[api.NoConversion(order=0)])
    rows = len(counter)
    source = api.Source(
        name="source1",
        hardware_metadata=api.HardwareMetadata(channel1_metadata=channel),
        recording_metadata=api.RecordingMetadata(start_time="2026-03-04T05:06:07"),
        recording_data=api.RecordingData(
            timestamp=list(range(0, 100 * rows, 100)), counter=counter, channel1=[float(i) for i in range(rows)]
        ),
    )
    api.DatasetBundle(recording=api.Recording(sources=[source])).to_hdf5(str(path))


LOST = {0, 5, 6, 7, 100, *range(300, 311), 999, 1500, *range(1700, 1950), 2999}


@pytest.mark.parametrize("scan_rows", [7, 1000, lazy.SCAN_ROWS])
@pytest.mark.parametrize("rows_per_packet", [1, 3])
def test_the_grid_of_a_recording_with_lost_packets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scan_rows: int, rows_per_packet: int
) -> None:
    monkeypatch.setattr(lazy, "SCAN_ROWS", scan_rows)
    path = tmp_path / "lossy.hdf5"
    write(path, counter_with_losses(3000, rows_per_packet, LOST))
    source = api.DatasetBundle.from_hdf5(str(path)).recording.only_source()
    index, mask = source.sample_index(), source.filled_mask()

    with api.open_arrays(path) as arrays:
        lazy_source = arrays.only_source()
        rows = len(lazy_source)
        assert lazy_source.rows_per_packet() == source.rows_per_packet() == rows_per_packet
        assert lazy_source.signal_loss_percentage() == pytest.approx(source.signal_loss_percentage)
        for start, stop in [(0, 1), (5, 50), (63, 65), (100, 2000), (rows - 3, rows)]:
            np.testing.assert_array_equal(lazy_source.sample_index(start, stop), index[start:stop])
        size = mask.size
        assert lazy_source.grid_length() == size
        for start, stop in [(0, 30), (15, 40), (890, 1000), (size - 5, size)]:
            np.testing.assert_array_equal(lazy_source.filled_mask(start, stop), mask[start:stop])
