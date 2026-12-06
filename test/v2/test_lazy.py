"""`read_header` and `open_arrays` of this schema version (imported as `api`), checked against the full reader
(`DatasetBundle.from_file`) on every stored file, and on files with lost packets written by the package's own
writer.

This file is version-neutral where it can be: the copy for the next schema version only needs its imports and
the few names that changed (conversions, MAC addresses) adapted."""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import tdmspy

from icoschema import v2 as api
from icoschema.v2.storage import lazy

from .synthetic_files import DATA_DIR, hdf5_name

ROOT = Path(__file__).resolve().parent
FILES = sorted(DATA_DIR.iterdir()) + [ROOT / "test_with_sensors.hdf5", ROOT.parent / "test_dual_stu.tdms"]
SLOTS = ("channel1", "channel2", "channel3")
PACKETS = DATA_DIR / hdf5_name("packets", 3)


def conversion_of(metadata) -> tuple:
    conversion = metadata.conversion
    if isinstance(conversion, api.LinearConversion):
        return ("linear", conversion.gain, conversion.offset)
    return ("none", None, None)


# ── the header ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_header_says_what_the_full_reader_reads(path: Path) -> None:
    bundle = api.DatasetBundle.from_file(str(path))
    header = api.read_header(path)

    assert header.path == str(path)
    assert header.file_size == path.stat().st_size
    assert header.file_format == ("tdms" if path.suffix == ".tdms" else "hdf5")
    assert header.format_version == bundle.provenance.source_format_version or header.file_format == "hdf5"
    assert header.source_names == tuple(str(name) for name in bundle.recording.sources)
    for source in bundle.recording.source_list():
        found = header.source(str(source.name))
        assert found.row_count == len(source.recording_data.timestamp)
        assert found.has_counter == source.has_counter
        assert found.start_time == source.recording_metadata.start_time
        assert (found.description, found.stu_mac, found.sth_mac) == (source.description, source.stu_mac, source.sth_mac)
        assert found.sampling_frequency == source.sampling_frequency
        assert found.additional_data == source.additional_data
        assert (found.pre_metadata, found.post_metadata) == (
            source.recording_metadata.pre_metadata,
            source.recording_metadata.post_metadata,
        )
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
            assert found.total_sampling_frequency() == source.total_sampling_frequency()
        table = bundle.preprocessed_for(str(source.name))
        if table is None:
            assert found.preprocessed is None
        else:
            assert found.preprocessed is not None
            assert found.preprocessed.row_count == len(table.timestamp)
            assert found.preprocessed.channel_sampling_frequency == table.channel_sampling_frequency
            assert found.preprocessed.fill_method == table.fill_method
            assert found.preprocessed.producer == table.producer
            assert found.preprocessed.channels == tuple(slot for slot in SLOTS if getattr(table, slot))

    assert {item.key: item.shape for item in header.computations} == {
        key: tuple(derived.shape) for key, derived in bundle.computations.items()
    }
    for item in header.computations:
        assert item.unit == bundle.computations[item.key].unit
    assert [(step.node, step.step_index, step.output_keys) for step in header.steps] == [
        (str(step.node), step.step_index, tuple(step.output_keys)) for step in bundle.steps
    ]
    provenance = bundle.provenance
    assert header.provenance == api.ProvenanceHeader(
        source_format=provenance.source_format,
        source_format_version=provenance.source_format_version,
        reader=provenance.reader,
        writer=provenance.writer,
    )
    assert {picture.name: picture.count for picture in header.pictures} == {
        name: len(images) for name, images in bundle.pictures.items()
    }
    assert {file.name: file.size for file in header.files} == {name: file.size for name, file in bundle.files.items()}
    # (a sensors table with extra columns is kept as `sensors__original` when written; the header doesn't say so)
    assert set(header.preserved_nodes) == {
        node for node in bundle.preserved.nodes if not node.endswith("sensors__original")
    }
    json.dumps(header.to_dict())  # JSON-encodable as it is


@pytest.mark.parametrize(
    "path", [PACKETS, DATA_DIR / hdf5_name("multi", 1), ROOT.parent / "test_dual_stu.tdms"], ids=lambda p: p.name
)
def test_the_header_reads_no_samples(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[str] = []
    dataset_getitem = h5py.Dataset.__getitem__
    channel_read = tdmspy.Channel.read

    def spy_dataset(self, args, new_dtype=None):
        read.append(self.name)
        return dataset_getitem(self, args, new_dtype=new_dtype)

    def spy_channel(self, *args, **kwargs):
        read.append(self.name)
        return channel_read(self, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy_dataset)
    monkeypatch.setattr(tdmspy.Channel, "read", spy_channel)
    api.read_header(path)
    # only the sensors tables (HDF5) and the quality channels (TDMS, small) are read
    assert all(name.endswith("/sensors") or name == "signalQuality" for name in read), read


def test_the_header_as_a_dict() -> None:
    header = api.read_header(PACKETS)
    data = header.to_dict()
    source = data["sources"][0]
    assert source["row_count"] == 10_000 and source["has_counter"] is True
    assert source["channels"][0]["sensor"]["name"] == "Sensor 1"
    assert source["channels"][0]["conversion"] == {"kind": "linear", "gain": 2.0, "offset": -10.0}
    assert source["channel_sampling_frequency"] == pytest.approx(9523.809523809524 / 3)
    assert source["sampling_frequency_source"] == "default"
    assert source["preprocessed"]["channels"] == ["channel1", "channel2", "channel3"]
    assert data["computations"][0]["key"] == "rms/ch1" and data["computations"][0]["shape"] == [2]
    assert data["steps"][0]["node"] == "rms"
    assert json.loads(json.dumps(data)) == data


def test_pictures_files_and_unknown_nodes_are_listed(tmp_path: Path) -> None:
    path = tmp_path / "file.hdf5"
    shutil.copy(PACKETS, path)
    api.attachments.add_picture(str(path), "post__pictures", ["aGVsbG8=", "d29ybGQ="])
    api.attachments.add_file(str(path), "report", b"abc", mime="application/pdf", original_name="Report 1.pdf")
    with h5py.File(path, "a") as f:
        f.create_group("extra").create_dataset("thing", data=np.arange(3))
        f["steps"].create_group("broken").attrs["step_index"] = 5  # no producer: malformed

    header = api.read_header(path)
    assert header.pictures == (api.PictureHeader("post__pictures", "pictures/post__pictures", 2),)
    assert header.files == (api.EmbeddedFileHeader("report", "files/report", 3, "application/pdf", "Report 1.pdf"),)
    assert {"extra", "steps/broken"} <= set(header.preserved_nodes)
    assert [step.node for step in header.steps] == ["rms"]
    assert set(header.preserved_nodes) == set(api.DatasetBundle.from_hdf5(str(path)).preserved.nodes)


def test_a_file_of_another_schema_version_is_refused() -> None:
    old = ROOT.parent / "v1" / "data" / "hdf5_1.4_1ch.hdf5"
    with pytest.raises(ValueError, match="schema version 1"):
        api.read_header(old)
    with pytest.raises(ValueError, match="schema version 1"):
        api.open_arrays(old)


def test_a_file_that_is_neither_hdf5_nor_tdms_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.txt"
    path.write_text("hello")
    with pytest.raises(ValueError, match="neither an HDF5 nor a TDMS file"):
        api.read_header(path)


# ── the arrays ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_the_arrays_are_the_values_of_the_full_reader(path: Path) -> None:
    bundle = api.DatasetBundle.from_file(str(path))
    with api.open_arrays(path) as arrays:
        assert arrays.header == api.read_header(path)
        assert list(arrays.sources) == [str(name) for name in bundle.recording.sources]
        for source in bundle.recording.source_list():
            lazy_source = arrays[str(source.name)]
            assert len(lazy_source) == source.timestamps.size
            np.testing.assert_array_equal(lazy_source.timestamp(), source.timestamps)
            if source.has_counter:
                np.testing.assert_array_equal(lazy_source.counter(), source.counter)
            else:
                assert "counter" not in lazy_source.columns
            for slot in lazy_source.channels:
                full = getattr(source, slot)
                np.testing.assert_array_equal(np.asarray(lazy_source.channel(slot), dtype=np.float64), full)
                streamed = np.concatenate([lazy_source.channel(slot, a, b) for a, b in lazy_source.chunks(777)])
                np.testing.assert_array_equal(streamed.astype(np.float64), full)
            if source.quality is not None:
                np.testing.assert_array_equal(lazy_source.quality(), np.asarray(source.quality.values))
            np.testing.assert_array_equal(lazy_source.sample_index(), source.sample_index())
            np.testing.assert_array_equal(lazy_source.filled_mask(), source.filled_mask())
            assert lazy_source.grid_length() == source.filled_mask().size
            assert lazy_source.rows_per_packet() == source.rows_per_packet()
            assert lazy_source.signal_loss_percentage() == pytest.approx(source.signal_loss_percentage)
            assert lazy_source.signal_loss_measured() == source.signal_loss_measured
            table = bundle.preprocessed_for(str(source.name))
            if table is None:
                assert lazy_source.preprocessed is None
            else:
                assert lazy_source.preprocessed is not None
                np.testing.assert_array_equal(lazy_source.preprocessed.timestamp(), table.timestamp)
                for slot in lazy_source.preprocessed.header.channels:
                    np.testing.assert_array_equal(
                        lazy_source.preprocessed.channel(slot).astype(np.float64), getattr(table, slot)
                    )
        assert set(arrays.computations) == set(bundle.computations)
        for key, derived in bundle.computations.items():
            computation = arrays.computations[key]
            assert computation.shape == tuple(derived.shape)
            np.testing.assert_array_equal(computation.read().ravel(), np.asarray(derived.values))
            if computation.shape:
                np.testing.assert_array_equal(computation.read(1, 2), computation.read()[1:2])
    assert arrays.closed


def test_slices_are_clamped_and_never_negative() -> None:
    with api.open_arrays(PACKETS) as arrays:
        source = arrays.only_source()
        assert source.channel(1, 9_990, 20_000).shape == (10,)
        assert source.channel(1, 20_000, 30_000).shape == (0,)
        assert source.channel(1, 5, 3).shape == (0,)
        assert source.sample_index(10_000).shape == (0,)
        with pytest.raises(ValueError, match="negative"):
            source.channel(1, -1, 5)
        with pytest.raises(KeyError):
            source.channel(4)
        with pytest.raises(KeyError):
            arrays["nope"]


def test_a_source_without_counter_or_quality_says_so() -> None:
    with api.open_arrays(DATA_DIR / hdf5_name("multi", 1)) as arrays:
        with pytest.raises(ValueError, match="several|2 sources"):
            arrays.only_source()
        first, second = arrays["stu1"], arrays["stu2"]
        with pytest.raises(ValueError, match="no quality"):
            first.quality()
        with pytest.raises(KeyError):
            second.counter()
        assert second.rows_per_packet() == 1
        np.testing.assert_array_equal(second.sample_index(5, 8), [5, 6, 7])
        assert not second.filled_mask(0, 100).any()


# ── the sample grid with lost packets, in chunks ─────────────────────────────


def counter_with_losses(packets: int, rows_per_packet: int, lost: set[int]) -> list[int]:
    return [packet % 256 for packet in range(packets) if packet not in lost for _ in range(rows_per_packet)]


def write(path: Path, counter: list[int]) -> None:
    channel = api.ChannelMetadata(sensor=api.Sensor(name="s", unit="g"), conversion=api.NoConversion())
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


@pytest.mark.parametrize("scan_rows", [7, 64, 1000, lazy.SCAN_ROWS])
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
        assert lazy_source.grid_length() == mask.size
        np.testing.assert_array_equal(lazy_source.sample_index(), index)
        for start, stop in [(0, 1), (1, 2), (5, 50), (6, 7), (63, 65), (100, 2000), (rows - 3, rows), (rows, rows)]:
            np.testing.assert_array_equal(lazy_source.sample_index(start, stop), index[start:stop])
        streamed = np.concatenate([lazy_source.sample_index(a, b) for a, b in lazy_source.chunks(97)])
        np.testing.assert_array_equal(streamed, index)
        np.testing.assert_array_equal(lazy_source.filled_mask(), mask)
        size = mask.size
        for start, stop in [(0, 1), (0, 30), (15, 40), (890, 1000), (5000, 6000), (size - 5, size), (size, size)]:
            np.testing.assert_array_equal(lazy_source.filled_mask(start, stop), mask[start:stop])
        streamed_mask = np.concatenate([lazy_source.filled_mask(a, min(a + 101, size)) for a in range(0, size, 101)])
        np.testing.assert_array_equal(streamed_mask, mask)


def test_packets_of_different_sizes_raise_like_the_full_reader(tmp_path: Path) -> None:
    path = tmp_path / "odd.hdf5"
    write(path, [0, 0, 1, 1, 1, 2, 2, 3])
    source = api.DatasetBundle.from_hdf5(str(path)).recording.only_source()
    with pytest.raises(ValueError, match="inconsistent rows per packet"):
        source.sample_index()
    with api.open_arrays(path) as arrays, pytest.raises(ValueError, match="inconsistent rows per packet"):
        arrays.only_source().sample_index()
