"""`icoschema.convert` (any file to the latest schema version, chunk by chunk) and `icoschema.compact`."""

import os
import shutil
import tracemalloc
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from test_migrate_extras import acquisition_file

import icoschema
from icoschema import migrate, v2
from icoschema.v2 import (
    BundleWriter,
    ChannelMetadata,
    LinearConversion,
    Sensor,
    SourceSpec,
)
from icoschema.v2.storage import preserved

ROOT = Path(__file__).resolve().parent
V1_FILES = sorted((ROOT / "v1" / "data").iterdir()) + [ROOT / "v1" / "test_with_sensors.hdf5"]
V2_FILES = sorted((ROOT / "v2" / "data").glob("*.hdf5")) + [ROOT / "v2" / "test_with_sensors.hdf5"]
DUAL_STU = ROOT / "test_dual_stu.tdms"
PACKETS = ROOT / "v2" / "data" / "hdf5_2.0_3ch.hdf5"  # a preprocessed table, a step and its computation
MULTI = ROOT / "v2" / "data" / "hdf5_2.0_3ch_multi.hdf5"


def reference(source: Path | str, destination: Path) -> None:
    """The file the list-based path writes: `migrate.convert_file` for schema version 1 (TDMS included),
    `DatasetBundle.from_hdf5(...).to_hdf5` for schema version 2."""
    if icoschema.schema_version_of_file(str(source)) == 1:
        migrate.convert_file(str(source), str(destination))
    else:
        v2.DatasetBundle.from_hdf5(str(source)).to_hdf5(str(destination))


def contents(path: Path | str) -> dict[str, Any]:
    """Every node of an HDF5 file by path: its kind, attributes and (datasets) dtype, shape and values."""
    found: dict[str, Any] = {}

    def attrs(obj: Any) -> dict[str, Any]:
        return {name: obj.attrs[name] for name in obj.attrs}

    with h5py.File(path, "r") as f:
        found["/"] = ("group", attrs(f))

        def visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                found[name] = ("dataset", attrs(obj), str(obj.dtype), obj.shape, obj[()])
            else:
                found[name] = ("group", attrs(obj))

        f.visititems(visit)
    return found


def assert_same_file(path: Path | str, expected: Path | str) -> None:
    """The two files have the same nodes, attributes, dtypes, shapes and values, and read the same."""
    a, b = contents(path), contents(expected)
    assert sorted(a) == sorted(b)
    for name, node in a.items():
        other = b[name]
        assert node[0] == other[0], name
        assert sorted(node[1]) == sorted(other[1]), name
        for attr, value in node[1].items():
            np.testing.assert_array_equal(np.asarray(value), np.asarray(other[1][attr]), err_msg=f"{name}@{attr}")
        if node[0] == "dataset":
            assert node[2:4] == other[2:4], name
            np.testing.assert_array_equal(node[4], other[4], err_msg=name)
    header, expected_header = icoschema.read_header(path), icoschema.read_header(expected)
    ignore = {"path": "", "file_size": 0}
    assert {**header.to_dict(), **ignore} == {**expected_header.to_dict(), **ignore}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("path", V1_FILES + V2_FILES + [DUAL_STU], ids=lambda p: p.name)
def test_every_stored_file_converts_to_what_the_list_based_path_writes(path: Path, tmp_path: Path) -> None:
    reference(path, tmp_path / "expected.hdf5")
    icoschema.convert(path, tmp_path / "streamed.hdf5")
    assert_same_file(tmp_path / "streamed.hdf5", tmp_path / "expected.hdf5")
    assert sorted(os.listdir(tmp_path)) == ["expected.hdf5", "streamed.hdf5"]  # no temporary file left


@pytest.mark.parametrize("path", [PACKETS, MULTI, DUAL_STU, V1_FILES[-1]], ids=lambda p: p.name)
def test_small_chunks_give_the_same_file(path: Path, tmp_path: Path) -> None:
    icoschema.convert(path, tmp_path / "large.hdf5")
    icoschema.convert(path, tmp_path / "small.hdf5", chunk_rows=7)
    assert_same_file(tmp_path / "small.hdf5", tmp_path / "large.hdf5")


def test_the_converted_file_reads_like_the_original(tmp_path: Path) -> None:
    out = tmp_path / "out.hdf5"
    icoschema.convert(DUAL_STU, out)
    bundle, original = icoschema.read(str(out)), icoschema.read(str(DUAL_STU))
    assert [str(name) for name in bundle.recording.sources] == [str(name) for name in original.recording.sources]
    for name, source in original.recording.sources.items():
        converted = bundle.recording.sources[name]
        np.testing.assert_array_equal(converted.timestamps, source.timestamps)
        np.testing.assert_array_equal(converted.channel1, source.channel1.astype(np.float32))
        assert converted.hardware_metadata == source.hardware_metadata
    assert icoschema.read_header(out).schema_version == 2


def test_what_the_data_acquisition_adds_is_carried(tmp_path: Path) -> None:
    """Pictures at the root, embedded files, unknown attributes and nodes, a widened sensors table."""
    path = acquisition_file(tmp_path)
    migrate.convert_file(path, str(tmp_path / "expected.hdf5"))
    icoschema.convert(path, tmp_path / "streamed.hdf5")
    assert_same_file(tmp_path / "streamed.hdf5", tmp_path / "expected.hdf5")
    bundle = icoschema.read(str(tmp_path / "streamed.hdf5"))
    assert bundle.pictures == {"post__pictures": ["aGVsbG8="]}
    assert bundle.files["notes"].content == b"text"
    assert set(bundle.preserved.nodes) >= {"pre__custom", "sensors__original"}


def file_with_extras(tmp_path: Path, source: Path = MULTI) -> str:
    """A copy of `source` with attachments and nodes this package doesn't model, one of them large."""
    path = str(tmp_path / "extras.hdf5")
    shutil.copy(source, path)
    v2.attachments.add_picture(path, "photos", ["aGVsbG8=", "d29ybGQ="])
    v2.attachments.add_file(path, "report", b"%PDF-1.4 ...", mime="application/pdf")
    with h5py.File(path, "r+") as f:
        log = f.create_group("acquisition_log")
        log.attrs["operator"] = "A"
        log.create_dataset("events", data=np.arange(3_000_000, dtype=np.float64))  # 24 MB
        log.create_dataset("names", data=np.array([b"start", b"stop"]))
        log.create_dataset("scalar", data=3.5)
        f["sources/stu1"].create_dataset("notes", data=np.array(["x", "yz"], dtype=h5py.string_dtype()))
        f["computations"].attrs["origin"] = "test"
    return path


def test_preserved_nodes_are_copied_in_pieces(tmp_path: Path) -> None:
    path = file_with_extras(tmp_path)
    reference(path, tmp_path / "expected.hdf5")
    tracemalloc.start()
    try:
        icoschema.convert(path, tmp_path / "streamed.hdf5")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert_same_file(tmp_path / "streamed.hdf5", tmp_path / "expected.hdf5")
    # the 24 MB dataset is never in memory whole: a piece of about `COPY_BYTES` at a time
    assert peak < 24_000_000, peak
    assert preserved.COPY_BYTES < 24_000_000


def test_compact_gives_back_the_space_of_removed_nodes(tmp_path: Path) -> None:
    path = str(tmp_path / "file.hdf5")
    shutil.copy(PACKETS, path)
    original = str(tmp_path / "original.hdf5")
    shutil.copy(PACKETS, original)
    values = np.random.default_rng(0).random(1_000_000)  # 8 MB that compress badly
    icoschema.append_computation(path, "big", values)
    icoschema.append_computation(path, "small", values[:10])  # so the space of "big" is not at the end
    icoschema.remove_computation(path, "big")
    icoschema.remove_computation(path, "small")
    grown = os.path.getsize(path)
    icoschema.compact(path)
    assert os.path.getsize(path) < grown - 4_000_000
    reference(original, tmp_path / "expected.hdf5")
    assert_same_file(path, tmp_path / "expected.hdf5")
    assert sorted(os.listdir(tmp_path)) == ["expected.hdf5", "file.hdf5", "original.hdf5"]


@pytest.mark.parametrize("path", [V1_FILES[0], DUAL_STU], ids=lambda p: p.name)
def test_compact_refuses_a_file_of_an_older_schema_version(path: Path, tmp_path: Path) -> None:
    copy = tmp_path / path.name
    shutil.copy(path, copy)
    with pytest.raises(ValueError, match="convert it instead"):
        icoschema.compact(copy)


# ── refusals, atomicity, progress ────────────────────────────────────────────


def test_an_existing_destination_is_not_replaced(tmp_path: Path) -> None:
    out = tmp_path / "out.hdf5"
    out.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        icoschema.convert(PACKETS, out)
    assert out.read_bytes() == b"keep me"
    assert os.listdir(tmp_path) == ["out.hdf5"]


def test_a_destination_that_appears_meanwhile_is_not_replaced(tmp_path: Path) -> None:
    out = tmp_path / "out.hdf5"

    def progress(done: int, total: int) -> None:
        if not out.exists():
            out.write_bytes(b"someone else's")

    with pytest.raises(FileExistsError):
        icoschema.convert(PACKETS, out, progress=progress)
    assert out.read_bytes() == b"someone else's"
    assert os.listdir(tmp_path) == ["out.hdf5"]


def test_a_failure_leaves_nothing(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "out.hdf5"

    def progress(done: int, total: int) -> None:
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        icoschema.convert(PACKETS, out, progress=progress)
    assert os.listdir(tmp_path / "sub") == []


def test_a_file_that_is_neither_hdf5_nor_tdms_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("not a measurement")
    with pytest.raises(ValueError, match="neither"):
        icoschema.convert(source, tmp_path / "out.hdf5")
    assert os.listdir(tmp_path) == ["notes.txt"]


def test_chunk_rows_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunk_rows"):
        icoschema.convert(PACKETS, tmp_path / "out.hdf5", chunk_rows=0)


def test_a_preprocessed_table_that_does_not_fit_is_refused_as_to_hdf5_refuses_it(tmp_path: Path) -> None:
    path = str(tmp_path / "bad.hdf5")
    shutil.copy(PACKETS, path)
    with h5py.File(path, "r+") as f:
        table = f["preprocessed"][()]
        attrs = dict(f["preprocessed"].attrs)
        del f["preprocessed"]
        f.create_dataset("preprocessed", data=table[:-1])
        f["preprocessed"].attrs.update(attrs)
    with pytest.raises(ValueError, match="grid"):
        icoschema.convert(path, tmp_path / "out.hdf5")
    assert not (tmp_path / "out.hdf5").exists()


def test_progress_counts_up_to_the_total(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []
    icoschema.convert(MULTI, tmp_path / "out.hdf5", chunk_rows=1000, progress=lambda done, total: calls.append((done, total)))
    header = icoschema.read_header(MULTI)
    total = sum(
        source.row_count
        + (source.quality.length if source.quality else 0)
        + (source.preprocessed.row_count if source.preprocessed else 0)
        for source in header.sources
    ) + sum(computation.shape[0] if computation.shape else 0 for computation in header.computations)
    assert len(calls) > 3
    assert all(seen == total for _, seen in calls)
    done = [done for done, _ in calls]
    assert done == sorted(done) and done[-1] == total


# ── memory ───────────────────────────────────────────────────────────────────


def long_recording(path: Path, rows: int) -> None:
    """A source of `rows` rows (three channels and a counter) and a computation of `rows // 10` values."""
    spec = SourceSpec(
        name="sth1",
        channels=[
            ChannelMetadata(sensor=Sensor(sensor_id=f"s{i}", unit="g"), conversion=LinearConversion(gain=0.5, offset=-3.0))
            for i in range(3)
        ],
        start_time="2026-11-14T10:00:00.000000",
        adc_prescaler=2,
        adc_acquisition_time=8,
        adc_oversample_rate=64,
        adc_reference_voltage=3.3,
    )
    rng = np.random.default_rng(0)
    with BundleWriter(str(path), [spec]) as writer:
        for start in range(0, rows, 1_000_000):
            index = np.arange(start, min(rows, start + 1_000_000))
            writer["sth1"].append(index * 105, rng.random((len(index), 3)), (index // 3) % 256)
    icoschema.append_computation(path, "rms/channel1", rng.random(rows // 10, dtype=np.float32), unit="g")


def test_a_long_recording_is_converted_with_bounded_memory(tmp_path: Path) -> None:
    rows = 5_000_000
    source = tmp_path / "long.hdf5"
    long_recording(source, rows)
    out = tmp_path / "out.hdf5"
    tracemalloc.start()
    try:
        icoschema.convert(source, out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # The table alone is 105 MB as numpy and well over 1 GB as the lists of `icoschema.read` (measured: 1.4 GB
    # of RSS for read + to_hdf5 of this file, against 0.15 GB for convert); a chunk of 262 144 rows is about 20 MB
    # with its copies.
    assert peak < 64_000_000, peak
    with icoschema.open_arrays(out) as arrays:
        converted = arrays.only_source()
        assert converted.row_count == rows
        np.testing.assert_array_equal(converted.timestamp(rows - 3), np.arange(rows - 3, rows) * 105)
        assert arrays.computations["rms/channel1"].shape == (rows // 10,)
    with icoschema.open_arrays(source) as before, icoschema.open_arrays(out) as after:
        for start, stop in ((0, 1000), (2_621_000, 2_622_000), (rows - 1000, rows)):
            for slot in ("channel1", "channel2", "channel3"):
                np.testing.assert_array_equal(
                    after.only_source().channel(slot, start, stop), before.only_source().channel(slot, start, stop)
                )
            np.testing.assert_array_equal(
                after.only_source().counter(start, stop), before.only_source().counter(start, stop)
            )


def test_convert_and_compact_take_a_file_with_a_rows_grid_table(tmp_path: Path) -> None:
    from v2.test_in_place import PREPROCESSED_ATTRS, pieces_of
    from v2.test_writer import spec

    from icoschema.v2 import BundleWriter

    path = str(tmp_path / "repeated.hdf5")
    counters = np.repeat([0, 1, 2, 2, 3, 4], 3)  # the counter cannot place the rows (runs of 3, 3, 6, 3, 3)
    index = np.arange(len(counters))
    with BundleWriter(path, [spec()]) as writer:
        writer["sth1"].append(index * 315, [(index * (n + 1)).astype(np.float32) for n in range(3)], counters)
    with v2.open_arrays(path) as arrays:
        n, channels = arrays.only_source().row_count, arrays.only_source().channels
    v2.append_preprocessed_chunks(path, pieces_of(n, channels, 7), grid="rows", **PREPROCESSED_ATTRS)

    copy_path = str(tmp_path / "copy.hdf5")
    icoschema.convert(path, copy_path)
    icoschema.compact(path)
    for each in (path, copy_path):
        with v2.open_arrays(each) as arrays:
            table = arrays.only_source().preprocessed
            assert table is not None and len(table) == 18
            assert list(table.channel("channel1", 0, 18)) == [float(j) for j in range(18)]
