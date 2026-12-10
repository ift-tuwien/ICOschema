"""Computations, steps and preprocessed tables written into a file on disk, in place (`in_place.py`)."""

import itertools
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import tracemalloc
from pathlib import Path

import h5py
import numpy as np
import pytest

import icoschema
from icoschema import v2
from icoschema.v2 import ComputationStep, DatasetBundle
from icoschema.v2.model.dataset_bundle import validate_preprocessed
from icoschema.v2.storage import in_place
from icoschema.v2.storage.hdf5 import STAGING_GROUP

from .synthetic_files import DATA_DIR, hdf5_name

PACKETS = DATA_DIR / hdf5_name("packets", 3)  # one source, a preprocessed table, the step "rms" -> "rms/ch1"
WAVEFORM = DATA_DIR / hdf5_name("waveform", 1)  # one source without a counter, no preprocessed table
MULTI = DATA_DIR / hdf5_name("multi", 3)  # stu1 (with a preprocessed table) and stu2 (waveform)
V1 = Path(__file__).resolve().parents[1] / "v1" / "data" / "hdf5_1.4_1ch.hdf5"


def copy(tmp_path: Path, source: Path, name: str = "file.hdf5") -> str:
    target = tmp_path / name
    shutil.copy(source, target)
    return str(target)


def step(node: str, *outputs: str, **fields) -> ComputationStep:
    return ComputationStep(node=node, step_index=0, producer="test", output_keys=list(outputs), **fields)


def names(path: str) -> list[str]:
    with h5py.File(path, "r") as f:
        return list(f)


def same_bundle(path: str, original: Path) -> None:
    """The file reads as `original` does (nothing was added, nothing lost)."""
    bundle, before = DatasetBundle.from_hdf5(path), DatasetBundle.from_hdf5(str(original))
    assert bundle.computations == before.computations
    assert bundle.steps == before.steps
    assert bundle.preprocessed_tables == before.preprocessed_tables
    assert bundle.preserved == before.preserved
    assert STAGING_GROUP not in names(path)


# ── append_computation ───────────────────────────────────────────────────────


def test_a_computation_round_trips_through_every_reader(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    v2.append_computation(
        path,
        "stft/channel1/magnitude",
        values,
        unit="g",
        produced_by="stft",
        produced_at="2026-12-04T10:00:00",
        params='{"window": 4}',
        description="STFT",
        source="source1",
    )

    derived = DatasetBundle.from_hdf5(path).computations["stft/channel1/magnitude"]
    assert (derived.shape, derived.dtype, derived.values) == ([2, 3, 4], "float32", values.ravel().tolist())
    assert (derived.unit, derived.produced_by, derived.produced_at) == ("g", "stft", "2026-12-04T10:00:00")
    assert (derived.params, derived.description) == ('{"window": 4}', "STFT")

    header = v2.read_header(path)
    found = {c.key: c for c in header.computations}["stft/channel1/magnitude"]
    assert (found.shape, found.dtype, found.source, found.unit) == ((2, 3, 4), "float32", "source1", "g")
    assert header.preserved_nodes == ()
    with v2.open_arrays(path) as arrays:
        np.testing.assert_array_equal(arrays.computations["stft/channel1/magnitude"].read(1, 2), values[1:2])

    with h5py.File(path, "r") as f:
        ds = f["computations/stft/channel1/magnitude"]
        assert ds.compression == "gzip" and ds.shuffle
        assert STAGING_GROUP not in f


def test_the_same_file_as_to_hdf5_writes(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    values = np.linspace(0, 1, 10)
    v2.append_computation(path, "fft/ch1", values, unit="g")
    v2.append_step(path, step("fft", "fft/ch1", source_node="source1"))

    bundle = DatasetBundle.from_hdf5(str(PACKETS))
    derived = v2.DerivedDataset(key="fft/ch1", values=values.tolist(), shape=[10], dtype="float64", unit="g")
    expected = bundle.with_computation("fft/ch1", derived).with_step(step("fft", "fft/ch1", source_node="source1"))
    written = str(tmp_path / "written.hdf5")
    expected.to_hdf5(written)
    a, b = DatasetBundle.from_hdf5(path), DatasetBundle.from_hdf5(written)
    assert a.computations == b.computations and a.steps == b.steps


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int64", "float16", "float64"])
def test_numeric_dtypes_are_kept(tmp_path: Path, dtype: str) -> None:
    path = copy(tmp_path, PACKETS)
    v2.append_computation(path, "x", np.ones(3, dtype=dtype))
    assert DatasetBundle.from_hdf5(path).computations["x"].dtype == dtype


def test_values_the_reader_cannot_read_back_are_refused(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    for values in (np.array([1 + 2j]), np.array(["a"]), np.float32(1.0), np.zeros((0, 3))):
        with pytest.raises(ValueError, match="computation 'x' has"):
            v2.append_computation(path, "x", values)
    same_bundle(path, PACKETS)


def test_keys_are_checked(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    for bad in ("", "/a", "a/", "a//b", ".a", "a/.b"):
        with pytest.raises(ValueError, match="'/'-separated names"):
            v2.append_computation(path, bad, np.ones(2))
    with pytest.raises(ValueError, match="below the computation 'rms/ch1'"):
        v2.append_computation(path, "rms/ch1/more", np.ones(2))
    with pytest.raises(ValueError, match="group of other computations"):
        v2.append_computation(path, "rms", np.ones(2), overwrite=True)
    with pytest.raises(KeyError, match="no such source"):
        v2.append_computation(path, "x", np.ones(2), source="nope")
    with pytest.raises(TypeError, match="params must be a str"):
        v2.append_computation(path, "x", np.ones(2), params={"a": 1})  # type: ignore[arg-type]
    same_bundle(path, PACKETS)


def test_an_existing_computation_is_replaced_only_with_overwrite(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    with pytest.raises(ValueError, match="already exists"):
        v2.append_computation(path, "rms/ch1", np.array([9.0]))
    same_bundle(path, PACKETS)
    v2.append_computation(path, "rms/ch1", np.array([9.0, 8.0]), overwrite=True)
    bundle = DatasetBundle.from_hdf5(path)
    assert bundle.computations["rms/ch1"].values == [9.0, 8.0]
    assert [str(s.node) for s in bundle.steps] == ["rms"]  # its step still finds it


def test_an_exception_while_writing_leaves_the_file_as_it_was(tmp_path: Path, monkeypatch) -> None:
    path = copy(tmp_path, PACKETS)

    def fail(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(in_place, "_write_derived_attrs", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        v2.append_computation(path, "rms/ch1", np.ones(5), overwrite=True)
    with pytest.raises(RuntimeError, match="disk full"):
        v2.append_computation(path, "new/key", np.ones(5))
    same_bundle(path, PACKETS)


def test_a_failure_while_the_new_node_is_moved_in_keeps_the_old_one(tmp_path: Path, monkeypatch) -> None:
    """Overwriting moves the old node aside instead of deleting it first, and back if the move fails."""
    path = copy(tmp_path, PACKETS)
    before = DatasetBundle.from_hdf5(path).computations["rms/ch1"].values
    real_move = h5py.Group.move

    def move(self, source, dest):
        if source.startswith(f"/{STAGING_GROUP}/") and not source.endswith(".replaced"):
            raise OSError("the move failed")
        return real_move(self, source, dest)

    monkeypatch.setattr(h5py.Group, "move", move)
    with pytest.raises(OSError, match="the move failed"):
        v2.append_computation(path, "rms/ch1", np.ones(5), overwrite=True)
    monkeypatch.undo()
    assert DatasetBundle.from_hdf5(path).computations["rms/ch1"].values == before
    same_bundle(path, PACKETS)


# ── append_computation_chunks ────────────────────────────────────────────────


def test_pieces_are_written_frame_by_frame(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    frames = [np.full(5, i, dtype=np.float32) for i in range(7)]
    shape = v2.append_computation_chunks(path, "stft", (frame[np.newaxis] for frame in frames), unit="g")
    assert shape == (7, 5)
    shape = v2.append_computation_chunks(
        path, "stft2", [np.ones((3, 2)), np.zeros((1, 2))], shape=(4, 2), dtype="float32"
    )
    assert shape == (4, 2)

    bundle = DatasetBundle.from_hdf5(path)
    assert bundle.computations["stft"].shape == [7, 5] and bundle.computations["stft"].unit == "g"
    assert bundle.computations["stft"].values == np.stack(frames).ravel().tolist()
    assert (bundle.computations["stft2"].shape, bundle.computations["stft2"].dtype) == ([4, 2], "float32")
    with v2.open_arrays(path) as arrays:
        np.testing.assert_array_equal(arrays.computations["stft"].read(2, 4), np.stack(frames[2:4]))


@pytest.mark.parametrize(
    ("pieces", "shape", "message"),
    [
        ([], None, "no pieces"),
        ([np.ones((2, 3)), np.ones((2, 4))], None, "doesn't fit"),
        ([np.ones((2, 3))], (3, 3), "needs 3"),
        ([np.ones((2, 3)), np.ones((2, 3))], (3, 3), "more than the 3 rows"),
        ([np.ones((2, 3))], (2, 4), "doesn't fit"),
        ([np.float64(1.0)], None, "axis of rows"),
        ([np.zeros((0, 3))], None, "at least one axis and one value"),
    ],
)
def test_pieces_that_do_not_fit_leave_nothing(tmp_path: Path, pieces, shape, message) -> None:
    path = copy(tmp_path, PACKETS)
    with pytest.raises(ValueError, match=message):
        v2.append_computation_chunks(path, "stft", iter(pieces), shape=shape)
    same_bundle(path, PACKETS)


def test_an_iterator_that_raises_leaves_nothing(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)

    def frames():
        yield np.ones((100, 4))
        yield np.ones((100, 4))
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        v2.append_computation_chunks(path, "stft", frames())
    same_bundle(path, PACKETS)


# ── memory ───────────────────────────────────────────────────────────────────


def test_a_large_array_is_not_turned_into_python_objects(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    values = np.random.default_rng(0).random(5_000_000, dtype=np.float32)  # 20 MB
    tracemalloc.start()
    try:
        v2.append_computation(path, "big", values)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # A list of 5 million floats alone is more than 150 MB; numpy copies of the array would be 20 MB each.
    assert peak < values.nbytes, peak
    with v2.open_arrays(path) as arrays:
        np.testing.assert_array_equal(arrays.computations["big"].read(4_999_990), values[4_999_990:])


def test_pieces_need_memory_for_one_piece(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    piece_rows = 250_000  # 1 MB of float32, 20 pieces

    def pieces():
        for i in range(20):
            yield np.full(piece_rows, i, dtype=np.float32)

    tracemalloc.start()
    try:
        v2.append_computation_chunks(path, "big", pieces())
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5 * piece_rows * 4, peak  # a few pieces at most, not the 20 MB of the whole
    with v2.open_arrays(path) as arrays:
        assert arrays.computations["big"].shape == (20 * piece_rows,)
        assert arrays.computations["big"].read(19 * piece_rows, 19 * piece_rows + 1)[0] == 19


# ── append_step / remove_step / remove_computation ──────────────────────────


def test_steps_get_the_next_free_index(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    v2.append_computation(path, "a/x", np.ones(2))
    v2.append_computation(path, "b/x", np.ones(2))
    written = v2.append_step(path, step("a", "a/x", status="ok", duration_s=1.5, inputs=["source1"]))
    assert written.step_index == 1
    assert v2.append_step(path, step("b", "b/x", source_node="a")).step_index == 2
    assert v2.append_step(path, step("c"), step_index=10).step_index == 10

    bundle = DatasetBundle.from_hdf5(path)
    assert [(str(s.node), s.step_index) for s in bundle.steps] == [("rms", 0), ("a", 1), ("b", 2), ("c", 3)]
    a = bundle.steps[1]
    assert (str(a.status), a.duration_s, a.inputs, a.output_keys) == ("ok", 1.5, ["source1"], ["a/x"])
    assert bundle.source_of("b") == "source1"
    assert [s.node for s in v2.read_header(path).steps] == ["rms", "a", "b", "c"]


def test_a_step_is_checked_against_the_file(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    with pytest.raises(ValueError, match="missing from computations"):
        v2.append_step(path, step("fft", "fft/ch1"))
    for node in ("a/b", ".a", "preprocessed", "preprocessed:source1", "source1"):
        with pytest.raises(ValueError, match="must be non-empty|reserved"):
            v2.append_step(path, step(node))
    with pytest.raises(ValueError, match="no such source"):
        v2.append_step(path, step("x", source_node="preprocessed:nope"))
    with pytest.raises(ValueError, match="already exists"):
        v2.append_step(path, step("rms", "rms/ch1"))
    same_bundle(path, PACKETS)


def test_overwriting_a_step_keeps_its_place(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    v2.append_step(path, step("later"))
    v2.append_step(path, step("rms", "rms/ch1", summary="again"), overwrite=True)
    bundle = DatasetBundle.from_hdf5(path)
    assert [str(s.node) for s in bundle.steps] == ["rms", "later"]
    assert bundle.steps[0].summary == "again"


def test_a_failed_step_write_leaves_no_step(tmp_path: Path, monkeypatch) -> None:
    path = copy(tmp_path, PACKETS)
    v2.append_computation(path, "fft/ch1", np.ones(3))

    def half(group, written):
        group.attrs["step_index"] = written.step_index
        group.attrs["producer"] = written.producer  # a readable step without its output_keys, if it were kept
        raise RuntimeError("interrupted")

    monkeypatch.setattr(in_place, "_write_step_attrs", half)
    with pytest.raises(RuntimeError, match="interrupted"):
        v2.append_step(path, step("fft", "fft/ch1"))
    with h5py.File(path, "r") as f:
        assert list(f["steps"]) == ["rms"] and STAGING_GROUP not in f


def test_remove_step_removes_its_outputs(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    v2.append_computation(path, "fft/ch1", np.ones(3))
    v2.append_computation(path, "fft/ch2", np.ones(3))
    v2.append_step(path, step("fft", "fft/ch1", "fft/ch2"))
    v2.append_step(path, step("other", "fft/ch2"))

    v2.remove_step(path, "fft")
    bundle = DatasetBundle.from_hdf5(path)
    assert set(bundle.computations) == {"rms/ch1", "fft/ch2"}  # fft/ch2 is still an output of "other"
    assert [str(s.node) for s in bundle.steps] == ["rms", "other"]

    v2.remove_step(path, "other", remove_outputs=False)
    assert set(DatasetBundle.from_hdf5(path).computations) == {"rms/ch1", "fft/ch2"}
    with pytest.raises(KeyError):
        v2.remove_step(path, "other")


def test_remove_computation(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    with pytest.raises(ValueError, match="output of step"):
        v2.remove_computation(path, "rms/ch1")
    with pytest.raises(KeyError):
        v2.remove_computation(path, "nope")
    v2.append_computation(path, "deep/er/key", np.ones(3))
    v2.remove_computation(path, "deep/er/key")
    with h5py.File(path, "r") as f:
        assert list(f["computations"]) == ["rms"]  # the empty groups went with it
    same_bundle(path, PACKETS)


def test_a_rerun_replaces_its_results(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    for run in range(2):
        if run:
            v2.remove_step(path, "fft")
        v2.append_computation(path, "fft/ch1", np.full(3, run, dtype=np.float32))
        v2.append_step(path, step("fft", "fft/ch1"))
    bundle = DatasetBundle.from_hdf5(path)
    assert bundle.computations["fft/ch1"].values == [1.0, 1.0, 1.0]
    assert [(str(s.node), s.step_index) for s in bundle.steps] == [("rms", 0), ("fft", 1)]


# ── append_preprocessed ──────────────────────────────────────────────────────


def test_a_preprocessed_table_is_added(tmp_path: Path) -> None:
    path = copy(tmp_path, WAVEFORM)
    with v2.open_arrays(path) as arrays:
        source = arrays.only_source()
        n, channels = source.grid_length(), source.channels
        values = source.channel(1)
        assert source.preprocessed is None
    v2.append_preprocessed(
        path,
        timestamp=np.arange(n, dtype=np.uint64) * 1000,
        channels={"channel1": values},
        channel_sampling_frequency=1000.0,
        sampling_frequency_source="hardware",
        fill_method="none",
        producer="test",
    )
    assert channels == ("channel1",)
    table = DatasetBundle.from_hdf5(path).preprocessed
    assert table is not None and table.fill_method == "none" and table.producer == "test"
    assert str(table.sampling_frequency_source) == "hardware" and table.channel_sampling_frequency == 1000.0
    np.testing.assert_array_equal(table.channel1, values.astype(np.float32))
    assert table.timestamp[:3] == [0, 1000, 2000]
    header = v2.read_header(path)
    assert header.sources[0].preprocessed is not None and header.preserved_nodes == ()
    with v2.open_arrays(path) as arrays:
        assert arrays.only_source().preprocessed.row_count == n


def test_a_preprocessed_table_of_one_of_several_sources(tmp_path: Path) -> None:
    path = copy(tmp_path, MULTI)
    before = DatasetBundle.from_hdf5(path).preprocessed_for("stu1")
    with v2.open_arrays(path) as arrays:
        n, channels = arrays["stu2"].grid_length(), arrays["stu2"].channels
    arguments = {
        "timestamp": np.arange(n) * 500,
        "channels": {slot: np.full(n, i, dtype=np.float64) for i, slot in enumerate(channels)},
        "channel_sampling_frequency": 2000.0,
        "sampling_frequency_source": "override",
        "fill_method": "none",
        "producer": "test",
    }
    with pytest.raises(ValueError, match="say which one"):
        v2.append_preprocessed(path, **arguments)
    v2.append_preprocessed(path, source="stu2", **arguments)
    bundle = DatasetBundle.from_hdf5(path)
    assert bundle.preprocessed_for("stu1") == before
    assert bundle.preprocessed_for("stu2").channel3[:2] == [2.0, 2.0]


def test_a_preprocessed_table_is_checked_and_replaced_only_with_overwrite(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    old = DatasetBundle.from_hdf5(path).preprocessed
    assert old is not None
    good = {
        "timestamp": np.asarray(old.timestamp),
        "channels": {slot: np.asarray(getattr(old, slot)) + 1 for slot in ("channel1", "channel2", "channel3")},
        "channel_sampling_frequency": old.channel_sampling_frequency,
        "sampling_frequency_source": "default",
        "fill_method": "feed-hold",
        "producer": "again",
    }
    bad = [
        ({"timestamp": good["timestamp"][:-1]}, "rows"),
        ({"channels": {"channel1": good["channels"]["channel1"]}}, "channels"),
        ({"channels": {**good["channels"], "channel4": good["timestamp"]}}, "unknown channel"),
        ({"channel_sampling_frequency": 0.0}, "positive and finite"),
        ({"sampling_frequency_source": "guess"}, "SamplingFrequencySource"),
        ({"timestamp": -np.ones(len(old.timestamp))}, "negative"),
    ]
    for change, message in bad:
        with pytest.raises(ValueError, match=message):
            v2.append_preprocessed(path, overwrite=True, **{**good, **change})
    with pytest.raises(ValueError, match="already"):
        v2.append_preprocessed(path, **good)
    same_bundle(path, PACKETS)

    v2.append_preprocessed(path, overwrite=True, **good)
    table = DatasetBundle.from_hdf5(path).preprocessed
    assert table.producer == "again" and table.fill_method == "feed-hold"
    np.testing.assert_allclose(table.channel2, np.asarray(old.channel2) + 1)


def test_a_failed_preprocessed_write_declares_no_table(tmp_path: Path, monkeypatch) -> None:
    path = copy(tmp_path, WAVEFORM)
    with v2.open_arrays(path) as arrays:
        n = arrays.only_source().grid_length()

    def fail(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(in_place, "_write_table", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        v2.append_preprocessed(
            path,
            timestamp=np.arange(n),
            channels={"channel1": np.zeros(n)},
            channel_sampling_frequency=1000.0,
            sampling_frequency_source="hardware",
            fill_method="none",
            producer="test",
        )
    same_bundle(path, WAVEFORM)
    with h5py.File(path, "r") as f:
        assert "preprocessed_table" not in f.attrs


# ── append_preprocessed_chunks, remove_preprocessed ──────────────────────────


PREPROCESSED_ATTRS = {
    "channel_sampling_frequency": 1000.0,
    "sampling_frequency_source": "hardware",
    "fill_method": "feed-hold",
    "producer": "test",
}


def pieces_of(n: int, channels: tuple[str, ...], size: int):
    for start in range(0, n, size):
        stop = min(n, start + size)
        yield {
            "timestamp": np.arange(start, stop, dtype=np.uint64) * 1000,
            **{slot: np.arange(start, stop, dtype=np.float64) + index for index, slot in enumerate(channels)},
        }


def test_a_preprocessed_table_is_written_in_pieces_as_a_whole_one_is(tmp_path: Path) -> None:
    whole, pieces = copy(tmp_path, PACKETS, "whole.hdf5"), copy(tmp_path, PACKETS, "pieces.hdf5")
    with v2.open_arrays(PACKETS) as arrays:
        n, channels = arrays.only_source().grid_length(), arrays.only_source().channels
    columns = {key: np.concatenate([piece[key] for piece in pieces_of(n, channels, n)]) for key in ("timestamp", *channels)}
    v2.append_preprocessed(
        whole, timestamp=columns["timestamp"], channels={slot: columns[slot] for slot in channels}, overwrite=True,
        **PREPROCESSED_ATTRS,
    )
    written = v2.append_preprocessed_chunks(pieces, pieces_of(n, channels, 333), overwrite=True, **PREPROCESSED_ATTRS)
    assert written == n
    assert DatasetBundle.from_hdf5(pieces).preprocessed == DatasetBundle.from_hdf5(whole).preprocessed
    assert STAGING_GROUP not in names(pieces)


def test_the_rows_grid_takes_every_row_of_a_source_whose_counter_is_inconsistent(tmp_path: Path) -> None:
    from icoschema.v2 import BundleWriter

    from .test_writer import spec

    path = str(tmp_path / "repeated.hdf5")
    # packet counter 2 twice: runs of 3, 3, 6, 3, 3 rows, so the counter cannot say what a position is
    counters = np.repeat([0, 1, 2, 2, 3, 4], 3)
    index = np.arange(len(counters))
    with BundleWriter(path, [spec()]) as writer:
        writer["sth1"].append(index * 315, [(index * (n + 1)).astype(np.float32) for n in range(3)], counters)
    with v2.open_arrays(path) as arrays:
        n, channels = arrays.only_source().row_count, arrays.only_source().channels
        with pytest.raises(ValueError, match="inconsistent rows per packet"):
            arrays.only_source().grid_length()
    with pytest.raises(ValueError, match="inconsistent rows per packet"):
        v2.append_preprocessed_chunks(path, pieces_of(n, channels, 7), **PREPROCESSED_ATTRS)
    with pytest.raises(ValueError, match="grid must be"):
        v2.append_preprocessed_chunks(path, pieces_of(n, channels, 7), grid="positions", **PREPROCESSED_ATTRS)  # type: ignore[arg-type]

    assert v2.append_preprocessed_chunks(path, pieces_of(n, channels, 7), grid="rows", **PREPROCESSED_ATTRS) == n
    with v2.open_arrays(path) as arrays:
        table = arrays.only_source().preprocessed
        assert table is not None and len(table) == n == 18
        assert list(table.timestamp(0, n)) == [j * 1000 for j in range(n)]
        assert list(table.channel("channel1", 0, n)) == [float(j) for j in range(n)]
    (described,) = v2.read_header(path).sources
    assert described.preprocessed is not None and described.preprocessed.row_count == n

    # a whole table is checked against the rows too
    columns = next(pieces_of(n, channels, n))
    v2.append_preprocessed(
        path, timestamp=columns["timestamp"], channels={slot: columns[slot] for slot in channels},
        grid="rows", overwrite=True, **PREPROCESSED_ATTRS,
    )
    with pytest.raises(ValueError, match="rows"):
        v2.append_preprocessed(
            path, timestamp=columns["timestamp"][:-1], channels={slot: columns[slot][:-1] for slot in channels},
            grid="rows", overwrite=True, **PREPROCESSED_ATTRS,
        )


def test_a_file_with_a_rows_grid_table_is_read_by_the_full_reader(tmp_path: Path) -> None:
    from icoschema.v2 import BundleWriter

    from .test_writer import spec

    path = str(tmp_path / "repeated.hdf5")
    counters = np.repeat([0, 1, 2, 2, 3, 4], 3)  # the counter cannot place the rows (runs of 3, 3, 6, 3, 3)
    index = np.arange(len(counters))
    with BundleWriter(path, [spec()]) as writer:
        writer["sth1"].append(index * 315, [(index * (n + 1)).astype(np.float32) for n in range(3)], counters)
    with v2.open_arrays(path) as arrays:
        n, channels = arrays.only_source().row_count, arrays.only_source().channels
    v2.append_preprocessed_chunks(path, pieces_of(n, channels, 7), grid="rows", **PREPROCESSED_ATTRS)

    # the whole-file reader does not ask the counter for the length of the table
    bundle = DatasetBundle.from_hdf5(path)
    assert bundle.preprocessed is not None and len(bundle.preprocessed.timestamp) == n == 18

    # a table of the wrong length is still refused
    short = bundle.preprocessed.__class__(
        **{**bundle.preprocessed.__dict__, "timestamp": bundle.preprocessed.timestamp[:-1]}
    )
    with pytest.raises(ValueError, match="rows"):
        validate_preprocessed(bundle.recording.sources["sth1"], short)


def test_pieces_that_do_not_fit_write_nothing(tmp_path: Path) -> None:
    path = copy(tmp_path, WAVEFORM)
    with v2.open_arrays(path) as arrays:
        n, channels = arrays.only_source().grid_length(), arrays.only_source().channels

    def cancelled():
        yield from itertools.islice(pieces_of(n, channels, 100), 2)
        raise RuntimeError("cancelled")

    bad = [
        (lambda: pieces_of(n - 1, channels, 100), "fewer|grid has"),
        (lambda: pieces_of(n + 1, channels, 100), "more than"),
        (lambda: [{"timestamp": np.arange(n)}], "columns"),
        (lambda: [{"timestamp": np.arange(n), "channel1": np.zeros(n), "extra": np.zeros(n)}], "unknown column"),
        (lambda: [{"timestamp": np.arange(n), "channel1": np.zeros(n - 1)}], "rows"),
        (lambda: [{"timestamp": -np.ones(n), "channel1": np.zeros(n)}], "negative"),
    ]
    for pieces, message in bad:
        with pytest.raises(ValueError, match=message):
            v2.append_preprocessed_chunks(path, pieces(), **PREPROCESSED_ATTRS)
    with pytest.raises(RuntimeError, match="cancelled"):
        v2.append_preprocessed_chunks(path, cancelled(), **PREPROCESSED_ATTRS)
    same_bundle(path, WAVEFORM)
    with h5py.File(path, "r") as f:
        assert "preprocessed_table" not in f.attrs
    empty_first = itertools.chain([{"timestamp": np.empty(0), "channel1": np.empty(0)}], pieces_of(n, channels, 100))
    assert v2.append_preprocessed_chunks(path, empty_first, **PREPROCESSED_ATTRS) == n


def test_pieces_need_memory_for_one_piece_of_a_table(tmp_path: Path) -> None:
    path = str(tmp_path / "long.hdf5")
    rows = 2_000_000
    spec = v2.SourceSpec(
        name="wave", channels=[v2.ChannelMetadata(sensor=v2.Sensor(sensor_id="s"), conversion=v2.NoConversion())],
        has_counter=False, sampling_frequency=1000.0,
    )
    with v2.BundleWriter(path, [spec]) as writer:
        writer["wave"].append(np.arange(rows) * 1000, np.zeros(rows))
    tracemalloc.start()
    try:
        v2.append_preprocessed_chunks(path, pieces_of(rows, ("channel1",), 100_000), **PREPROCESSED_ATTRS)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10_000_000, peak  # the whole table is 24 MB as numpy (and pieces_of makes float64 channels)
    with v2.open_arrays(path) as arrays:
        assert arrays.only_source().preprocessed.row_count == rows


def test_a_preprocessed_table_is_removed(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    v2.remove_preprocessed(path)
    bundle = DatasetBundle.from_hdf5(path)
    assert bundle.preprocessed is None and not bundle.preserved
    assert [str(step.node) for step in bundle.steps] == [str(step.node) for step in DatasetBundle.from_hdf5(str(PACKETS)).steps]
    with h5py.File(path, "r") as f:
        assert "preprocessed_table" not in f.attrs
    with pytest.raises(KeyError):
        v2.remove_preprocessed(path)
    with pytest.raises(KeyError, match="no such source"):
        v2.remove_preprocessed(path, "nope")


def test_the_preprocessed_table_of_one_of_several_sources_is_removed(tmp_path: Path) -> None:
    path = copy(tmp_path, MULTI)
    with v2.open_arrays(path) as arrays:
        n, channels = arrays["stu2"].grid_length(), arrays["stu2"].channels
    v2.append_preprocessed_chunks(path, pieces_of(n, channels, 50), source="stu2", **PREPROCESSED_ATTRS)
    with pytest.raises(ValueError, match="say which one"):
        v2.remove_preprocessed(path)
    v2.remove_preprocessed(path, "stu1")
    bundle = DatasetBundle.from_hdf5(path)
    assert bundle.preprocessed_for("stu1") is None and bundle.preprocessed_for("stu2") is not None
    with pytest.raises(KeyError):
        v2.remove_preprocessed(path, "stu1")
    v2.remove_preprocessed(path, "stu2")
    assert DatasetBundle.from_hdf5(path).preprocessed_tables == []
    with h5py.File(path, "r") as f:
        assert "preprocessed_table" not in f.attrs


def test_the_key_check_is_public() -> None:
    assert icoschema.check_computation_key("fft/channel1") == "fft/channel1"
    for bad in ("", "a//b", ".hidden", "a/../b", "a/"):
        with pytest.raises(ValueError, match="computation key"):
            icoschema.check_computation_key(bad)


# ── what files are written to ────────────────────────────────────────────────


def test_files_of_schema_version_1_are_refused(tmp_path: Path) -> None:
    path = copy(tmp_path, V1)
    calls = [
        lambda: v2.append_computation(path, "x", np.ones(2)),
        lambda: v2.append_computation_chunks(path, "x", [np.ones(2)]),
        lambda: v2.append_step(path, step("x")),
        lambda: v2.remove_computation(path, "x"),
        lambda: v2.remove_step(path, "x"),
        lambda: v2.append_preprocessed(
            path,
            timestamp=np.arange(2),
            channels={},
            channel_sampling_frequency=1.0,
            sampling_frequency_source="hardware",
            fill_method="none",
            producer="t",
        ),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=r"schema version 2.*icoschema\.migrate\.convert_file"):
            call()
    assert open(path, "rb").read() == open(V1, "rb").read()  # noqa: SIM115 -- untouched


def test_an_open_reader_blocks_a_write_instead_of_seeing_it(tmp_path: Path) -> None:
    """In one process (h5py refuses to open a file for writing that it has open for reading)."""
    path = copy(tmp_path, PACKETS)
    with v2.open_arrays(path), pytest.raises(OSError):
        v2.append_computation(path, "x", np.ones(2))
    same_bundle(path, PACKETS)


_HOLD_OPEN = textwrap.dedent(
    """
    import sys
    from icoschema import v2

    if sys.argv[2] == "read":
        with v2.open_arrays(sys.argv[1]):
            print("open", flush=True)
            sys.stdin.readline()
    else:
        import numpy as np
        def frames():
            print("open", flush=True)
            sys.stdin.readline()
            yield np.ones((2, 2))
        v2.append_computation_chunks(sys.argv[1], "held", frames())
    """
)


@pytest.mark.skipif(os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE", reason="file locking is off")
@pytest.mark.parametrize("holder", ["read", "write"])
def test_another_process_that_has_the_file_open_blocks_a_write(tmp_path: Path, holder: str) -> None:
    """HDF5's file locking between processes: a reader or a writer in another process makes a write fail
    with `OSError` instead of changing the file under it (a writer also makes a read fail)."""
    path = copy(tmp_path, PACKETS)
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLD_OPEN, path, holder],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "open"
        with pytest.raises(OSError):
            v2.append_computation(path, "x", np.ones(2))
        if holder == "write":
            with pytest.raises(OSError):
                v2.read_header(path)
    finally:
        assert child.stdin is not None
        child.stdin.write("\n")
        child.stdin.flush()
        assert child.wait(timeout=60) == 0
    assert ("held" in (DatasetBundle.from_hdf5(path).computations or {})) == (holder == "write")
    assert "x" not in (DatasetBundle.from_hdf5(path).computations or {})


# ── a process killed while writing ───────────────────────────────────────────

_KILLED_WRITER = textwrap.dedent(
    """
    import os, signal, sys
    import numpy as np
    from icoschema import v2

    def frames():
        for i in range(1000):
            if i == 50:
                os.kill(os.getpid(), signal.SIGKILL)
            yield np.full((10, 1000), i, dtype=np.float64)

    v2.append_computation_chunks(sys.argv[1], "stft", frames())
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGKILL")
def test_a_killed_writer_leaves_a_readable_file(tmp_path: Path) -> None:
    path = copy(tmp_path, PACKETS)
    result = subprocess.run(
        [sys.executable, "-c", _KILLED_WRITER, path], env={**os.environ}, capture_output=True, check=False
    )
    if sys.platform != "win32":  # for mypy: signal.SIGKILL is not defined there
        assert result.returncode == -signal.SIGKILL, result.stderr
    with h5py.File(path, "r") as f:
        assert STAGING_GROUP in f  # the killed write left its staging group, and nothing in /computations/

    bundle, original = DatasetBundle.from_hdf5(path), DatasetBundle.from_hdf5(str(PACKETS))
    assert "stft" not in (bundle.computations or {})
    assert bundle.computations == original.computations and bundle.steps == original.steps
    assert bundle.preserved == original.preserved  # the readers ignore the staging group
    assert v2.read_header(path).preserved_nodes == ()
    # the next write clears what the killed one left
    v2.append_computation(path, "x", np.ones(2))
    with h5py.File(path, "r") as f:
        assert STAGING_GROUP not in f
    assert "x" in (DatasetBundle.from_hdf5(path).computations or {})
