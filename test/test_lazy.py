"""`icoschema.read_header`, `icoschema.open_arrays` (any file, as the latest schema version) and
`icoschema.list_tree` (the nodes of any HDF5 or TDMS file)."""

import json
import tracemalloc
from pathlib import Path

import h5py
import numpy as np
import pytest

import icoschema
from icoschema import _schemas, v2
from icoschema._tree import PREVIEW_TEXT

ROOT = Path(__file__).resolve().parent
V1_FILES = sorted((ROOT / "v1" / "data").iterdir()) + [ROOT / "v1" / "test_with_sensors.hdf5"]
V2_FILES = sorted((ROOT / "v2" / "data").glob("*.hdf5")) + [ROOT / "v2" / "test_with_sensors.hdf5"]
DUAL_STU = ROOT / "test_dual_stu.tdms"
PACKETS = ROOT / "v2" / "data" / "hdf5_2.0_3ch.hdf5"
SLOTS = ("channel1", "channel2", "channel3")


@pytest.mark.parametrize("path", V1_FILES + V2_FILES + [DUAL_STU], ids=lambda p: p.name)
def test_the_header_is_what_read_gives(path: Path) -> None:
    """For a file of any schema version: the latest header, with the conversions and ids `icoschema.read` gives."""
    bundle = icoschema.read(str(path))
    header = icoschema.read_header(path)
    assert type(header) is _schemas.schema(_schemas.LATEST).FileHeader
    assert header.schema_version == _schemas.file_schema_version(str(path))
    assert header.source_names == tuple(str(name) for name in bundle.recording.sources)
    for source in bundle.recording.source_list():
        found = header.source(str(source.name))
        assert (found.stu_mac, found.sth_mac) == (source.stu_mac, source.sth_mac)
        assert found.row_count == source.timestamps.size
        for channel in found.channels:
            conversion = getattr(source.hardware_metadata, f"{channel.slot}_metadata").conversion
            if isinstance(conversion, v2.LinearConversion):
                assert channel.conversion == v2.ConversionHeader("linear", conversion.gain, conversion.offset)
            else:
                assert channel.conversion == v2.ConversionHeader("none")
    json.dumps(header.to_dict())


@pytest.mark.parametrize("path", [V1_FILES[0], V1_FILES[-1], PACKETS, DUAL_STU], ids=lambda p: p.name)
def test_the_arrays_of_any_file_are_those_read_gives(path: Path) -> None:
    bundle = icoschema.read(str(path))
    with icoschema.open_arrays(path) as arrays:
        assert isinstance(arrays, icoschema.ArrayFile)
        assert arrays.header == icoschema.read_header(path)
        for source in bundle.recording.source_list():
            lazy_source = arrays[str(source.name)]
            np.testing.assert_array_equal(lazy_source.timestamp(), source.timestamps)
            np.testing.assert_array_equal(lazy_source.channel(1).astype(np.float64), source.channel1)
            np.testing.assert_array_equal(lazy_source.sample_index(), source.sample_index())
            assert lazy_source.channel_sampling_frequency() == source.channel_sampling_frequency()
    assert arrays.closed


@pytest.mark.parametrize("path", [V1_FILES[-1], PACKETS, DUAL_STU], ids=lambda p: p.name)
def test_nothing_can_be_read_once_the_file_is_closed(path: Path) -> None:
    """Every read of a closed `ArrayFile` raises `ValueError` (a TDMS file would otherwise read on, an HDF5 file would raise an opaque
    `RuntimeError`), whatever kind of file and schema version."""
    with icoschema.open_arrays(path) as arrays:
        source = next(iter(arrays.sources.values()))
        computations = list(arrays.computations.values())
        source.channel(1, 0, 10)
    reads = [lambda: source.channel(1, 0, 10), lambda: source.timestamp(0, 10)]
    if source.has_counter:
        reads.append(lambda: source.counter(0, 10))
    if source.header.quality is not None:
        reads.append(lambda: source.quality(0, 1))
    if source.preprocessed is not None:
        reads.append(lambda: source.preprocessed.channel(1, 0, 10))
    reads += [lambda computation=computation: computation.read(0, 1) for computation in computations]
    for read in reads:
        with pytest.raises(ValueError, match="closed"):
            read()


# ── list_tree ────────────────────────────────────────────────────────────────


def by_name(listing: icoschema.TreeListing) -> dict[str, icoschema.TreeNode]:
    return {child.name: child for child in listing.children}


def test_the_tree_of_an_hdf5_file() -> None:
    root = icoschema.list_tree(PACKETS)
    assert root.node.kind == "root" and root.node.path == "/"
    assert root.node.attributes["icoschema_format_version"] == "2.0"
    children = by_name(root)
    assert {"vibration", "sensors", "preprocessed", "steps", "computations"} <= set(children)
    table = children["vibration"]
    assert table.kind == "dataset" and not table.has_children
    assert table.shape == (10_000,)
    assert table.columns == ("counter", "timestamp", "ch1", "ch2", "ch3")
    assert table.attributes["stu_mac"] == "08-6B-D7-0F-47-2C"
    assert children["computations"].kind == "group" and children["computations"].has_children

    computations = icoschema.list_tree(PACKETS, "/computations")
    assert computations.node.path == "/computations"
    rms = by_name(computations)["rms"]
    assert rms.kind == "group" and rms.child_count == 1 and rms.path == "/computations/rms"
    leaf = icoschema.list_tree(PACKETS, rms.path)
    assert by_name(leaf)["ch1"].shape == (2,) and by_name(leaf)["ch1"].attributes == {"unit": "g"}
    dataset = icoschema.list_tree(PACKETS, "computations/rms/ch1")  # a leading "/" is optional
    assert dataset.node.kind == "dataset" and dataset.children == ()
    json.dumps(root.to_dict())


def test_unknown_nodes_are_listed(tmp_path: Path) -> None:
    path = tmp_path / "f.hdf5"
    with h5py.File(path, "w") as f:
        f.create_group("unknown").attrs["note"] = np.array([1.5, np.nan])
        f["unknown"].create_dataset("values", data=np.arange(10))
    children = by_name(icoschema.list_tree(path))
    assert children["unknown"].attributes == {"note": [1.5, "nan"]}
    assert children["unknown"].child_count == 1
    json.dumps(icoschema.list_tree(path).to_dict())


def test_the_tree_of_a_tdms_file() -> None:
    root = icoschema.list_tree(DUAL_STU)
    assert root.node.kind == "root"
    groups = by_name(root)
    assert "rawdata" in groups and groups["rawdata"].kind == "group" and groups["rawdata"].has_children
    rawdata = icoschema.list_tree(DUAL_STU, "/rawdata")
    assert rawdata.children and all(child.kind == "channel" for child in rawdata.children)
    channel = rawdata.children[0]
    assert channel.path == f"/rawdata/{channel.name}" and channel.shape is not None and channel.dtype is not None
    single = icoschema.list_tree(DUAL_STU, channel.path)
    assert single.node == channel and single.children == ()
    json.dumps(root.to_dict())
    json.dumps(rawdata.to_dict())


def test_an_unknown_node_or_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        icoschema.list_tree(PACKETS, "/nope")
    with pytest.raises(KeyError):
        icoschema.list_tree(DUAL_STU, "/nope")
    path = tmp_path / "x.txt"
    path.write_text("hello")
    with pytest.raises(ValueError, match="neither an HDF5 nor a TDMS file"):
        icoschema.list_tree(path)


# ── list_tree: pages and previews; read_node ─────────────────────────────────


ROOMY = icoschema.Limits(max_nodes=1000)  # many_children has more nodes than the default allows


def many_children(tmp_path: Path) -> Path:
    path = tmp_path / "many.hdf5"
    with h5py.File(path, "w") as f:
        group = f.create_group("steps")
        for index in range(250):
            group.create_group(f"step{index:04d}")
        f.create_dataset("huge", shape=(1000, 1000, 1000), dtype="<f8", chunks=(1, 1, 1000), fillvalue=1.5)
        f.create_dataset("matrix", data=np.arange(12, dtype=np.int32).reshape(3, 4))
        f.create_dataset("scalar", data=2.5)
        f.create_dataset("text", data=np.array(["x" * 500, "short"], dtype=h5py.string_dtype()))
        f.create_dataset("empty", shape=(0,), dtype="<f4")
        f.create_dataset("null", data=h5py.Empty("f"))
    return path


def test_children_are_listed_a_page_at_a_time(tmp_path: Path) -> None:
    path = many_children(tmp_path)
    page = icoschema.list_tree(path, "/steps", offset=100, limit=50, limits=ROOMY)
    assert page.total == 250 and (page.offset, page.limit) == (100, 50)
    assert [child.name for child in page.children] == [f"step{index:04d}" for index in range(100, 150)]
    assert len(icoschema.list_tree(path, "/steps", offset=240, limit=50, limits=ROOMY).children) == 10
    assert icoschema.list_tree(path, "/steps", offset=300, limits=ROOMY).children == ()
    whole = icoschema.list_tree(path, "/steps", limits=ROOMY)
    assert whole.total == len(whole.children) == 250 and whole.limit == icoschema.Limits().max_children
    assert icoschema.list_tree(path, "/matrix", limits=ROOMY).total == 0
    assert json.loads(json.dumps(page.to_dict()))["total"] == 250
    for bad in ({"offset": -1}, {"limit": -1}, {"preview": -1}):
        with pytest.raises(ValueError, match="negative"):
            icoschema.list_tree(path, "/steps", **bad, limits=ROOMY)


def test_tdms_children_are_paged_too() -> None:
    root = icoschema.list_tree(DUAL_STU)
    page = icoschema.list_tree(DUAL_STU, offset=1, limit=1)
    assert page.total == root.total == len(root.children) and page.children == root.children[1:2]


def test_a_preview_shows_the_first_values_and_reads_no_others(tmp_path: Path) -> None:
    path = many_children(tmp_path)
    tracemalloc.start()
    try:
        children = by_name(icoschema.list_tree(path, preview=5, limits=ROOMY))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000, peak  # "huge" is 8 GB
    assert children["huge"].preview == [1.5] * 5 and children["huge"].preview_truncated
    assert children["matrix"].preview == [0, 1, 2, 3] and children["matrix"].preview_truncated  # whole rows
    assert children["scalar"].preview == [2.5] and not children["scalar"].preview_truncated
    assert children["text"].preview == ["x" * PREVIEW_TEXT, "short"] and children["text"].preview_truncated
    assert children["empty"].preview == [] and not children["empty"].preview_truncated
    assert children["null"].preview == []
    assert children["steps"].preview is None  # a group
    assert icoschema.list_tree(path, "/matrix", preview=100, limits=ROOMY).node.preview == list(range(12))
    assert icoschema.list_tree(path, limits=ROOMY).children[0].preview is None  # not asked for
    json.dumps(icoschema.list_tree(path, preview=5, limits=ROOMY).to_dict())


def test_a_preview_of_a_table_has_a_row_per_value() -> None:
    table = by_name(icoschema.list_tree(PACKETS, preview=2))["vibration"]
    assert table.preview is not None and len(table.preview) == 2
    assert set(table.preview[0]) == {"counter", "timestamp", "ch1", "ch2", "ch3"}
    with icoschema.open_arrays(PACKETS) as arrays:
        assert [row["timestamp"] for row in table.preview] == arrays.only_source().timestamp(0, 2).tolist()


def test_a_preview_of_a_tdms_channel() -> None:
    rawdata = icoschema.list_tree(DUAL_STU, "/rawdata", preview=3)
    channel = rawdata.children[0]
    assert channel.preview is not None and len(channel.preview) == 3 and channel.preview_truncated
    assert icoschema.read_node(DUAL_STU, channel.path, 0, 3).values == channel.preview
    json.dumps(rawdata.to_dict())


def test_read_node_reads_a_slice_of_any_dataset(tmp_path: Path) -> None:
    path = many_children(tmp_path)
    matrix = icoschema.read_node(path, "/matrix", 1, limits=ROOMY)
    assert matrix.values == [[4, 5, 6, 7], [8, 9, 10, 11]] and (matrix.start, matrix.stop) == (1, 3)
    assert matrix.shape == (3, 4) and matrix.dtype == "int32"
    capped = icoschema.read_node(path, "matrix", 0, None, max_values=9, limits=ROOMY)  # two rows of four fit
    assert (capped.start, capped.stop, len(capped.values)) == (0, 2, 2)
    assert icoschema.read_node(path, "/scalar", limits=ROOMY).values == [2.5]
    assert icoschema.read_node(path, "/text", limits=ROOMY).values == ["x" * 500, "short"]  # not cut
    assert icoschema.read_node(path, "/empty", limits=ROOMY).values == []
    assert icoschema.read_node(path, "/matrix", 5, 9, limits=ROOMY).values == []
    with pytest.raises(ValueError, match="max_values"):
        icoschema.read_node(path, "/huge", 0, 1, limits=ROOMY)
    with pytest.raises(ValueError, match="not a dataset"):
        icoschema.read_node(path, "/steps", limits=ROOMY)
    with pytest.raises(KeyError):
        icoschema.read_node(path, "/nope", limits=ROOMY)
    with pytest.raises(ValueError, match="negative"):
        icoschema.read_node(path, "/matrix", -1, limits=ROOMY)
    json.dumps(matrix.to_dict())


def test_read_node_gives_the_rows_of_a_table_and_a_computation() -> None:
    rows = icoschema.read_node(PACKETS, "/vibration", 9998)
    assert rows.columns == ("counter", "timestamp", "ch1", "ch2", "ch3") and rows.stop == 10_000
    assert [row["counter"] for row in rows.values] == [14, 15]
    assert icoschema.read_node(PACKETS, "/computations/rms/ch1").values == [1.5, 2.5]
    page = icoschema.read_node(PACKETS, "/vibration")
    assert (page.start, page.stop) == (0, icoschema._tree.READ_NODE_VALUES)
    json.dumps(rows.to_dict())
