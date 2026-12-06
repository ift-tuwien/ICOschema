"""`icoschema.read_header`, `icoschema.open_arrays` (any file, as the latest schema version) and
`icoschema.list_tree` (the nodes of any HDF5 or TDMS file)."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import icoschema
from icoschema import _schemas, v2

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


def test_links_and_unknown_nodes_are_listed_not_followed(tmp_path: Path) -> None:
    path = tmp_path / "f.hdf5"
    with h5py.File(path, "w") as f:
        f.create_group("unknown").attrs["note"] = np.array([1.5, np.nan])
        f["unknown"].create_dataset("values", data=np.arange(10))
        f["shortcut"] = h5py.SoftLink("/unknown/values")
        f["elsewhere"] = h5py.ExternalLink("other.hdf5", "/x")
    children = by_name(icoschema.list_tree(path))
    assert children["unknown"].attributes == {"note": [1.5, "nan"]}
    assert children["unknown"].child_count == 1
    assert (children["shortcut"].kind, children["shortcut"].target) == ("soft_link", "/unknown/values")
    assert (children["elsewhere"].kind, children["elsewhere"].target) == ("external_link", "other.hdf5:/x")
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
