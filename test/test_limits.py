"""What `read_header`, `list_tree` and `read_node` read of a file is bounded (`icoschema.Limits`): huge
attributes, texts, many attributes or children and wide values can't make them take memory or time out of
proportion, and every cut is flagged."""

import json
import shutil
import time
import tracemalloc
from pathlib import Path

import h5py
import numpy as np
import pytest

import icoschema
from icoschema import Limits

ROOT = Path(__file__).resolve().parent
PACKETS = ROOT / "v2" / "data" / "hdf5_2.0_3ch.hdf5"
SMALL = Limits(max_attribute_bytes=64 << 10)
BIG = 8 << 20  # an 8 MB attribute stands for one of hundreds of MB (the bound is what matters, not the size)


def big_attributes(path: Path):
    """The file opened so that a new node can have attributes larger than 64 kB (HDF5's dense attribute
    storage, of the latest file format)."""
    return h5py.File(path, "r+", libver="latest")


def copy(tmp_path: Path) -> Path:
    path = tmp_path / "f.hdf5"
    shutil.copy(PACKETS, path)
    return path


def bounded(call, max_bytes: int = 2 << 20):
    """`call()`, asserting that numpy and Python allocated at most `max_bytes` at a time while it ran, and that
    it took less than a few seconds."""
    tracemalloc.start()
    started = time.monotonic()
    try:
        result = call()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < max_bytes, f"peak {peak} bytes"
    assert time.monotonic() - started < 5
    return result


def test_a_huge_fixed_size_attribute_is_not_read_by_list_tree(tmp_path: Path) -> None:
    path = copy(tmp_path)
    with big_attributes(path) as f:
        node = f.create_group("upload")
        node.attrs["blob"] = np.zeros(BIG // 8)  # 8 MB of float64
        node.attrs["text"] = np.bytes_(b"x" * BIG)  # 8 MB of fixed-length text
        node.attrs["small"] = "kept"
    listing = bounded(lambda: icoschema.list_tree(path, "/upload", limits=SMALL))
    node = listing.node
    assert node.attributes["blob"] is None and node.attributes["text"] is None
    assert node.attributes["small"] == "kept"
    assert node.attributes_truncated and set(node.truncated_attributes) == {"blob", "text"}
    assert len(json.dumps(listing.to_dict())) < 64 << 10


def test_a_huge_variable_length_text_is_dropped_and_flagged(tmp_path: Path) -> None:
    """A variable-length text's size is known only once it is read: it is read once, then dropped."""
    path = copy(tmp_path)
    with h5py.File(path, "r+") as f:
        f["vibration"].attrs.create("note", "y" * (2 << 20), dtype=h5py.string_dtype())
    node = icoschema.list_tree(path, "/vibration", limits=SMALL).node
    assert node.attributes["note"] is None and node.truncated_attributes == ("note",)


def test_texts_are_cut_and_attributes_counted(tmp_path: Path) -> None:
    path = copy(tmp_path)
    with h5py.File(path, "r+") as f:
        group = f.create_group("notes")
        group.attrs["long"] = "z" * 10_000
        for index in range(50):
            group.attrs[f"a{index:02d}"] = index
    node = icoschema.list_tree(path, "/notes", limits=Limits(max_text=100, max_attributes=20)).node
    assert len(node.attributes) == 20 and node.attributes_truncated
    assert node.attributes.get("long", "z" * 100) == "z" * 100
    whole = icoschema.list_tree(path, "/notes").node  # the default limits keep all of them
    assert len(whole.attributes) == 51 and len(whole.attributes["long"]) == Limits().max_text
    assert whole.truncated_attributes == ("long",)


def test_the_header_leaves_out_a_huge_attribute_and_says_so(tmp_path: Path) -> None:
    path = copy(tmp_path)
    with big_attributes(path) as f:
        computation = f.create_dataset("computations/big", data=np.zeros(3))
        computation.attrs["unit"] = "g"
        computation.attrs["params"] = "p" * BIG
        computation.attrs["extra"] = np.zeros(BIG // 8)
        f["vibration"].attrs["pre_metadata"] = "m" * BIG  # a variable-length text (in the global heap)
    header = bounded(lambda: icoschema.read_header(path, limits=SMALL), max_bytes=24 << 20)
    computation = {item.key: item for item in header.computations}["big"]
    assert computation.unit == "g"
    assert computation.params is None and computation.attributes["params"] is None
    assert computation.attributes["extra"] is None
    assert header.sources[0].pre_metadata is None
    assert set(header.skipped_attributes) == {
        "/computations/big@params",
        "/computations/big@extra",
        "/vibration@pre_metadata",
    }
    json.dumps(header.to_dict())
    # the fixed-size one is never read: a header without the texts takes almost nothing
    with h5py.File(path, "r+") as f:
        del f["computations/big"].attrs["params"]
        del f["vibration"].attrs["pre_metadata"]
    bounded(lambda: icoschema.read_header(path, limits=SMALL))
    # without a bound everything is read, as convert does
    full = icoschema.read_header(path, limits=Limits(max_attribute_bytes=None))
    big = {item.key: item for item in full.computations}["big"]
    assert full.skipped_attributes == () and len(big.attributes["extra"]) == BIG // 8


def test_a_required_attribute_that_is_too_large_is_an_error(tmp_path: Path) -> None:
    path = copy(tmp_path)
    with h5py.File(path, "r+") as f:
        f.attrs["primary_table"] = "v" * BIG  # a variable-length text
    with pytest.raises(ValueError, match="primary_table.*max_attribute_bytes"):
        icoschema.read_header(path, limits=SMALL)


def test_a_huge_sensors_table_is_refused_before_it_is_read(tmp_path: Path) -> None:
    path = copy(tmp_path)
    with h5py.File(path, "r+") as f:
        rows = f["sensors"][()]
        del f["sensors"]
        f.create_dataset("sensors", data=np.resize(rows, 1_000_000))
    with pytest.raises(ValueError, match="one sensor row per channel"):
        bounded(lambda: icoschema.read_header(path))


def test_children_are_capped(tmp_path: Path) -> None:
    path = copy(tmp_path)
    with h5py.File(path, "r+") as f:
        for index in range(50):
            f.create_group(f"many/n{index:02d}")
    listing = icoschema.list_tree(path, "/many", limits=Limits(max_children=10))
    assert len(listing.children) == 10 and listing.total == 50 and listing.limit == 10
    assert len(icoschema.list_tree(path, "/many", limit=30, limits=Limits(max_children=10)).children) == 10
    assert len(icoschema.list_tree(path, "/many", offset=45, limit=30).children) == 5


def test_previews_and_slices_of_wide_values_are_bounded(tmp_path: Path) -> None:
    path = copy(tmp_path)
    with h5py.File(path, "r+") as f:
        f.create_dataset("wide", data=np.full(20, b"w" * (1 << 20), dtype="S1048576"))  # 20 values of 1 MB
        f.create_dataset("texts", data=np.array(["t" * 10_000] * 3, dtype=h5py.string_dtype()))
    limits = Limits(max_read_bytes=4 << 20, max_text=100)
    # a preview gets a 16th of max_read_bytes: no 1 MB value fits
    node = bounded(lambda: icoschema.list_tree(path, "/wide", preview=10, limits=limits)).node
    assert node.preview == [] and node.preview_truncated
    # read_node: as many entries as max_read_bytes holds, each text cut
    values = bounded(lambda: icoschema.read_node(path, "/wide", limits=limits), max_bytes=16 << 20)
    assert (values.start, values.stop) == (0, 4) and values.truncated
    assert all(len(value) == 100 for value in values.values)
    texts = icoschema.read_node(path, "/texts", limits=limits)
    assert texts.stop == 3 and texts.truncated and texts.values == ["t" * 100] * 3
    with pytest.raises(ValueError, match="max_read_bytes"):
        icoschema.read_node(path, "/wide", limits=Limits(max_read_bytes=1000))
