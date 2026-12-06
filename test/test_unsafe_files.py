"""Files that would make a reader read other files of the machine are refused by every reader and writer of
`read_header`, `open_arrays`, `list_tree`, `read_node`, `convert`/`compact`, the attachment functions and the
in-place writers (`icoschema.UnsafeFileError`), and nothing of such a file is returned or copied."""

import shutil
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

import icoschema
from icoschema import v1, v2

ROOT = Path(__file__).resolve().parent
PACKETS = ROOT / "v2" / "data" / "hdf5_2.0_3ch.hdf5"
V1_FILE = ROOT / "v1" / "data" / "hdf5_1.4_1ch.hdf5"
SECRET = b"TOP-SECRET-0123456789-the-key"


def _secret_file(tmp_path: Path) -> Path:
    secret = tmp_path / "secret" / "id_key"
    secret.parent.mkdir(exist_ok=True)
    secret.write_bytes(SECRET)
    return secret


def _other_hdf5(tmp_path: Path) -> Path:
    other = tmp_path / "secret" / "other.hdf5"
    other.parent.mkdir(exist_ok=True)
    with h5py.File(other, "w") as f:
        f.create_dataset("x", data=np.frombuffer(SECRET, dtype=np.uint8))
    return other


def external_storage(f: h5py.File, tmp_path: Path) -> str:
    f.create_dataset("leak", shape=(len(SECRET),), dtype=np.uint8, external=[(str(_secret_file(tmp_path)), 0, len(SECRET))])
    return "/leak"


def external_storage_as_embedded_file(f: h5py.File, tmp_path: Path) -> str:
    f.require_group("files").create_dataset(
        "report", shape=(len(SECRET),), dtype=np.uint8, external=[(str(_secret_file(tmp_path)), 0, len(SECRET))]
    )
    return "/files/report"


def external_link(f: h5py.File, tmp_path: Path) -> str:
    f["leak"] = h5py.ExternalLink(str(_other_hdf5(tmp_path)), "/x")
    return "/leak"


def external_link_as_computation(f: h5py.File, tmp_path: Path) -> str:
    f["computations/stolen"] = h5py.ExternalLink(str(_other_hdf5(tmp_path)), "/x")
    return "/computations/stolen"


def virtual_dataset(f: h5py.File, tmp_path: Path) -> str:
    layout = h5py.VirtualLayout(shape=(len(SECRET),), dtype=np.uint8)
    layout[:] = h5py.VirtualSource(str(_other_hdf5(tmp_path)), "x", shape=(len(SECRET),))
    f.create_virtual_dataset("leak", layout)
    return "/leak"


def soft_link(f: h5py.File, _tmp_path: Path) -> str:
    f["computations/alias"] = h5py.SoftLink("/computations/rms/ch1")
    return "/computations/alias"


VECTORS = [
    external_storage,
    external_storage_as_embedded_file,
    external_link,
    external_link_as_computation,
    virtual_dataset,
    soft_link,
]


def crafted(tmp_path: Path, vector: Callable[[h5py.File, Path], str], source: Path = PACKETS) -> tuple[str, str]:
    """A copy of a valid measurement with the node `vector` adds; its path and the node's."""
    path = tmp_path / "upload.hdf5"
    shutil.copy(source, path)
    with h5py.File(path, "r+") as f:
        node = vector(f, tmp_path)
    return str(path), node


def _convert(path: str, tmp_path: Path) -> None:
    icoschema.convert(path, tmp_path / "out" / "analysis.hdf5")


READERS: dict[str, Callable[[str, Path, str], object]] = {
    "read_header": lambda path, _tmp, _node: icoschema.read_header(path),
    "open_arrays": lambda path, _tmp, _node: icoschema.open_arrays(path),
    "v2.read_header": lambda path, _tmp, _node: v2.read_header(path),
    "read": lambda path, _tmp, _node: icoschema.read(path),
    "from_hdf5": lambda path, _tmp, _node: v2.DatasetBundle.from_hdf5(path),
    "list_tree root": lambda path, _tmp, _node: icoschema.list_tree(path, "/", preview=100),
    "list_tree node": lambda path, _tmp, node: icoschema.list_tree(path, node, preview=100),
    "read_node": lambda path, _tmp, node: icoschema.read_node(path, node),
    "convert": lambda path, tmp, _node: _convert(path, tmp),
    "compact": lambda path, _tmp, _node: icoschema.compact(path),
    "read_file": lambda path, _tmp, _node: v2.attachments.read_file(path, "report"),
    "list_files": lambda path, _tmp, _node: v2.attachments.list_files(path),
    "read_picture": lambda path, _tmp, _node: v2.attachments.read_picture(path, "photos"),
    "read_pictures": lambda path, _tmp, _node: v2.attachments.read_pictures(path),
    "add_file": lambda path, _tmp, _node: v2.attachments.add_file(path, "new", b"x"),
    "add_file_from": lambda path, _tmp, _node: v2.attachments.add_file_from(path, "new", __file__),
    "iter_file": lambda path, _tmp, _node: list(v2.attachments.iter_file(path, "report")),
    "remove_file": lambda path, _tmp, _node: v2.attachments.remove_file(path, "report"),
    "append_computation": lambda path, _tmp, _node: icoschema.append_computation(path, "new", np.ones(3)),
    "remove_computation": lambda path, _tmp, _node: icoschema.remove_computation(path, "rms/ch1"),
}


def _files_holding_the_secret(tmp_path: Path) -> list[Path]:
    """The files below `tmp_path` that have the secret in them, other than the planted ones."""
    found = []
    for path in tmp_path.rglob("*"):
        if path.is_file() and path.parent.name != "secret" and SECRET in path.read_bytes():
            found.append(path)
    return found


@pytest.mark.parametrize("vector", VECTORS, ids=lambda vector: vector.__name__)
@pytest.mark.parametrize("reader", list(READERS), ids=str)
def test_every_reader_and_writer_refuses_a_file_that_reaches_outside(
    tmp_path: Path, vector: Callable[[h5py.File, Path], str], reader: str
) -> None:
    path, node = crafted(tmp_path, vector)
    before = Path(path).read_bytes()
    with pytest.raises(icoschema.UnsafeFileError) as caught:
        READERS[reader](path, tmp_path, node)
    error = caught.value
    assert issubclass(icoschema.UnsafeFileError, ValueError)
    assert error.node == node and node in str(error)
    assert str(tmp_path) not in str(error) and SECRET.decode() not in str(error)  # no path, no content
    assert Path(path).read_bytes() == before  # a writer changed nothing
    assert not (tmp_path / "out" / "analysis.hdf5").exists()
    assert _files_holding_the_secret(tmp_path) == []
    assert {item.name for item in tmp_path.iterdir()} <= {"upload.hdf5", "secret", "out"}  # no temporary file left
    assert not (tmp_path / "out").exists() or list((tmp_path / "out").iterdir()) == []


@pytest.mark.parametrize("vector", [external_storage, external_link, virtual_dataset, soft_link], ids=lambda v: v.__name__)
def test_a_file_of_schema_version_1_is_refused_too(tmp_path: Path, vector: Callable[[h5py.File, Path], str]) -> None:
    path, node = crafted(tmp_path, vector, V1_FILE) if vector is not soft_link else _v1_with_soft_link(tmp_path)
    for read in (icoschema.read_header, icoschema.open_arrays, v1.read_header, v1.open_arrays):
        with pytest.raises(icoschema.UnsafeFileError, match=node):
            read(path)
    with pytest.raises(icoschema.UnsafeFileError):
        icoschema.convert(path, tmp_path / "out.hdf5")
    assert _files_holding_the_secret(tmp_path) == []


def _v1_with_soft_link(tmp_path: Path) -> tuple[str, str]:
    path = tmp_path / "upload.hdf5"
    shutil.copy(V1_FILE, path)
    with h5py.File(path, "r+") as f:
        f["alias"] = h5py.SoftLink("/" + next(iter(f)))
    return str(path), "/alias"


def test_a_clean_copy_of_the_same_file_is_read(tmp_path: Path) -> None:
    """The check refuses what reaches outside, not the measurement: the same file without the node is read."""
    path = tmp_path / "clean.hdf5"
    shutil.copy(PACKETS, path)
    with h5py.File(path, "r+") as f:
        f["computations/rms/copy"] = f["computations/rms/ch1"]  # a second hard link is fine
    assert icoschema.read_header(path).computations
    assert icoschema.list_tree(path, "/computations/rms").total == 2
    icoschema.convert(path, tmp_path / "out.hdf5")


def test_too_many_nodes_or_too_deep_a_nesting_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "f.hdf5"
    shutil.copy(PACKETS, path)
    with h5py.File(path, "r+") as f:
        group = f.create_group("deep")
        for depth in range(10):
            group = group.create_group(f"level{depth}")
        for index in range(200):
            f.create_group(f"many/n{index}")
    with pytest.raises(icoschema.UnsafeFileError, match="max_nodes") as too_many:
        icoschema.list_tree(path)  # the default allows 100
    assert too_many.value.node == "/"
    assert "pass a higher limit" in str(too_many.value)
    assert icoschema.Limits().max_nodes == 100
    with pytest.raises(icoschema.UnsafeFileError, match="max_depth") as caught:
        icoschema.read_header(path, limits=icoschema.Limits(max_depth=5))
    assert caught.value.node.startswith("/deep/level0/level1/level2/level3")
    with pytest.raises(icoschema.UnsafeFileError):
        icoschema.convert(path, tmp_path / "out.hdf5")
    assert icoschema.list_tree(path, "/many", limits=icoschema.Limits(max_nodes=1000)).total == 200  # with a higher limit


def test_a_tdms_file_is_not_affected() -> None:
    header = icoschema.read_header(ROOT / "test_dual_stu.tdms")
    assert header.file_format == "tdms" and header.skipped_attributes == ()


def test_the_error_is_exported_and_a_value_error() -> None:
    assert issubclass(icoschema.UnsafeFileError, ValueError)
    assert "UnsafeFileError" in icoschema.__all__ and "Limits" in icoschema.__all__



def test_the_default_limits_can_be_replaced_for_the_process(tmp_path: Path) -> None:
    path = tmp_path / "f.hdf5"
    shutil.copy(PACKETS, path)
    with h5py.File(path, "r+") as f:
        for index in range(200):
            f.create_group(f"many/n{index}")
    before = icoschema.default_limits()
    with pytest.raises(icoschema.UnsafeFileError, match="max_nodes"):
        icoschema.list_tree(path)
    icoschema.set_default_limits(icoschema.Limits(max_nodes=1000))
    try:
        assert icoschema.list_tree(path, "/many").total == 200
    finally:
        icoschema.set_default_limits(before)
    with pytest.raises(icoschema.UnsafeFileError, match="max_nodes"):
        icoschema.list_tree(path)
