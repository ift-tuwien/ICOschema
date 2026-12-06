"""The tree of nodes of an HDF5 or TDMS file, one level at a time (`icoschema.list_tree`).

Version-neutral: it lists what the file has, not what a schema version makes of it, so nodes this package has no
model for are listed like any other. Only names, shapes, dtypes and attributes are read, never the values of a
dataset or a channel: listing a node costs in proportion to the number of its children and their attributes.

HDF5: a node is a group (the root is `/`) or a dataset, addressed by its HDF5 path. A link is listed as a
`soft_link` or `external_link` (with its `target`) and not followed; a committed datatype as a `datatype`.

TDMS: the root `/` has the groups as children (`/<group>`), a group its channels (`/<group>/<channel>`); the
attributes are the TDMS properties. A group name may contain `/`: a path is matched against the group names
first.

See doc/lazy-access.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
import os
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from . import _schemas

NodeKind = Literal["root", "group", "dataset", "channel", "soft_link", "external_link", "datatype"]


def _json_safe(value: Any) -> Any:
    """`value` as something `json.dumps` takes (see `icoschema.v2.model.header.json_safe`, of which this is the
    version-neutral copy)."""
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
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, datetime.datetime | datetime.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if hasattr(value, "to_datetime64"):  # a tdmspy Timestamp
        return str(np.datetime_as_string(value.to_datetime64("us"), unit="us"))
    return str(value)


@dataclass(frozen=True)
class TreeNode:
    """One node of a file.

    `path` addresses it for `list_tree`; `has_children` says whether listing it gives anything (`child_count`
    how many, for a group). `shape`/`dtype` are those of a dataset or channel, `columns` the field names of a
    table (a compound dataset), `storage_size` the bytes a dataset takes in the file, `target` where a link
    points. `attributes` are the HDF5 attributes or TDMS properties as JSON-safe values (`None` for one that
    can't be read)."""

    name: str
    path: str
    kind: NodeKind
    has_children: bool
    attributes: dict[str, Any] = field(default_factory=dict)
    child_count: int | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    columns: tuple[str, ...] | None = None
    storage_size: int | None = None
    target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The node as a JSON-encodable dict (tuples as lists)."""
        result = dataclasses.asdict(self)
        for name in ("shape", "columns"):
            if result[name] is not None:
                result[name] = list(result[name])
        return result


@dataclass(frozen=True)
class TreeListing:
    """A node and its children (one level, in the file's order: by name for HDF5, file order for TDMS)."""

    node: TreeNode
    children: tuple[TreeNode, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"node": self.node.to_dict(), "children": [child.to_dict() for child in self.children]}


# ── HDF5 ─────────────────────────────────────────────────────────────────────


def _attributes(obj: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in obj.attrs:
        try:
            result[str(name)] = _json_safe(obj.attrs[name])
        except Exception:  # noqa: BLE001 -- an HDF5 type numpy can't hold: unknown
            result[str(name)] = None
    return result


def _join(parent: str, name: str) -> str:
    return f"{parent.rstrip('/')}/{name}"


def _hdf5_node(obj: Any, name: str, path: str) -> TreeNode:
    import h5py

    attributes = _attributes(obj)
    if isinstance(obj, h5py.Group):
        count = len(obj)
        kind: NodeKind = "root" if path == "/" else "group"
        return TreeNode(name, path, kind, count > 0, attributes, child_count=count)
    if isinstance(obj, h5py.Dataset):
        try:
            storage_size: int | None = int(obj.id.get_storage_size())
        except Exception:  # noqa: BLE001 -- not known for every kind of dataset
            storage_size = None
        names = obj.dtype.names
        return TreeNode(
            name,
            path,
            "dataset",
            False,
            attributes,
            shape=None if obj.shape is None else tuple(int(n) for n in obj.shape),
            dtype=str(obj.dtype),
            columns=tuple(names) if names else None,
            storage_size=storage_size,
        )
    dtype = getattr(obj, "dtype", None)
    return TreeNode(name, path, "datatype", False, attributes, dtype=None if dtype is None else str(dtype))


def _hdf5_child(group: Any, name: str, path: str) -> TreeNode:
    import h5py

    link = group.get(name, getlink=True)
    if isinstance(link, h5py.SoftLink):
        return TreeNode(name, path, "soft_link", False, target=str(link.path))
    if isinstance(link, h5py.ExternalLink):
        return TreeNode(name, path, "external_link", False, target=f"{link.filename}:{link.path}")
    return _hdf5_node(group[name], name, path)


def _hdf5_listing(path: str, node: str) -> TreeListing:
    import h5py

    where = "/" + node.strip("/")
    with h5py.File(path, "r") as f:
        if where != "/" and where not in f:
            raise KeyError(f"{path!r} has no node {node!r}")
        obj = f[where]
        name = where.rpartition("/")[2]
        this = _hdf5_node(obj, name, where)
        if not isinstance(obj, h5py.Group):
            return TreeListing(this, ())
        children = tuple(_hdf5_child(obj, child, _join(where, child)) for child in obj)
    return TreeListing(this, children)


# ── TDMS ─────────────────────────────────────────────────────────────────────


def _properties(obj: Any) -> dict[str, Any]:
    return {str(key): _json_safe(value) for key, value in obj.properties.items()}


def _tdms_group(group: Any) -> TreeNode:
    count = len(group.channels)
    return TreeNode(str(group.name), "/" + str(group.name), "group", count > 0, _properties(group), child_count=count)


def _tdms_channel(group: Any, channel: Any) -> TreeNode:
    dtype = channel.dtype
    return TreeNode(
        str(channel.name),
        f"/{group.name}/{channel.name}",
        "channel",
        False,
        _properties(channel),
        shape=(len(channel),),
        dtype=None if dtype is None else str(dtype),
    )


def _tdms_listing(path: str, node: str) -> TreeListing:
    import tdmspy

    try:
        tdms = tdmspy.read(path)
    except tdmspy.TdmsFormatError as error:
        raise ValueError(f"{path}: {error}") from error
    rest = node.removeprefix("/")
    if rest in ("", "/"):
        groups = list(tdms.groups)
        root = TreeNode("", "/", "root", bool(groups), _properties(tdms), child_count=len(groups))
        return TreeListing(root, tuple(_tdms_group(group) for group in groups))
    if rest in tdms:
        group = tdms[rest]
        return TreeListing(_tdms_group(group), tuple(_tdms_channel(group, channel) for channel in group.channels))
    for group in tdms.groups:
        prefix = f"{group.name}/"
        if rest.startswith(prefix) and rest[len(prefix) :] in group:
            return TreeListing(_tdms_channel(group, group[rest[len(prefix) :]]), ())
    raise KeyError(f"{path!r} has no node {node!r}")


# ── the API ──────────────────────────────────────────────────────────────────


def list_tree(path: str | os.PathLike[str], node: str = "/") -> TreeListing:
    """The node `node` of the HDF5 or TDMS file at `path` and its children (one level), without reading any
    values: names, kinds, shapes, dtypes and attributes. List a child's `path` to go one level deeper. Raises
    `KeyError` for a node the file doesn't have and `ValueError` for a file that is neither HDF5 nor TDMS."""
    path = os.fspath(path)
    with open(path, "rb") as file:
        head = file.read(8)
    if head == _schemas._HDF5_SIGNATURE:
        return _hdf5_listing(path, node)
    if head.startswith(_schemas._TDMS_SIGNATURE):
        return _tdms_listing(path, node)
    raise ValueError(f"{path!r} is neither an HDF5 nor a TDMS file")
