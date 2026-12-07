"""The tree of nodes of an HDF5 or TDMS file, one level at a time (`icoschema.list_tree`).

Version-neutral: it lists what the file has, not what a schema version makes of it, so nodes this package has no
model for are listed like any other. Only names, shapes, dtypes and attributes are read, never the values of a
dataset or a channel: listing a node costs in proportion to the number of its children and their attributes.

HDF5: a node is a group (the root is `/`) or a dataset, addressed by its HDF5 path. A link is listed as a
`soft_link` or `external_link` (with its `target`) and not followed; a committed datatype as a `datatype`.

TDMS: the root `/` has the groups as children (`/<group>`), a group its channels (`/<group>/<channel>`); the
attributes are the TDMS properties. A group name may contain `/`: a path is matched against the group names
first.

A listing can be paged (`offset`, `limit`: a group of 10 000 children is listed a page at a time, with the `total`)
and can show the first values of each dataset or channel (`preview`), reading those values and no others.
`read_node` reads a slice of any dataset or channel, as JSON-safe values, for a viewer.

An HDF5 file with a node whose values or target are outside the file (external storage, a virtual dataset, an
external or soft link) is refused (`icoschema.UnsafeFileError`), and what is read is bounded by `Limits` (see
`icoschema._safety`): attributes too large are left out, texts cut, children capped, previews and slices bounded
in bytes; each such cut is flagged.

See doc/lazy-access.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import math
import os
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from . import _schemas
from ._safety import (
    Limits,
    Oversized,
    default_limits,
    open_hdf5,
    read_attribute,
    read_head,
)

NodeKind = Literal["root", "group", "dataset", "channel", "soft_link", "external_link", "datatype"]

PREVIEW_TEXT = 200
"""The characters of a text value a preview keeps (longer ones are cut, and the preview marked truncated)."""

READ_NODE_VALUES = 1000
"""The most values `read_node` gives by default."""


def _json_safe(value: Any) -> Any:
    """`value` as something `json.dumps` takes (see `icoschema.v2.model.header.json_safe`, of which this is the
    version-neutral copy)."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, float):  # np.float64 is one too: made a plain float
        return float(value) if math.isfinite(value) else str(value)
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
    can't be read).

    `preview` (only when `list_tree` is asked for one, and only for a dataset or channel) is a list of its first
    values in row-major order, JSON-safe (a row of a table as a dict by column), at most the number asked for and
    whole rows of the inner axes (so it can be fewer, also to stay within `Limits.max_read_bytes / 16`);
    `preview_truncated` says whether the node has more values than shown or a text was cut to `PREVIEW_TEXT`
    characters. A node whose values can't be read has a `preview` of `None`.

    `attributes_truncated` says that not every attribute is shown as it is: `truncated_attributes` names the
    ones larger than `Limits.max_attribute_bytes` (not read, `None` in `attributes`) and the texts cut to
    `Limits.max_text` characters, and a node with more than `Limits.max_attributes` attributes shows the first
    ones only."""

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
    preview: list[Any] | None = None
    preview_truncated: bool = False
    attributes_truncated: bool = False
    truncated_attributes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """The node as a JSON-encodable dict (tuples as lists)."""
        result = dataclasses.asdict(self)
        for name in ("shape", "columns", "truncated_attributes"):
            if result[name] is not None:
                result[name] = list(result[name])
        return result


@dataclass(frozen=True)
class TreeListing:
    """A node and a page of its children (one level, in the file's order: by name for HDF5, file order for
    TDMS): the children `offset` to `offset + limit` (all from `offset` with `limit=None`) of `total`."""

    node: TreeNode
    children: tuple[TreeNode, ...]
    total: int = 0
    offset: int = 0
    limit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": self.node.to_dict(),
            "children": [child.to_dict() for child in self.children],
            "total": self.total,
            "offset": self.offset,
            "limit": self.limit,
        }


@dataclass(frozen=True)
class NodeValues:
    """Entries `start` to `stop` of the first axis of a dataset or channel (`read_node`): `values` has one item
    per entry, JSON-safe (a nested list for an entry with inner axes, a dict by column for a row of a table).
    `truncated` says that a text was cut to `Limits.max_text` characters."""

    path: str
    shape: tuple[int, ...]
    dtype: str
    start: int
    stop: int
    values: list[Any]
    columns: tuple[str, ...] | None = None
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        result = dataclasses.asdict(self)
        result["shape"] = list(self.shape)
        if self.columns is not None:
            result["columns"] = list(self.columns)
        return result


# ── values ───────────────────────────────────────────────────────────────────


class _Clip:
    """Makes values JSON-safe, cutting texts to `limit` characters (`None`: no cut) and noting whether it did."""

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.cut = False

    def text(self, value: Any) -> Any:
        if isinstance(value, str) and self.limit is not None and len(value) > self.limit:
            self.cut = True
            return value[: self.limit]
        if isinstance(value, list):
            return [self.text(item) for item in value]
        return value

    def item(self, value: Any, names: tuple[str, ...] | None) -> Any:
        if names:
            return {name: self.text(_json_safe(value[name])) for name in names}
        return self.text(_json_safe(value))


def _first_index(shape: tuple[int, ...], count: int) -> tuple[Any, ...]:
    """The index of the first values of an array of `shape` in row-major order, at most `count` (at least 1) and
    whole rows of the inner axes: `(0, ..., 0, slice(0, m))` for the outermost axis whose inner rows fit."""
    for axis in range(len(shape)):
        inner = math.prod(shape[axis + 1 :])
        if inner <= count:
            return (0,) * axis + (slice(0, min(shape[axis], count // inner)),)
    return (0,) * len(shape)  # not reached: the innermost axis has rows of one value


def _preview(
    read: Any, shape: tuple[int, ...] | None, names: tuple[str, ...] | None, count: int, itemsize: int, max_bytes: int | None
) -> tuple[list[Any], bool]:
    """The first values (at most `count`, and at most `max_bytes` of values of `itemsize` bytes) of an array of
    `shape` that `read(index)` reads a part of."""
    if shape is None:  # an empty (null) dataspace
        return [], False
    size = math.prod(shape)
    if max_bytes is not None:
        count = min(count, max_bytes // max(itemsize, 1))
        if count < 1:  # one value is larger than the bound: none is shown
            return [], size > 0
    if not shape:
        values = [read(())]
    elif size == 0:
        return [], False
    else:
        values = list(np.asarray(read(_first_index(shape, count))).reshape(-1))
    clip = _Clip(PREVIEW_TEXT)
    result = [clip.item(value, names) for value in values]
    return result, clip.cut or len(result) < size


def _with_preview(node: TreeNode, read: Any, count: int, itemsize: int, limits: Limits) -> TreeNode:
    max_bytes = None if limits.max_read_bytes is None else limits.max_read_bytes // 16
    try:
        values, truncated = _preview(read, node.shape, node.columns, count, itemsize, max_bytes)
    except Exception:  # noqa: BLE001 -- a type numpy can't hold: no preview, the listing still works
        return node
    return dataclasses.replace(node, preview=values, preview_truncated=truncated)


def _page_limit(limit: int | None, limits: Limits) -> int | None:
    """`limit`, at most `limits.max_children`."""
    if limits.max_children is None:
        return limit
    return limits.max_children if limit is None else min(limit, limits.max_children)


def _check_page(offset: int, limit: int | None, preview: int) -> None:
    if offset < 0:
        raise ValueError(f"offset must not be negative, got {offset}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must not be negative, got {limit}")
    if preview < 0:
        raise ValueError(f"preview must not be negative, got {preview}")


def _page(items: Any, offset: int, limit: int | None) -> Any:
    return itertools.islice(items, offset, None if limit is None else offset + limit)


# ── HDF5 ─────────────────────────────────────────────────────────────────────


@dataclass
class _Attributes:
    """The attributes of a node as `list_tree` shows them, and what was cut."""

    values: dict[str, Any] = field(default_factory=dict)
    cut: list[str] = field(default_factory=list)
    more: bool = False

    def node(self, node: TreeNode) -> TreeNode:
        if not (self.cut or self.more):
            return node
        return dataclasses.replace(node, attributes_truncated=True, truncated_attributes=tuple(self.cut))


def _shown(names: Any, read: Any, limits: Limits) -> _Attributes:
    """The attributes `names`, each read by `read(name)` (raising `Oversized` for one too large), within
    `limits`: at most `max_attributes` of them, texts cut to `max_text` characters."""
    result = _Attributes()
    for count, name in enumerate(names):
        if limits.max_attributes is not None and count >= limits.max_attributes:
            result.more = True
            break
        clip = _Clip(limits.max_text)
        try:
            result.values[str(name)] = clip.text(_json_safe(read(name)))
        except Oversized:
            result.values[str(name)] = None
            result.cut.append(str(name))
            continue
        except Exception:  # noqa: BLE001 -- an HDF5 type numpy can't hold: unknown
            result.values[str(name)] = None
        if clip.cut:
            result.cut.append(str(name))
    return result


def _attributes(obj: Any, limits: Limits) -> _Attributes:
    return _shown(obj.attrs, lambda name: read_attribute(obj.attrs, name, limits.max_attribute_bytes), limits)


def _join(parent: str, name: str) -> str:
    return f"{parent.rstrip('/')}/{name}"


def _hdf5_node(obj: Any, name: str, path: str, limits: Limits) -> TreeNode:
    shown = _attributes(obj, limits)
    return shown.node(_hdf5_plain_node(obj, name, path, shown.values))


def _hdf5_plain_node(obj: Any, name: str, path: str, attributes: dict[str, Any]) -> TreeNode:
    import h5py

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


def _hdf5_child(group: Any, name: str, path: str, limits: Limits) -> TreeNode:
    import h5py

    # (`open_hdf5` refuses a file with a link that is not a hard link: these are not reached)
    link = group.get(name, getlink=True)
    if isinstance(link, h5py.SoftLink):
        return TreeNode(name, path, "soft_link", False, target=str(link.path))
    if isinstance(link, h5py.ExternalLink):
        return TreeNode(name, path, "external_link", False, target=f"{link.filename}:{link.path}")
    return _hdf5_node(group[name], name, path, limits)


def _hdf5_object(f: Any, path: str, node: str) -> tuple[str, Any]:
    where = "/" + node.strip("/")
    if where != "/" and where not in f:
        raise KeyError(f"{path!r} has no node {node!r}")
    return where, f[where]


def _hdf5_preview(group: Any, name: str, node: TreeNode, count: int, limits: Limits) -> TreeNode:
    import h5py

    if not count or node.kind != "dataset":
        return node
    dataset = group[name]
    if not isinstance(dataset, h5py.Dataset):
        return node
    return _with_preview(node, dataset.__getitem__, count, dataset.dtype.itemsize, limits)


def _hdf5_listing(path: str, node: str, offset: int, limit: int | None, preview: int, limits: Limits) -> TreeListing:
    import h5py

    with open_hdf5(path, "r", limits) as f:
        where, obj = _hdf5_object(f, path, node)
        name = where.rpartition("/")[2]
        this = _hdf5_node(obj, name, where, limits)
        if where != "/":
            this = _hdf5_preview(obj.parent, name, this, preview, limits)
        if not isinstance(obj, h5py.Group):
            return TreeListing(this, (), 0, offset, limit)
        limit = _page_limit(limit, limits)
        children = tuple(
            _hdf5_preview(obj, child, _hdf5_child(obj, child, _join(where, child), limits), preview, limits)
            for child in _page(obj, offset, limit)
        )
        return TreeListing(this, children, len(obj), offset, limit)


# ── TDMS ─────────────────────────────────────────────────────────────────────


def _properties(obj: Any, limits: Limits) -> _Attributes:
    properties = obj.properties
    return _shown(properties, properties.__getitem__, limits)


def _tdms_group(group: Any, limits: Limits) -> TreeNode:
    count = len(group.channels)
    shown = _properties(group, limits)
    return shown.node(TreeNode(str(group.name), "/" + str(group.name), "group", count > 0, shown.values, child_count=count))


def _tdms_channel(group: Any, channel: Any, limits: Limits) -> TreeNode:
    dtype = channel.dtype
    shown = _properties(channel, limits)
    return shown.node(
        TreeNode(
            str(channel.name),
            f"/{group.name}/{channel.name}",
            "channel",
            False,
            shown.values,
            shape=(len(channel),),
            dtype=None if dtype is None else str(dtype),
        )
    )


def _tdms_file(path: str) -> Any:
    import tdmspy

    try:
        return tdmspy.read(path)
    except tdmspy.TdmsFormatError as error:
        raise ValueError(f"{path}: {error}") from error


def _tdms_find(tdms: Any, path: str, node: str) -> tuple[Any, Any]:
    """`(None, None)` for the root, `(group, None)` for a group, `(group, channel)` for a channel."""
    rest = node.removeprefix("/")
    if rest in ("", "/"):
        return None, None
    if rest in tdms:
        return tdms[rest], None
    for group in tdms.groups:
        prefix = f"{group.name}/"
        if rest.startswith(prefix) and rest[len(prefix) :] in group:
            return group, group[rest[len(prefix) :]]
    raise KeyError(f"{path!r} has no node {node!r}")


def _tdms_reader(channel: Any) -> Any:
    """`read(index)` for a channel: only the first-axis slice of `_first_index` is ever asked for."""

    def read(index: tuple[Any, ...]) -> np.ndarray:
        part = index[0] if index else slice(0, len(channel))
        return np.asarray(channel.read(part.start or 0, part.stop))

    return read


def _tdms_channel_node(group: Any, channel: Any, preview: int, limits: Limits) -> TreeNode:
    node = _tdms_channel(group, channel, limits)
    if not preview:
        return node
    return _with_preview(node, _tdms_reader(channel), preview, _itemsize(channel.dtype), limits)


def _itemsize(dtype: Any) -> int:
    """The bytes of one value of a TDMS channel of `dtype` (8 if it is not a numpy type)."""
    try:
        return int(np.dtype(dtype).itemsize) if dtype is not None else 8
    except TypeError:
        return 8


def _tdms_listing(path: str, node: str, offset: int, limit: int | None, preview: int, limits: Limits) -> TreeListing:
    tdms = _tdms_file(path)
    group, channel = _tdms_find(tdms, path, node)
    if channel is not None:
        return TreeListing(_tdms_channel_node(group, channel, preview, limits), (), 0, offset, limit)
    limit = _page_limit(limit, limits)
    if group is None:
        groups = list(tdms.groups)
        shown = _properties(tdms, limits)
        root = shown.node(TreeNode("", "/", "root", bool(groups), shown.values, child_count=len(groups)))
        children = tuple(_tdms_group(item, limits) for item in _page(groups, offset, limit))
        return TreeListing(root, children, len(groups), offset, limit)
    channels = list(group.channels)
    children = tuple(_tdms_channel_node(group, item, preview, limits) for item in _page(channels, offset, limit))
    return TreeListing(_tdms_group(group, limits), children, len(channels), offset, limit)


# ── the API ──────────────────────────────────────────────────────────────────


def _file_kind(path: str) -> Literal["hdf5", "tdms"]:
    head = read_head(path)
    if head == _schemas._HDF5_SIGNATURE:
        return "hdf5"
    if head.startswith(_schemas._TDMS_SIGNATURE):
        return "tdms"
    raise ValueError(f"{path!r} is neither an HDF5 nor a TDMS file")


def list_tree(
    path: str | os.PathLike[str],
    node: str = "/",
    *,
    offset: int = 0,
    limit: int | None = None,
    preview: int = 0,
    limits: Limits | None = None,
) -> TreeListing:
    """The node `node` of the HDF5 or TDMS file at `path` and its children (one level): names, kinds, shapes,
    dtypes and attributes. List a child's `path` to go one level deeper.

    `offset` and `limit` page the children (`limit=None`: all from `offset`, but never more than
    `limits.max_children`; `TreeListing.limit` is the one used); `TreeListing.total` is how many there are. With
    `preview=n`, the node and each listed child that is a dataset or channel get their first `n` values
    (`TreeNode.preview`); no other values are read. Attributes are read within `limits` (default
    `icoschema.Limits()`, see `TreeNode.attributes_truncated`). Raises `KeyError` for a node the file doesn't
    have, `icoschema.UnsafeFileError` (a `ValueError`) for an HDF5 file this package refuses (a node whose values
    or target are outside the file, or more nodes than `limits` allow) and `ValueError` for a file that is
    neither HDF5 nor TDMS, or a negative `offset`, `limit` or `preview`."""
    path = os.fspath(path)
    limits = limits or default_limits()
    _check_page(offset, limit, preview)
    if _file_kind(path) == "hdf5":
        return _hdf5_listing(path, node, offset, limit, preview, limits)
    return _tdms_listing(path, node, offset, limit, preview, limits)


def _bounds(start: int, stop: int | None, length: int) -> tuple[int, int]:
    if start < 0 or (stop is not None and stop < 0):
        raise ValueError(f"start and stop must not be negative, got {start}, {stop}")
    stop = length if stop is None else min(stop, length)
    return min(start, stop), stop


def read_node(
    path: str | os.PathLike[str],
    node: str,
    start: int = 0,
    stop: int | None = None,
    *,
    max_values: int = READ_NODE_VALUES,
    limits: Limits | None = None,
) -> NodeValues:
    """Entries `start` to `stop` of the first axis of the dataset (HDF5) or channel (TDMS) `node` of the file at
    `path`, as JSON-safe values, for any dataset of the file (modelled or not). `stop` is clamped to the length
    and to `start` plus as many entries as hold at most `max_values` values and `limits.max_read_bytes` bytes
    (`NodeValues.stop` says where it ended); a scalar dataset is one entry. Only that slice is read. A text is cut
    to `limits.max_text` characters (`NodeValues.truncated`). `limits` defaults to `icoschema.Limits()`.

    Raises `KeyError` for a node the file doesn't have, `ValueError` for a node that is not a dataset or channel,
    for one entry of more than `max_values` values or `limits.max_read_bytes` bytes (read such a dataset with
    `open_arrays` or by slices of a smaller one), for a negative `start` or `stop`, and for a file that is
    neither HDF5 nor TDMS, and `icoschema.UnsafeFileError` (a `ValueError`) for an HDF5 file this package
    refuses (see `list_tree`)."""
    path = os.fspath(path)
    limits = limits or default_limits()
    if max_values < 1:
        raise ValueError(f"max_values must be positive, got {max_values}")
    if _file_kind(path) == "hdf5":
        return _hdf5_values(path, node, start, stop, max_values, limits)
    return _tdms_values(path, node, start, stop, max_values, limits)


def _entries(array: np.ndarray, names: tuple[str, ...] | None, clip: _Clip) -> list[Any]:
    if names:
        if array.ndim <= 1:
            return [clip.item(row, names) for row in array.reshape(-1)]
        return clip.text(_json_safe(array.tolist()))
    return [clip.item(value, None) for value in array]


def _entry_count(start: int, stop: int, inner: int, itemsize: int, max_values: int, max_bytes: int | None, where: str) -> int:
    """`stop`, moved closer to `start` so that the entries hold at most `max_values` values and `max_bytes`."""
    if inner > max_values:
        raise ValueError(f"an entry of {where!r} has {inner} values, more than max_values={max_values}")
    stop = min(stop, start + max_values // max(inner, 1))
    if max_bytes is not None:
        entry_bytes = max(inner, 1) * max(itemsize, 1)
        if entry_bytes > max_bytes:
            raise ValueError(f"an entry of {where!r} has {entry_bytes} bytes, more than Limits.max_read_bytes={max_bytes}")
        stop = min(stop, start + max_bytes // entry_bytes)
    return stop


def _hdf5_values(path: str, node: str, start: int, stop: int | None, max_values: int, limits: Limits) -> NodeValues:
    import h5py

    clip = _Clip(limits.max_text)
    with open_hdf5(path, "r", limits) as f:
        where, obj = _hdf5_object(f, path, node)
        if not isinstance(obj, h5py.Dataset):
            raise ValueError(f"{where!r} in {path!r} is not a dataset")  # noqa: TRY004 -- a node, not an argument type
        names = tuple(obj.dtype.names) if obj.dtype.names else None
        shape = tuple(int(n) for n in obj.shape) if obj.shape is not None else ()
        if obj.shape is None:
            return NodeValues(where, (), str(obj.dtype), 0, 0, [], names)
        if not shape:
            _entry_count(0, 1, 1, obj.dtype.itemsize, max_values, limits.max_read_bytes, where)
            value = obj[()]
            values = [clip.item(value, names)]
            return NodeValues(where, (), str(obj.dtype), 0, 1, values, names, clip.cut)
        inner = math.prod(shape[1:])
        start, stop = _bounds(start, stop, shape[0])
        stop = _entry_count(start, stop, inner, obj.dtype.itemsize, max_values, limits.max_read_bytes, where)
        array = obj[start:stop] if stop > start else np.empty((0, *shape[1:]), dtype=obj.dtype)
        values = _entries(np.asarray(array), names, clip)
        return NodeValues(where, shape, str(obj.dtype), start, stop, values, names, clip.cut)


def _tdms_values(path: str, node: str, start: int, stop: int | None, max_values: int, limits: Limits) -> NodeValues:
    tdms = _tdms_file(path)
    group, channel = _tdms_find(tdms, path, node)
    if channel is None:
        raise ValueError(f"{node!r} in {path!r} is not a channel")
    length = len(channel)
    start, stop = _bounds(start, stop, length)
    dtype = channel.dtype
    stop = _entry_count(start, stop, 1, _itemsize(dtype), max_values, limits.max_read_bytes, node)
    values = np.asarray(channel.read(start, stop)) if stop > start else np.empty(0)
    clip = _Clip(limits.max_text)
    entries = _entries(values, None, clip)
    return NodeValues(
        f"/{group.name}/{channel.name}", (length,), "unknown" if dtype is None else str(dtype), start, stop, entries, None, clip.cut
    )
