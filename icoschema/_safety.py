"""What the readers of this package refuse, and how much they read at most (`UnsafeFileError`, `Limits`).

**Files that are refused.** HDF5 can keep a dataset's values in other files of the file system: *external raw
storage* (`create_dataset(..., external=[(path, offset, size)])`), *virtual datasets* (VDS, a dataset mapped
from other files), and *external links* (a node that is a path in another HDF5 file). A *soft link* names a path
that HDF5 resolves when it is followed. A file that has any of these could make a reader that opens it (an
upload, say) read the bytes of another file of the machine and hand them on. `check_hdf5` refuses such a file as
a whole (`UnsafeFileError`), before anything of it is read: every reader of `read_header`, `open_arrays`,
`list_tree`, `read_node`, `convert`/`compact`, the attachment functions and the in-place writers opens an HDF5
file through `open_hdf5`. Nothing of such a file is read, listed or copied; the error names the node (its path
in the HDF5 file), never a path of the file system. Only hard links, and datasets whose values are inside the
file, are accepted.

The same check bounds the size of what a reader walks: a file with more than `Limits.max_nodes` links, or nested
deeper than `Limits.max_depth` groups, is refused too (the readers walk the whole tree, some of them by
recursion).

**How much is read.** `Limits` holds the bounds of the readers that show a file to a person (`list_tree`,
`read_node`, `read_header`): attributes larger than `max_attribute_bytes` are not read (their size is known
before for every fixed-size type; a variable-length text is read once and then dropped), texts are cut to
`max_text` characters, a node shows at most `max_attributes` attributes, a listing at most `max_children` children
and a preview or `read_node` at most `max_read_bytes`. What was cut or left out is flagged where it was (see
`TreeNode`, `NodeValues`, `FileHeader.skipped_attributes`). Every function that takes `limits=` takes a `Limits`
with other values (`Limits(max_attribute_bytes=10_000_000)`); `None` in a field means no bound.

See doc/lazy-access.md ("Files that are refused", "Limits").
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import h5py


class UnsafeFileError(ValueError):
    """An HDF5 file this package refuses to read: it has a node whose values or target are outside the file
    (external storage, a virtual dataset, an external or soft link), or more nodes or deeper nesting than the
    `Limits` allow. `node` is the path of the node in the HDF5 file (never a path of the file system)."""

    def __init__(self, node: str, reason: str) -> None:
        self.node = node
        self.reason = reason
        super().__init__(f"refused: the node {node!r} {reason}")


class FileBusyError(OSError):
    """The file is in use in a way that stops this open: another process (or, for a write, any reader of this
    process) has it open and HDF5's file locking refuses a second one. Nothing is changed and nothing waits: the
    caller can try again later. Every other I/O problem (no such file, no permission, a full disk) stays the
    plain `OSError` it was."""


_BUSY_MESSAGES = ("unable to lock file", "already open")


def _busy(error: OSError) -> bool:
    text = str(error).lower()
    # Windows reports a lock held by another process (ERROR_LOCK_VIOLATION, 33) as a `PermissionError`
    if isinstance(error, PermissionError) and "getlasterror() = 33" not in text:
        return False
    return not isinstance(error, FileNotFoundError) and any(m in text for m in _BUSY_MESSAGES)


_IS_WINDOWS = os.name == "nt"
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def read_head(path: str | os.PathLike[str]) -> bytes:
    """The first 8 bytes of the file at `path`, which tell its kind. On Windows the file locks are mandatory, so
    a plain read of a file that another *process* is writing is refused: a `FileBusyError`, as on other systems.
    A file that this process itself has open for writing is refused the same way, although HDF5 lets the process
    open it again (it shares its own open file); that case is answered by opening it with HDF5, which gives the
    HDF5 signature."""
    with open(path, "rb") as file:  # no permission to read the file is an error here, not in `read`
        try:
            return file.read(8)
        except PermissionError as error:
            if not _IS_WINDOWS:
                raise
            if _opens_here(path):
                return _HDF5_SIGNATURE
            raise FileBusyError(f"the file is in use (another writer has it open): {error}") from error


def _opens_here(path: str | os.PathLike[str]) -> bool:
    """Whether HDF5 opens the file for reading: true for an HDF5 file this process has open itself, false for one
    that another process holds, and for a file that is not HDF5"""
    import h5py

    try:
        with h5py.File(path, "r"):
            return True
    except OSError:
        return False


@dataclasses.dataclass(frozen=True)
class Limits:
    """How much the readers read at most (see the module's doc). `None` in a field means no bound."""

    max_nodes: int | None = 100
    """Links in an HDF5 file (groups, datasets, ...: every name in it); a file with more is refused. A
    recording has about 2 to 15, a long computation chain some dozens; raise it (or use `None`) for a file
    that is meant to have more."""
    max_depth: int | None = 64
    """Groups nested in an HDF5 file; a file with deeper ones is refused."""
    max_attribute_bytes: int | None = 1 << 20
    """Bytes of one attribute (HDF5) that `read_header` and `list_tree` read; a larger one is left out."""
    max_attributes: int | None = 1000
    """Attributes (or TDMS properties) of one node that `list_tree` and `read_header` show."""
    max_text: int | None = 4096
    """Characters of a text attribute that `list_tree` shows, and of a text value that `read_node` gives."""
    max_children: int | None = 10_000
    """Children `list_tree` lists at a time (whatever its `limit` says)."""
    max_read_bytes: int | None = 16 << 20
    """Bytes `read_node` reads at a time (with `max_values`), and a preview of `list_tree` per node (a 16th)."""


_default_limits = Limits()


def default_limits() -> Limits:
    """The `Limits` every reader uses when it is not given its own (`limits=`)."""
    return _default_limits


def set_default_limits(limits: Limits) -> None:
    """Replace the `Limits` that readers use when they are not given their own, for the whole process.
    A server that wants a higher `max_nodes` than the default sets it once at start up."""
    global _default_limits
    _default_limits = limits

_HARD = 0  # h5py.h5l.TYPE_HARD


def _text(name: bytes | str) -> str:
    return name.decode("utf-8", errors="replace") if isinstance(name, bytes) else str(name)


def _path(name: bytes | str) -> str:
    text = _text(name)
    return "/" if text in (".", "") else "/" + text.lstrip("/")


def check_hdf5(f: h5py.File, limits: Limits | None = None) -> None:
    """Raise `UnsafeFileError` unless every link of the open HDF5 file `f` is a hard link, every dataset keeps
    its values inside the file (no external storage, no virtual layout), and the file has at most
    `limits.max_nodes` links nested at most `limits.max_depth` deep. Reads only the structure of the file
    (link and object headers), never a value."""
    import h5py

    limits = limits or default_limits()
    count = 0

    def on_link(name: bytes, info: Any) -> tuple[str, str] | None:
        nonlocal count
        count += 1
        if limits.max_nodes is not None and count > limits.max_nodes:
            return "/", (
                f"has more than {limits.max_nodes} nodes below it, which is more than this reader processes "
                f"(Limits.max_nodes = {limits.max_nodes}; pass a higher limit to open the file)"
            )
        if limits.max_depth is not None and _text(name).count("/") + 1 > limits.max_depth:
            return _path(name), f"is nested deeper than {limits.max_depth} groups (Limits.max_depth)"
        if info.type != _HARD:
            kind = "an external link" if info.type == h5py.h5l.TYPE_EXTERNAL else "a soft link"
            if info.type not in (h5py.h5l.TYPE_EXTERNAL, h5py.h5l.TYPE_SOFT):
                kind = "a user-defined link"
            return _path(name), f"is {kind}: only hard links are read"
        return None

    found = f.id.links.visit(on_link, info=True)
    if found:
        raise UnsafeFileError(*found)

    def on_object(name: bytes, info: Any) -> tuple[str, str] | None:
        if info.type != h5py.h5o.TYPE_DATASET:
            return None
        dataset = h5py.h5d.open(f.id, name)
        plist = dataset.get_create_plist()
        if plist.get_layout() == h5py.h5d.VIRTUAL:
            return _path(name), "is a virtual dataset (its values are in other files)"
        if plist.get_external_count() > 0:
            return _path(name), "has external storage (its values are in other files)"
        return None

    found = h5py.h5o.visit(f.id, on_object, info=True)
    if found:
        raise UnsafeFileError(*found)


def _open_unlocked(path: str | os.PathLike[str], mode: str) -> h5py.File:
    """`h5py.File(path, mode)`; a refusal by the file locking is a `FileBusyError`."""
    import h5py

    try:
        return h5py.File(path, mode)
    except OSError as error:
        if _busy(error):
            raise FileBusyError(f"the file is in use (another reader or writer has it open): {error}") from error
        raise


def open_hdf5(path: str | os.PathLike[str], mode: str = "r", limits: Limits | None = None) -> h5py.File:
    """`h5py.File(path, mode)`, checked by `check_hdf5` (closed again if it is refused). For a mode that writes,
    the file is checked read-only first: opening an HDF5 file for writing changes its superblock, and a refused
    file is left as it was."""

    if mode != "r":
        with _open_unlocked(path, "r") as f:
            check_hdf5(f, limits)
    f = _open_unlocked(path, mode)
    try:
        check_hdf5(f, limits)
    except BaseException:
        f.close()
        raise
    return f


# ── attributes within limits ─────────────────────────────────────────────────


def _value_bytes(value: Any) -> int:
    """About the bytes `value` (an attribute as h5py gives it) takes, its texts counted by their length."""
    if isinstance(value, str | bytes):
        return len(value)
    try:
        import numpy as np

        array = np.asarray(value)
    except Exception:  # noqa: BLE001 -- not an array: count it as small
        return 0
    if array.dtype.kind == "O":
        return sum(_value_bytes(item) for item in array.ravel())
    return int(array.nbytes)


class Oversized(Exception):
    """An attribute larger than the limit (raised by `read_attribute`)."""


def read_attribute(attrs: Any, name: str, max_bytes: int | None) -> Any:
    """The attribute `name` of `attrs` (an `h5py.AttributeManager`), raising `Oversized` without reading it if it
    takes more than `max_bytes` in the file, or (a variable-length one) after reading it if its value does."""
    if max_bytes is not None:
        try:
            stored = int(attrs.get_id(name).get_storage_size())
        except Exception:  # noqa: BLE001 -- unknown: read it and measure
            stored = 0
        if stored > max_bytes:
            raise Oversized(name)
    value = attrs[name]
    if max_bytes is not None and _value_bytes(value) > max_bytes:
        raise Oversized(name)
    return value


class CappedAttributes:
    """An `h5py.AttributeManager` (of the node `where`) as the header readers use it (`in`, `[]`, `get`, iteration),
    with attributes larger than `max_bytes` treated as absent and noted in `skipped` (`"<node>@<name>"`). A
    required one (read with `[]`) raises `ValueError` instead."""

    def __init__(self, attrs: Any, where: str, max_bytes: int | None, skipped: list[str]) -> None:
        self._attrs = attrs
        self._where = where
        self._max_bytes = max_bytes
        self._skipped = skipped
        self._cache: dict[str, Any] = {}

    def _read(self, name: str) -> Any:
        if name not in self._cache:
            try:
                self._cache[name] = read_attribute(self._attrs, name, self._max_bytes)
            except Oversized:
                self._cache[name] = _OVERSIZED
                self._skipped.append(f"{self._where}@{name}")
        return self._cache[name]

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._attrs and self._read(name) is not _OVERSIZED

    def __getitem__(self, name: str) -> Any:
        value = self._read(name)
        if value is _OVERSIZED:
            raise ValueError(
                f"attribute {name!r} of {self._where!r} is larger than {self._max_bytes} bytes (Limits.max_attribute_bytes)"
            )
        return value

    def get(self, name: str, default: Any = None) -> Any:
        value = self._read(name) if name in self._attrs else _OVERSIZED
        return default if value is _OVERSIZED else value

    def __iter__(self) -> Iterator[str]:
        return iter(self._attrs)

    def __len__(self) -> int:
        return len(self._attrs)

    def get_id(self, name: str) -> Any:
        return self._attrs.get_id(name)

    def skip_rest(self, shown: int) -> None:
        """Note that only the first `shown` attributes were read."""
        self._skipped.append(f"{self._where}@... ({len(self._attrs) - shown} more attributes)")


_OVERSIZED = object()


class AttributeReader:
    """Reads the attributes of the nodes of one file within `max_bytes` each (`None`: no bound), and notes the
    ones it left out in `skipped` (`"<node>@<name>"`)."""

    def __init__(self, max_bytes: int | None) -> None:
        self.max_bytes = max_bytes
        self.skipped: list[str] = []

    def __call__(self, node: Any) -> CappedAttributes:
        """The attributes of `node` (an h5py group or dataset)."""
        return CappedAttributes(node.attrs, str(node.name), self.max_bytes, self.skipped)
