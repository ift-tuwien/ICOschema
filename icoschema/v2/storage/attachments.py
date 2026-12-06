"""The pictures and embedded files of an HDF5 file .

Layout: `/pictures/<name>` is a one-dimensional array of byte strings (one image each, base64 text) and
`/files/<name>` a one-dimensional `uint8` array with the content of a file, and the attributes `size` (bytes),
`mime` and `original_name`.

Files of format 2.0 and files of schema version 1 from the data acquisition have them elsewhere: picture sets as
arrays at the root with "picture" in their name, embedded files under `/embedded_files/` (same layout as
`/files/`). `load_attachments` finds them there too. Anything in these places that doesn't have the layout is
preserved as it is (see `preserved.py`), never dropped.

The functions that take a `path` change a file in place without loading the rest of it (a measurement can be
large) and need a file of schema version 2. They only look at `/pictures/` and `/files/`, except `read_picture`
and `read_file`, which also find a picture set or a file where the data acquisition put them (as `read_header`
lists them).

This module is an internal implementation detail; use `DatasetBundle.with_picture`/`with_file`, or the
functions below, via `icoschema.v2.attachments`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import BinaryIO

import h5py
import numpy as np

from icoschema._durable import fsync_file
from icoschema._safety import open_hdf5

from ..model.attachments import (
    DEFAULT_MIME,
    EmbeddedFile,
    EmbeddedFileInfo,
    check_attachment_name,
)
from .preserved import (
    COMPRESSION,
    Preserved,
    RawNode,
    capture_attrs,
    capture_group_attrs,
    capture_node,
)

logger = logging.getLogger(__name__)

PICTURES_GROUP = "pictures"
FILES_GROUP = "files"
LEGACY_FILES_GROUP = "embedded_files"
FORMAT_VERSION_ATTR = "icoschema_format_version"

_FILE_ATTRS = ("size", "mime", "original_name")


def _text(attrs: h5py.AttributeManager, name: str) -> str | None:
    if name not in attrs:
        return None
    value = attrs[name]
    return value.decode() if isinstance(value, bytes) else str(value)


# ── pictures and files <-> datasets ──────────────────────────────────────────


def picture_images(obj: object) -> list[str] | None:
    """The images of `obj` if it is a picture set (a one-dimensional array of byte strings), else `None`."""
    if not isinstance(obj, h5py.Dataset) or obj.ndim != 1:
        return None
    if obj.dtype.kind == "S":
        values = obj[()]
    elif h5py.check_string_dtype(obj.dtype) is not None:
        values = [v if isinstance(v, bytes) else str(v).encode() for v in obj[()]]
    else:
        return None
    try:
        return [bytes(value).decode("utf-8") for value in values]
    except UnicodeDecodeError:
        return None


def picture_array(images: list[str]) -> np.ndarray:
    encoded = [image.encode("utf-8") for image in images]
    width = max((len(value) for value in encoded), default=1) or 1
    return np.array(encoded, dtype=f"S{width}")


def embedded_file(obj: object) -> EmbeddedFile | None:
    """The file `obj` holds if it is an embedded file (a one-dimensional `uint8` array), else `None`."""
    if not isinstance(obj, h5py.Dataset) or obj.ndim != 1 or obj.dtype != np.uint8:
        return None
    return EmbeddedFile(
        content=obj[()].tobytes(),
        mime=_text(obj.attrs, "mime") or DEFAULT_MIME,
        original_name=_text(obj.attrs, "original_name"),
    )


def embedded_file_info(obj: object, name: str = "") -> EmbeddedFileInfo | None:
    """What `obj` says about the embedded file it holds (without reading it), else `None`."""
    if not isinstance(obj, h5py.Dataset) or obj.ndim != 1 or obj.dtype != np.uint8:
        return None
    size = obj.attrs.get("size")
    return EmbeddedFileInfo(
        name=name,
        size=int(size) if size is not None else int(obj.shape[0]),
        mime=_text(obj.attrs, "mime") or DEFAULT_MIME,
        original_name=_text(obj.attrs, "original_name") or name,
    )


def _create(parent: h5py.Group, name: str, data: np.ndarray) -> h5py.Dataset:
    return parent.create_dataset(name, data=data, **(COMPRESSION if data.size > 1 else {}))


def _store_picture(group: h5py.Group, name: str, images: list[str]) -> None:
    _create(group, name, picture_array(images))


def _store_file(group: h5py.Group, name: str, file: EmbeddedFile) -> None:
    dataset = _create(group, name, np.frombuffer(file.content, dtype=np.uint8))
    dataset.attrs["size"] = len(file.content)
    dataset.attrs["mime"] = file.mime
    dataset.attrs["original_name"] = file.original_name if file.original_name is not None else name


def write_attachments(
    f: h5py.File, pictures: dict[str, list[str]], files: dict[str, EmbeddedFile]
) -> None:
    """Write the `/pictures/` and `/files/` groups of a bundle (a group only if there is something in it)."""
    if pictures:
        group = f.create_group(PICTURES_GROUP)
        for name, images in pictures.items():
            _store_picture(group, check_attachment_name(name, "picture"), list(images))
    if files:
        group = f.create_group(FILES_GROUP)
        for name, file in files.items():
            _store_file(group, check_attachment_name(name, "file"), file)


# ── read: bundle ─────────────────────────────────────────────────────────────


@dataclass
class Attachments:
    pictures: dict[str, list[str]] = field(default_factory=dict)
    files: dict[str, EmbeddedFile] = field(default_factory=dict)
    claimed: set[str] = field(default_factory=set)
    """The names at the root of the file that hold attachments (so they are not also preserved as unknown)."""
    preserved: Preserved = field(default_factory=Preserved)


def _load_group(f: h5py.File, group_name: str, result: Attachments, *, legacy: bool, take: str) -> None:
    group = f.get(group_name)
    if not isinstance(group, h5py.Group):
        return
    result.claimed.add(group_name)
    target = result.pictures if take == "pictures" else result.files
    new_group = PICTURES_GROUP if take == "pictures" else FILES_GROUP
    known_attrs = _FILE_ATTRS if take == "files" else ()
    leftovers: dict[str, RawNode] = {}
    for name in group:
        obj = group[name]
        value = picture_images(obj) if take == "pictures" else embedded_file(obj)
        if value is None or name in target:
            node = capture_node(group, name)
            if node is not None:
                leftovers[name] = node
            continue
        target[name] = value  # type: ignore[assignment]
        # attributes the layout doesn't know stay with the dataset, in its place in the new layout
        capture_group_attrs(obj, f"{new_group}/{name}", known_attrs, result.preserved)
    own = capture_attrs(group, bookkeeping=True)
    if legacy:
        # what is left of the old group (it may be nothing, then it is not written again)
        if own or leftovers:
            result.preserved.nodes[group_name] = RawNode("group", attrs=own, children=leftovers)
    else:
        for name, node in leftovers.items():
            result.preserved.nodes[f"{group_name}/{name}"] = node
        if own:
            result.preserved.attrs.setdefault(group_name, {}).update(own)


def load_attachments(f: h5py.File, known_root: set[str]) -> Attachments:
    """The pictures and embedded files of `f`, wherever they are stored, and what was found with them that
    isn't one (preserved). `known_root` are the root names that belong to something else."""
    result = Attachments()
    _load_group(f, PICTURES_GROUP, result, legacy=False, take="pictures")
    _load_group(f, FILES_GROUP, result, legacy=False, take="files")
    _load_group(f, LEGACY_FILES_GROUP, result, legacy=True, take="files")
    for name in list(f):
        if name in known_root or name in result.claimed or "picture" not in name.lower():
            continue
        images = picture_images(f[name])
        if images is None or name in result.pictures:
            continue
        result.pictures[name] = images
        result.claimed.add(name)
        capture_group_attrs(f[name], f"{PICTURES_GROUP}/{name}", (), result.preserved)
    return result


# ── in place ─────────────────────────────────────────────────────────────────


def _open(path: str, mode: str) -> h5py.File:
    """The file `path` of schema version 2, open in `mode`; refused (`icoschema.UnsafeFileError`) if it has a
    node whose values or target are outside the file (see `icoschema._safety`)."""
    f = open_hdf5(path, mode)
    version = f.attrs.get(FORMAT_VERSION_ATTR)
    text = version.decode() if isinstance(version, bytes) else version
    if text is None or not str(text).startswith("2."):
        f.close()
        raise ValueError(
            f"{path!r} is not a file of schema version 2 (format version {text!r}); "
            "migrate it first (icoschema.migrate.convert_file)"
        )
    return f


def _group_for_write(f: h5py.File, group_name: str, name: str, kind: str, overwrite: bool) -> h5py.Group:
    check_attachment_name(name, kind)
    group = f.require_group(group_name)
    if name in group:
        if not overwrite:
            raise ValueError(f"{kind} {name!r} already exists (pass overwrite=True to replace it)")
        del group[name]
    return group


def add_picture_to_open_file(f: h5py.File, name: str, images: list[str], *, overwrite: bool = False) -> None:
    check_attachment_name(name, "picture")
    if name in _legacy_picture_names(f):  # a name is one picture set, wherever the data acquisition put it
        group = f.get(PICTURES_GROUP)
        if not overwrite and not (isinstance(group, h5py.Group) and name in group):
            raise ValueError(f"picture {name!r} already exists (pass overwrite=True to replace it)")
        if overwrite:
            del f[name]  # the new set goes to `/pictures/`
    group = _group_for_write(f, PICTURES_GROUP, name, "picture", overwrite)
    _store_picture(group, name, list(images))


def _drop_legacy_file(f: h5py.File, name: str) -> bool:
    """Remove the embedded file `name` from `/embedded_files/` if it is one; `True` if it was there. The group goes
    with its last file (unless it holds something else or has attributes)."""
    group = f.get(LEGACY_FILES_GROUP)
    if not isinstance(group, h5py.Group) or embedded_file_info(group.get(name)) is None:
        return False
    del group[name]
    if len(group) == 0 and len(group.attrs) == 0:
        del f[LEGACY_FILES_GROUP]
    return True


def _claim_file_name(f: h5py.File, name: str, overwrite: bool) -> h5py.Group:
    """`/files/` ready for a new file `name`: one name is one file, whichever group holds it (`/files/` or the
    legacy `/embedded_files/`); an existing one needs `overwrite` and is removed (the new one goes to `/files/`)."""
    check_attachment_name(name, "file")
    group = f.require_group(FILES_GROUP)
    legacy = f.get(LEGACY_FILES_GROUP)
    in_legacy = isinstance(legacy, h5py.Group) and embedded_file_info(legacy.get(name)) is not None
    if name in group or in_legacy:
        if not overwrite:
            raise ValueError(f"file {name!r} already exists (pass overwrite=True to replace it)")
        if name in group:
            del group[name]
        _drop_legacy_file(f, name)
    return group


def add_file_to_open_file(f: h5py.File, name: str, file: EmbeddedFile, *, overwrite: bool = False) -> None:
    _store_file(_claim_file_name(f, name, overwrite), name, file)


def add_picture(path: str, name: str, images: list[str], *, overwrite: bool = False) -> None:
    """Add the picture set `name` (a list of base64 images) to the file `path`, in place. Raises `ValueError`
    if there is one with that name already, unless `overwrite`."""
    with _open(path, "a") as f:
        add_picture_to_open_file(f, name, images, overwrite=overwrite)
    fsync_file(path)


def add_file(
    path: str,
    name: str,
    content: bytes,
    *,
    mime: str | None = None,
    original_name: str | None = None,
    overwrite: bool = False,
) -> None:
    """Add an embedded file stored as `name` to the file `path`, in place. `name` has to be a single HDF5 path
    segment; `original_name` (default `name`) is what the file was called. Raises `ValueError` if there is
    one with that name already, unless `overwrite`."""
    with _open(path, "a") as f:
        add_file_to_open_file(
            f, name, EmbeddedFile(bytes(content), mime or DEFAULT_MIME, original_name), overwrite=overwrite
        )
    fsync_file(path)


def _legacy_picture_names(f: h5py.File) -> list[str]:
    """The picture sets at the root of `f` (where the data acquisition put them: an array with "picture" in its
    name)."""
    return [
        name
        for name in f
        if "picture" in name.lower() and name != PICTURES_GROUP and picture_images(f.get(name)) is not None
    ]


def read_pictures(path: str) -> dict[str, list[str]]:
    """The picture sets of the file `path`, by name: those in `/pictures/`, then those the data acquisition stored
    at the root (a name that is in both is the one in `/pictures/`, as for `read_picture`)."""
    with _open(path, "r") as f:
        result: dict[str, list[str]] = {}
        group = f.get(PICTURES_GROUP)
        if isinstance(group, h5py.Group):
            result = {name: images for name in group if (images := picture_images(group[name])) is not None}
        for name in _legacy_picture_names(f):
            if name not in result and (images := picture_images(f[name])) is not None:
                result[name] = images
        return result


def read_picture(path: str, name: str, index: int = 0) -> str:
    """The image `index` (from 0) of the picture set `name` of the file `path`, as base64 text, reading that image
    only (`read_pictures` reads every set). The set is looked for where `read_header` lists it: `/pictures/<name>`,
    else an array `<name>` at the root with "picture" in its name (where the data acquisition put them). Raises
    `KeyError` if there is no such set, `IndexError` for an index out of range and `ValueError` for an image
    that is not UTF-8 text."""
    with _open(path, "r") as f:
        group = f.get(PICTURES_GROUP)
        if isinstance(group, h5py.Group) and name in group:
            found = group.get(name)
        elif "/" not in name and "picture" in name.lower():
            found = f.get(name)
        else:
            found = None
        if not (
            isinstance(found, h5py.Dataset)
            and found.ndim == 1
            and (found.dtype.kind == "S" or h5py.check_string_dtype(found.dtype) is not None)
        ):
            raise KeyError(name)
        if not 0 <= index < found.shape[0]:
            raise IndexError(f"picture set {name!r} has {found.shape[0]} images, no image {index}")
        value = found[index]
        raw = value if isinstance(value, bytes) else str(value).encode()
        try:
            return bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"image {index} of {name!r} is not UTF-8 (base64) text") from None


def list_files(path: str) -> list[EmbeddedFileInfo]:
    """The embedded files of the file `path`, without their content: those in `/files/`, then those the data
    acquisition stored in `/embedded_files/` (`legacy=True`). A name is one file: where both groups have it,
    `/files/` wins, as for `read_file`."""
    with _open(path, "r") as f:
        infos: list[EmbeddedFileInfo] = []
        seen: set[str] = set()
        for group_name, legacy in ((FILES_GROUP, False), (LEGACY_FILES_GROUP, True)):
            group = f.get(group_name)
            if not isinstance(group, h5py.Group):
                continue
            for name in group:
                info = embedded_file_info(group.get(name), name)
                if info is None or name in seen:
                    continue
                seen.add(name)
                infos.append(dataclasses.replace(info, legacy=legacy))
        return infos


def read_file(path: str, name: str) -> EmbeddedFile:
    """The embedded file `name` of the file `path`: in `/files/`, else in `/embedded_files/` (where the data
    acquisition put them; `read_header` lists both). Raises `KeyError` if there is none."""
    with _open(path, "r") as f:
        for group_name in (FILES_GROUP, LEGACY_FILES_GROUP):
            group = f.get(group_name)
            found = embedded_file(group.get(name)) if isinstance(group, h5py.Group) and name in group else None
            if found is not None:
                return found
        raise KeyError(name)


def remove_file(path: str, name: str) -> None:
    """Remove the embedded file `name` from the file `path`, from `/files/` or from the legacy `/embedded_files/`.
    Raises `KeyError` if there is none."""
    with _open(path, "a") as f:
        group = f.get(FILES_GROUP)
        removed = False
        if isinstance(group, h5py.Group) and name in group:
            del group[name]
            removed = True
        removed = _drop_legacy_file(f, name) or removed
        if not removed:
            raise KeyError(f"no such file: {name!r}")
    fsync_file(path)


FILE_CHUNK = 1 << 20
"""Bytes `add_file_from` and `iter_file` move at a time."""


def add_file_from(
    path: str,
    name: str,
    source: str | os.PathLike[str] | BinaryIO,
    *,
    mime: str | None = None,
    original_name: str | None = None,
    overwrite: bool = False,
    chunk_size: int = FILE_CHUNK,
) -> int:
    """Add an embedded file stored as `name` to the file `path`, in place, reading `source` (a path of the file
    system, or a binary stream) `chunk_size` bytes at a time, so that a large file is never held in memory. Returns
    the size in bytes. As `add_file`; `original_name` defaults to the file name of a path source, else `name`.
    The file is built under the staging group and moved into place when it is complete: an error (or a source that
    fails half way) leaves the file as it was."""
    from .hdf5 import STAGING_GROUP

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    check_attachment_name(name, "file")
    if original_name is None and isinstance(source, str | os.PathLike):
        original_name = os.path.basename(os.fspath(source))
    with contextlib.ExitStack() as stack:
        stream = stack.enter_context(open(source, "rb")) if isinstance(source, str | os.PathLike) else source
        with _open(path, "a") as f:
            if STAGING_GROUP in f:
                del f[STAGING_GROUP]  # only a killed writer leaves it, and no other writer can be at work now
            staged = f"{STAGING_GROUP}/{name}"
            try:
                dataset = f.create_dataset(
                    staged, shape=(0,), maxshape=(None,), dtype=np.uint8, chunks=(chunk_size,), **COMPRESSION
                )
                size = 0
                while block := stream.read(chunk_size):
                    dataset.resize(size + len(block), axis=0)
                    dataset[size : size + len(block)] = np.frombuffer(block, dtype=np.uint8)
                    size += len(block)
                dataset.attrs["size"] = size
                dataset.attrs["mime"] = mime or DEFAULT_MIME
                dataset.attrs["original_name"] = original_name if original_name is not None else name
                _claim_file_name(f, name, overwrite)
                f.move(staged, f"{FILES_GROUP}/{name}")
            finally:
                if STAGING_GROUP in f:
                    del f[STAGING_GROUP]
    fsync_file(path)
    return size


def iter_file(path: str, name: str, chunk_size: int = FILE_CHUNK) -> Iterator[bytes]:
    """The content of the embedded file `name` of the file `path` in pieces of at most `chunk_size` bytes, from
    `/files/` or the legacy `/embedded_files/` (`read_file` reads it whole). The file is open while the iterator
    is; exhaust or close it. Raises `KeyError` (when the first piece is asked for) if there is none."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    with _open(path, "r") as f:
        for group_name in (FILES_GROUP, LEGACY_FILES_GROUP):
            group = f.get(group_name)
            found = group.get(name) if isinstance(group, h5py.Group) and name in group else None
            if embedded_file_info(found) is not None:
                assert isinstance(found, h5py.Dataset)
                for start in range(0, int(found.shape[0]), chunk_size):
                    yield found[start : start + chunk_size].tobytes()
                return
        raise KeyError(f"no such file: {name!r}")
