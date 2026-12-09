"""A small, JSON-safe description of a recording for listing and searching (`icoschema.extract_index`).

Version-neutral, like `_lazy.py`: it reads the header of a file of any schema version (`icoschema.read_header`, so
no sample is read) and turns it into one dict that `json.dumps` takes as it is. The index is what a remote store
keeps next to a recording, so a client can list and filter recordings without downloading them. See doc/index.md.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

from ._lazy import read_header
from ._safety import Limits

INDEX_SCHEMA_VERSION = 1
"""The version of the layout `extract_index` returns. It changes when a key is renamed or removed, not when one is
added."""

DEFAULT_MAX_INDEX_BYTES = 262_144
"""The size limit of an index (as compact JSON, in bytes)."""

MAX_INLINE_TEXT = 2048
"""A text longer than this (characters) in the metadata is not kept in the index (it is an image or a file)."""

_PICTURE_SUFFIX = "_pictures"


class IndexTooLargeError(ValueError):
    """The index of a file is larger than the limit (`max_bytes` of `extract_index`)."""


def _reference(kind: str, **fields: Any) -> dict[str, Any]:
    return {"reference": kind, **fields}


def _text_reference(text: str) -> dict[str, Any]:
    data = text.encode("utf-8")
    return _reference("text", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def strip_attachments(value: Any, key: str | None = None) -> Any:
    """`value` (parsed metadata) without images and files: a list below a key that ends with `_pictures` becomes
    `{"reference": "pictures", "count": n}`, a text longer than `MAX_INLINE_TEXT` becomes
    `{"reference": "text", "bytes": n, "sha256": ...}`. Everything else is kept as it is."""
    if key is not None and key.endswith(_PICTURE_SUFFIX) and isinstance(value, list):
        return _reference("pictures", count=len(value))
    if isinstance(value, dict):
        return {str(k): strip_attachments(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [strip_attachments(item) for item in value]
    if isinstance(value, str) and len(value) > MAX_INLINE_TEXT:
        return _text_reference(value)
    return value


def _parsed(text: str | None) -> Any:
    """A metadata attribute: the JSON it holds (without images and files), else the text itself (if short)."""
    if text is None:
        return None
    try:
        return strip_attachments(json.loads(text))
    except ValueError:
        return strip_attachments(text)


def extract_index(
    path: str | os.PathLike[str],
    *,
    limits: Limits | None = None,
    max_bytes: int = DEFAULT_MAX_INDEX_BYTES,
) -> dict[str, Any]:
    """The index of the HDF5 or TDMS file at `path` (any schema version): what the file is, its sources with their
    channels, sensors and parsed pre and post metadata, and its computations, steps, pictures and embedded files.

    The samples are not read. Pictures and embedded files are not part of the index, only references to them
    (`pictures`: name, path in the file, number of images; `files`: name, path in the file, size, MIME type,
    original name), and so are the images in the metadata (see `strip_attachments`). The result is a dict of plain
    values for `json.dumps`; `index_schema_version` is `INDEX_SCHEMA_VERSION`.

    Raises `icoschema.UnsafeFileError` for a file `read_header` refuses, `IndexTooLargeError` if the index is
    larger than `max_bytes`."""
    header = read_header(path, limits=limits)
    sources = []
    for source, plain in zip(header.sources, header.to_dict()["sources"], strict=True):
        plain["pre_metadata"] = _parsed(source.pre_metadata)
        plain["post_metadata"] = _parsed(source.post_metadata)
        plain["additional_data"] = _parsed(source.additional_data)
        sources.append(plain)

    index = {
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "file": {
            "size": header.file_size,
            "file_format": header.file_format,
            "format_version": header.format_version,
            "schema_version": header.schema_version,
            "provenance": header.to_dict()["provenance"],
        },
        "sources": sources,
        "computations": [
            {
                "key": item.key,
                "shape": list(item.shape),
                "dtype": item.dtype,
                "source": item.source,
                "unit": item.unit,
                "produced_by": item.produced_by,
                "produced_at": item.produced_at,
            }
            for item in header.computations
        ],
        "steps": [
            {
                "node": step.node,
                "step_index": step.step_index,
                "producer": step.producer,
                "status": step.status,
                "summary": step.summary,
            }
            for step in header.steps
        ],
        "pictures": [
            {"name": p.name, "path": p.path, "count": p.count} for p in header.pictures
        ],
        "files": [
            {
                "name": f.name,
                "path": f.path,
                "size": f.size,
                "mime": f.mime,
                "original_name": f.original_name,
            }
            for f in header.files
        ],
    }
    size = len(
        json.dumps(index, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    if size > max_bytes:
        raise IndexTooLargeError(
            f"the index of {os.fspath(path)} is {size} bytes, more than the {max_bytes} allowed"
        )
    return index
