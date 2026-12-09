# An index of a file for listing and searching

`icoschema.extract_index(path)` describes a recording in one small dict, so an application can list and filter
recordings without opening or downloading them (a remote store keeps it next to the file). It reads the header
only (`read_header`, see `lazy-access.md`): no sample is read, and a file of any schema version (HDF5 or TDMS) gives
the same layout. It refuses the files `read_header` refuses (`icoschema.UnsafeFileError`).

```python
import json, icoschema

index = icoschema.extract_index("measurement.hdf5")
json.dumps(index)                                     # plain values only
icoschema.extract_index(path, max_bytes=65_536)       # raises icoschema.IndexTooLargeError above the limit
```

## Layout (`index_schema_version` 1)

| Key | Content |
|---|---|
| `index_schema_version` | `icoschema.INDEX_SCHEMA_VERSION`. Changes when a key is renamed or removed, not when one is added. |
| `file` | `size`, `file_format`, `format_version`, `schema_version`, `provenance` |
| `sources` | per source what `FileHeader.to_dict()` gives (name, rows, start time, MACs, ADC settings, channel and sampling frequency, channels with sensor and conversion, quality, preprocessed table), with `pre_metadata`, `post_metadata` and `additional_data` **parsed** (the JSON they hold, else the text) |
| `computations` | key, shape, dtype, source, unit, producer, time (no attributes, no values) |
| `steps` | node, step index, producer, status, summary |
| `pictures` | references: name, path in the file, number of images |
| `files` | references: name, path in the file, size, MIME type, original name |

## Pictures and embedded files

They are **not** part of the index, only references to them. The pictures and files of the file are listed in
`pictures` and `files` (the content stays in the file, where `icoschema.v2.attachments.read_picture` and `read_file`
find it). The metadata can hold images too: the data acquisition merges them into `pre_metadata` and `post_metadata`.
`icoschema.strip_attachments` (used on every metadata attribute; the input is not changed) replaces

- a list below a key that ends with `_pictures` by `{"reference": "pictures", "count": n}`,
- a text longer than 2048 characters by `{"reference": "text", "bytes": n, "sha256": "..."}`.

Everything else is kept as it is. The size limit of the index defaults to 256 KiB (`DEFAULT_MAX_INDEX_BYTES`).

The code is in `icoschema/_index.py`; the tests in `test/test_index.py`.
