# Converting a file without loading its samples

`icoschema.migrate.convert_file(old, new)` and `icoschema.read(old).to_hdf5(new)` build a `DatasetBundle`, which
holds every sample as a Python object (see `lazy-access.md`). `icoschema.convert` writes the same file from the
lazy readers instead, a slice at a time:

```python
import icoschema

icoschema.convert("measurement.tdms", "analysis.hdf5")                    # TDMS, schema v1 HDF5 or v2 HDF5
icoschema.convert(old, new, chunk_rows=100_000, progress=lambda done, total: print(f"{done / total:.0%}"))
icoschema.compact("analysis.hdf5")                                       # give back the space of removed nodes
```

| Function | Does |
|---|---|
| `convert(source, destination, *, chunk_rows=262_144, progress=None)` | writes `source` (HDF5 or TDMS, any schema version) to `destination` as an HDF5 file of the latest schema version (format 2.0) |
| `compact(path, *, chunk_rows=262_144)` | rewrites an HDF5 file of the latest schema version with `convert` and puts it in the place of `path` |

The code is in `icoschema/_convert.py` (version-neutral: which version reads the file, the temporary file and
the rename) and `icoschema/v2/storage/convert.py` (writing format 2.0 from an `ArrayFile`).

## What is written

The file `icoschema.read(source).to_hdf5(destination)` writes (for a file of schema version 1, TDMS included, that
is `migrate.convert_file`): the tests convert every stored file both ways and compare every node, attribute,
dtype, shape and value, and the headers. So the rules of `icoschema.migrate` apply (each channel gets a
`LinearConversion`, `stu_id`/`sth_id` become `stu_mac`/`sth_mac`, values are never changed), and everything is
carried:

- per source: the samples (timestamp, counter, channels; stored as `<u8`, `u1`, `<f4`), the sensors and
  conversions, the MACs, the start time, the ADC settings, `sampling_frequency`, `description`,
  `pre_metadata`/`post_metadata`/`additional_data`, the quality and the preprocessed table with its attributes;
- the provenance (`source_format`, `source_format_version`, `reader`; `writer` is this package);
- every computation with its attributes, and the steps;
- the pictures and embedded files, wherever the file keeps them (they end up in `/pictures/` and `/files/`);
- everything this package has no model for (unknown attributes and nodes, malformed steps, a `sensors` table with
  extra columns as `sensors__original`), as `to_hdf5` writes back `bundle.preserved`.

The sources are written by a `BundleWriter` (so the primary tables are stored in chunks of 8192 rows, as a
recording is), the rest with the functions `to_hdf5` uses. Only the chunking of the datasets can differ from
`to_hdf5`'s.

`convert` refuses (`ValueError`, before writing anything) what `to_hdf5` refuses: a preprocessed table that
doesn't fit its source (its length is checked against the gap-free grid, found by one pass over the packet
counter), a step that doesn't pass `check_step`, a source without rows. A file that is neither HDF5 nor TDMS is a
`ValueError` too.

An HDF5 file with a node whose values or target are outside the file (external storage, a virtual dataset, an
external or soft link), or with more nodes than `Limits.max_nodes`, is refused before anything is written
(`icoschema.UnsafeFileError`, a `ValueError`; see "Files that are refused" in `lazy-access.md`): `convert` never
copies the bytes of another file into the new one. Every attribute is copied, whatever its size
(`Limits.max_attribute_bytes` doesn't apply to a conversion).

## Safe to call from a job

- `destination` is written as `.<name>.<random>.converting` in its directory and renamed when complete, so it
  never holds a part of a file. Its directory is created if missing. The file is synced to the disk (`fsync`)
  before the rename and the directory after it, so a power loss leaves either no `destination` or the whole file
  (the directory sync is skipped on Windows, where a directory can't be opened for it, and on a file system that
  refuses it).
- An existing `destination` is never replaced: `FileExistsError` before anything is read, and also if a file of
  that name appears while converting (the rename is a hard link, which fails if the name is taken; on a file
  system without hard links an existence check and a rename).
- Any exception (an unreadable file, a full disk, an exception raised by `progress` to cancel) removes the
  temporary file.
- `progress(done, total)` is called after each piece. The unit is rows: the rows of every primary table, quality
  and preprocessed table, plus the entries of the first axis of every computation (`total` is their sum).

`compact` writes the new file next to `path`, syncs it, replaces `path` with `os.replace` and syncs the directory
(so a power loss leaves the old file or the new one, never neither). It needs the space of a second copy while it
runs, and like every write it must be the only writer of the file (see `in-place-writing.md`); a reader that has
the old file open keeps reading the old file. It keeps `path` open for reading until the replace, so an in-place
writer started meanwhile fails (`FileBusyError`, an `OSError`; HDF5's file locking) instead of writing to the old file and having its
write lost (on Windows the handle is closed just before the replace, which Windows refuses on an open file). It refuses a TDMS file and
an HDF5 file of an older schema version (`ValueError`): convert those to a new name.

## Memory

| Part | In memory at a time |
|---|---|
| a source's samples | `chunk_rows` rows: the columns as read (TDMS channels as `float64`) and one table block, about 80 bytes per row for three channels (262 144 rows: about 20 MB) |
| quality, preprocessed table | `chunk_rows` rows |
| a computation | about 8 MB of its first axis (`preserved.COPY_BYTES`), at least one entry |
| a preserved dataset (a node this package has no model for) | about 8 MB of its first axis; it is read from the source file while it is written |
| pictures and embedded files | **all of them, whole**, as `to_hdf5` holds them (they are attachments: images and documents, not samples) |
| `sensors` tables, attributes, steps | whole (small) |

Measured on a generated file of 5 million rows (three channels and a counter) and a computation of 500 000
values: `convert` took 1.5 s with a peak of 18 MB of Python allocations (`tracemalloc`, numpy included) and a
maximum RSS of 152 MB (109 MB of it importing the package); `icoschema.read(...).to_hdf5(...)` of the same file
took 6.2 s and 1444 MB of RSS. The test `test_a_long_recording_is_converted_with_bounded_memory` converts such a
file with a peak below 64 MB of Python allocations, and `test_preserved_nodes_are_copied_in_pieces` a file with a
preserved dataset of 24 MB with a peak below 24 MB.

Limits: the pictures and embedded files are the one part read whole. A file whose attachments are large next to
the memory available would need them copied in pieces too (not done: nothing writes such files today). HDF5
references and committed datatypes among the preserved nodes can't be copied between files, as for `to_hdf5`.

## A new schema version

`convert` writes the latest schema version with the latest version's `storage/convert.py` and reads the
source with `icoschema.open_arrays`. When a schema version becomes the latest, the layout of its predecessor's
files is added to `_LAYOUTS` in `_convert.py` (as the migrations to `_lazy.py`), so the unknown nodes of such a
file are found.
