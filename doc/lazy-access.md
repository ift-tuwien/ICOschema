# Reading a file without loading its samples

`icoschema.read` (and `DatasetBundle.from_file`) builds a `DatasetBundle`, which holds every sample as a Python
object: about 32 bytes per value instead of 8 in numpy, so a 10 minute recording at 9.5 kHz with 3 channels needs
about 1 GB of lists. For an application that only shows what a file holds, or reads its data piece by piece,
these functions read only what they are asked for:

| Function | Gives | Reads |
|---|---|---|
| `read_header(path, *, limits=None)` | `FileHeader` | attributes, `sensors` tables, shapes and dtypes, the TDMS index (and its `signalQuality` channels) |
| `open_arrays(path, *, limits=None)` | `ArrayFile` (context manager) | the header, then the slices you ask for |
| `list_tree(path, node="/", *, offset=0, limit=None, preview=0, limits=None)` | `TreeListing` | names, kinds, shapes, dtypes and attributes of one node and a page of its children; with `preview=n` the first `n` values of each dataset |
| `read_node(path, node, start=0, stop=None, *, max_values=1000, limits=None)` | `NodeValues` | a slice of the first axis of any dataset or TDMS channel |

All of them take HDF5 and TDMS files, told apart by their first bytes. All of them refuse an HDF5 file that
reaches outside itself, and read within `icoschema.Limits` (see "Files that are refused" and "Limits" below). The code is in
`icoschema/vN/model/header.py`, `icoschema/vN/storage/lazy.py` (per schema version), `icoschema/_lazy.py` (the
version-neutral `icoschema.read_header`/`open_arrays`) and `icoschema/_tree.py` (`list_tree`).

## Schema versions

`icoschema.read_header` and `icoschema.open_arrays` work like `icoschema.read`: a file of any schema version is
described with the classes of the latest one (`icoschema.FileHeader`, `icoschema.ArrayFile`, ...). For a file of an
older version, its own version's reader reads it and `icoschema.migrate` converts the header by the rules of
`migrate.v1_to_v2` (every channel's conversion becomes a `LinearConversion`, from the stored `scaling_factor`/`offset`
or the sensor's range; `stu_id`/`sth_id` become `stu_mac`/`sth_mac`). A migration never changes values, so the arrays
of an older file are read as they are. `format_version` and `schema_version` of a header stay those of the file.

Each schema version has its own `read_header`/`open_arrays` and classes (`icoschema.v1.read_header`,
`icoschema.v2.open_arrays`, ...), which describe a file in that version's terms, and refuse a file of another
version, like its `DatasetBundle.from_hdf5`. A new schema version gets them by the copy described in
`adding-a-schema-version.md`, and its migration in `migrate.py` and `_lazy.py` (`_HEADER_MIGRATIONS`,
`_ARRAY_MIGRATIONS`).

`list_tree` doesn't depend on the schema version: it lists the file.

## `read_header(path)` → `FileHeader`

Frozen dataclasses of plain values; `to_dict()` gives a dict for `json.dumps` (tuples become lists; attribute values
are made JSON-safe: numpy values as Python values, bytes as text, non-finite floats as `"nan"`/`"inf"`).

- `path`, `file_size`, `file_format` (`"hdf5"`, `"tdms"`), `format_version` (`"2.0"`, `"1.4"`, `"legacy"`, ...),
  `schema_version` (of the file; a TDMS file counts as 1), `provenance`.
- `sources`: per source (`SourceHeader`) its name, `row_count`, `has_counter`, `start_time`, MACs (v1: ids),
  `description`, `sampling_frequency`, ADC settings, `pre_metadata`/`post_metadata`/`additional_data`, `quality`
  (its length and rate) and `preprocessed` (rows, channels and attributes), and `channels`: per channel its `slot`
  (`channel1`...), its `column` in the file, its `sensor` and its `conversion`. `channel_sampling_frequency()` and
  `total_sampling_frequency()` follow the rules of `Source`; `to_dict()` includes the result (or `None` when the
  ADC settings are incomplete).
- `computations`: per derived dataset its key, shape, dtype, the known attributes (`source`, `unit`, `produced_by`,
  `produced_at`, `params`, `description`) and all attributes.
- `steps`: as `DatasetBundle.steps` has them (ordered and renumbered; a malformed step, or one whose outputs are
  missing, left out and listed in `preserved_nodes` instead).
- `pictures` (name, path, number of images) and `files` (name, path, size, mime, original name), wherever the file
  keeps them (`/pictures/`, `/files/`, the data acquisition's root arrays and `/embedded_files/`).
- `skipped_attributes`: the attributes that were not read because they are larger than
  `Limits.max_attribute_bytes` (`"<node>@<name>"`; the field one of them would give is `None`, and so is its value
  in a computation's `attributes`), and `"<node>@... (n more attributes)"` for a computation with more than
  `Limits.max_attributes`. Empty for an ordinary file. A required attribute that is too large (e.g.
  `primary_table`) is a `ValueError`.
- `preserved_nodes`: the paths of nodes this package has no model for: at the root, under `/sources/` and in a
  source's group, malformed steps, and what is in `/pictures/` or `/files/` without being a picture set or a file.
  (Unknown nodes inside `/computations/` are not listed.)

The header makes the checks of the full reader: a file `DatasetBundle.from_file` refuses (no `sensors` table, more
channel columns than sensor rows, a preprocessed table without its attributes, TDMS channels of different rates or
lengths, ...) raises `ValueError` here too.

**Memory:** the header is small (a few hundred bytes per channel plus the attributes). Nothing of a primary table,
a preprocessed table, a quality dataset or a computation is read from an HDF5 file; the `sensors` tables (one row per
channel) are. Of a TDMS file the index is read (`tdmspy` reads the structure, not the values) and the
`signalQuality` channels, because which of them is a source's quality can depend on their values; they are low-rate
(e.g. 10 Hz). A picture set's images are not decoded (so one with invalid UTF-8 is still listed).

## `open_arrays(path)` → `ArrayFile`

```python
with icoschema.open_arrays(path) as arrays:
    arrays.header                        # the FileHeader
    source = arrays["stu1"]              # or arrays.only_source()
    source.row_count, source.columns     # ("timestamp", "counter", "channel1", ...)
    source.timestamp(start, stop)        # microseconds since the source's start_time
    source.counter(start, stop)          # KeyError for a source without one (TDMS, waveforms)
    source.channel(1, start, stop)       # or "channel1"
    source.quality(start, stop)          # ValueError without one; its own length (source.quality_length)
    source.preprocessed                  # an ArrayTable (timestamp, channel1..3) or None
    arrays.computations["rms/ch1"].read(start, stop)   # slices of the first axis
```

Every read takes `start` and `stop` (`stop=None` is the end; clamped to the length, never negative: `ValueError`)
and returns a new numpy array of that slice only. `chunks(size)` gives `(start, stop)` pairs to stream a whole
source. Values are those the full reader gives, as numpy: HDF5 columns in their stored dtype (`timestamp` `<u8`,
`counter` `u1`, channels `<f4`), TDMS channels as `float64` (NI scaling applied) with timestamps
`round(i * 1e6 / fs)`, quality as `float64`. The values are as stored: a channel's `conversion` says what was
applied to them, it is never applied again.

The sample grid and the loss follow `Source`: `rows_per_packet()`, `sample_index(start, stop)` (rows `start` to
`stop`, as `Source.sample_index()[start:stop]`), `grid_length()`, `filled_mask(start, stop)` (positions of the grid,
not rows, as `Source.filled_mask()[start:stop]`), `signal_loss_percentage()`, `signal_loss_measured()`,
`channel_sampling_frequency()`, `total_sampling_frequency()`. They raise where `Source` raises (packets of different
sizes, incomplete ADC settings). (`signal_loss_percentage` and `signal_loss_measured` are methods here, not
properties: they read the file.)

**Memory:** a slice read holds the slice (for an HDF5 table, h5py reads the compressed chunks the slice touches and
keeps only the requested column). The grid needs one pass over the packet counter, done the first time a grid
method is called: it reads the counter `SCAN_ROWS` (65 536) rows at a time and keeps a few integers per such block
(for 6 M rows, about 100 blocks). After that, `sample_index(start, stop)` reads the counter of the slice plus at most
`SCAN_ROWS` rows before it, and `filled_mask(start, stop)` the counter of the rows that land in the slice. A caller
that streams a source in chunks of `n` rows needs memory in proportion to `n`, not to the length of the recording.
`signal_loss_percentage` reads the quality channel whole (it is low-rate).

The `ArrayFile` keeps the HDF5 file open (read-only) until it is closed; use it as a context manager. Once it is
closed, every read (of a source, its preprocessed table or a computation) raises `ValueError("the file is
closed")`, for HDF5 and TDMS alike. A TDMS file is
not kept open (`tdmspy` opens it for each read).

## `list_tree(path, node="/", *, offset=0, limit=None, preview=0, limits=None)` → `TreeListing`

`TreeListing.node` is the node, `children` its children (one level): per node (`TreeNode`) its `name`, `path` (give
it to `list_tree` to go one level deeper), `kind`, `has_children`, `child_count` (groups), `shape`, `dtype`,
`columns` (the fields of a table), `storage_size` (bytes in the file, HDF5), `attributes` (JSON-safe) and, when
asked for, `preview`/`preview_truncated` (below).

- HDF5: `kind` is `root`, `group`, `dataset` or `datatype`. Children are in the file's order (by name). (A file
  with a soft or external link is refused as a whole, see below; the kinds `soft_link` and `external_link` are
  kept in `NodeKind` but are not listed any more.)
- TDMS: the root has the groups as children (`/<group>`), a group its channels (`/<group>/<channel>`, `kind`
  `channel`, shape `(length,)`); attributes are the TDMS properties. A group name may contain `/`: a path is
  matched against the group names first.

`KeyError` for a node the file doesn't have, `ValueError` for a file that is neither HDF5 nor TDMS.

**Pages.** `offset` and `limit` give the children `offset` to `offset + limit` (`limit=None`: all from `offset`), at
most `Limits.max_children` (10 000) at a time; `TreeListing.total` is how many children the node has (0 for a
dataset), and `offset`/`limit` are echoed (`limit` as used: `max_children` when it was `None` or larger). Only
the children of the page are looked at (a group of 10 000 children costs its names, not 10 000 nodes).

**Previews.** With `preview=n`, the node and each child of the page that is a dataset or TDMS channel get
`preview`: their first values in row-major order, at most `n`, read as one slice and nothing else. The slice is
whole rows of the inner axes (`(0, ..., 0, 0:m)` for the outermost axis whose inner rows fit in `n`), so a `(3, 4)`
dataset with `preview=5` shows its first row of 4. A row of a table is a dict by column; texts longer than
`PREVIEW_TEXT` (200) characters are cut. `preview_truncated` says whether there is more than is shown (more values,
or a cut text). The values of a preview take at most a 16th of `Limits.max_read_bytes` (1 MiB): a dataset with
values wider than that has an empty preview, marked truncated. A dataset whose type numpy can't read has no
preview (`None`), as has every group.

**Attributes** are read within `Limits`: one larger than `max_attribute_bytes` (1 MiB) is not read (`None`), a
text is cut to `max_text` (4096) characters, and a node shows its first `max_attributes` (1000) attributes. Then
`TreeNode.attributes_truncated` is true and `truncated_attributes` names the attributes not read or cut.

## `read_node(path, node, start=0, stop=None, *, max_values=1000, limits=None)` → `NodeValues`

The values of any dataset (modelled or not) or TDMS channel, for a viewer: entries `start` to `stop` of the first
axis, JSON-safe (`values`: one item per entry, a nested list for an entry with inner axes, a dict by column for a
row of a table; texts cut to `Limits.max_text` characters, then `truncated` is true), with the node's `path`,
`shape`, `dtype` and `columns`. `stop` is clamped to the length and to as many entries as hold at most
`max_values` values and `Limits.max_read_bytes` (16 MiB) bytes; `start`/`stop` of the result say what was read. A
scalar dataset is one entry. `ValueError` for a group, for a dataset one entry of which has more than `max_values`
values or `max_read_bytes` bytes (read it with `open_arrays`), or for a negative `start`/`stop`; `KeyError` for a
node the file doesn't have.

**Memory:** `list_tree` reads names, shapes, dtypes and attributes, and with `preview=n` at most `n` values per
dataset of the page; a listing costs in proportion to the children of the page and their attributes, all bounded
by `Limits` (TDMS: the file's index is read on each call). `read_node` reads the slice it returns: at most
`max_values` values and `max_read_bytes` bytes. One exception: a variable-length text (an attribute or a value of
a dataset of texts) can only be read whole, so its size is known after it is read; it is then dropped or cut.
Its memory is bounded by the size of the file, not by `Limits`.

## Files that are refused

HDF5 can keep a dataset's values in other files of the file system (*external raw storage*,
`create_dataset(..., external=[(path, offset, size)])`, and *virtual datasets*), and can link a node to a path in
another HDF5 file (an *external link*) or to a path HDF5 resolves when the link is followed (a *soft link*). A
reader that opens such a file, an upload say, could hand on the bytes of any file of the machine. So every
function of this page, `convert`/`compact` (`converting.md`), the attachment functions
(`icoschema.v2.attachments.read_file`, `read_picture`, `list_files`, `read_pictures`, `add_file`, `add_picture`,
`remove_file`) and the in-place writers (`in-place-writing.md`) open an HDF5 file through
`icoschema._safety.open_hdf5`, which walks the file's links and datasets once (structure only, no values) and
raises **`icoschema.UnsafeFileError`** (a `ValueError`) if

- a link is not a hard link (soft, external or user-defined), or
- a dataset has external storage (`get_external_count() > 0` in its creation property list) or a virtual layout, or
- the file has more than `Limits.max_nodes` (100; `icoschema.set_default_limits(Limits(...))` changes the default for the process) links, or groups nested deeper than `Limits.max_depth` (64).

The **whole file is refused**, not the node: nothing of it is read, listed, previewed or copied (`convert`
never materialises external bytes; it writes nothing). Skipping the node instead would let `convert` produce a file
that silently lacks a node, and the readers would need the check at every access. A soft link inside the file
can't by itself read another file, but it is refused as well: the files written by the data acquisition and by
this package never have one, and refusing all links that are not hard links leaves no case to reason about. The
error names the node by its path in the HDF5 file (`error.node`, e.g. `'/leak'`), never a path of the file system.
A writer checks the file read-only first, so a refused file is not changed (opening an HDF5 file for writing
changes its superblock). A TDMS file has nothing of the kind.

Not covered: the full readers on `main` (`icoschema.read`, `DatasetBundle.from_hdf5`/`from_file`,
`Recording.from_hdf5`, `migrate.convert_file`) are not changed by this branch and **have the same hole**: a dataset
with external storage or a virtual layout among the nodes they preserve is read into `bundle.preserved` and written
by `to_hdf5` (checked: the secret bytes end up in the written file), and an external link in a modelled place
(e.g. the primary table) is followed. Soft and external links among preserved nodes are copied as links, by
design (a test on `main` checks that a soft link survives a round trip). An application that reads untrusted files
uses the functions of this page, or calls `icoschema._safety.check_hdf5` on the open file first.

## Limits

`icoschema.Limits` (a frozen dataclass; `limits=` of every function above, `convert` and `compact`; `None` in a
field means no bound):

| Field | Default | Bounds |
|---|---|---|
| `max_nodes` | 100 | links in an HDF5 file (more: refused with `UnsafeFileError`; set a higher `Limits(max_nodes=...)` or `None` to open such a file). A recording has about 2 to 15. The check walks the whole file on every open at about 20 µs per node, so a high limit costs time on every open |
| `max_depth` | 64 | groups nested in an HDF5 file (deeper: refused; some readers recurse) |
| `max_attribute_bytes` | 1 MiB | one attribute `read_header`/`open_arrays`/`list_tree` read (larger: left out, flagged) |
| `max_attributes` | 1000 | attributes (TDMS properties) of one node `list_tree` and the header show |
| `max_text` | 4096 | characters of a text attribute `list_tree` shows and of a text value `read_node` gives |
| `max_children` | 10 000 | children `list_tree` lists at a time |
| `max_read_bytes` | 16 MiB | bytes `read_node` reads at a time; a preview gets a 16th per node |

`convert` and `compact` use only `max_nodes` and `max_depth` of their `limits`: they read every attribute, so a
converted file loses nothing. The in-place writers and the attachment functions use the defaults.

## Open design questions for the owner

These came up in the review of this branch (W3, ICOtronic-Suite-results `docs/redesign/notes/W3-review.md`). They
change behaviour or the dependencies, so they are left as they are until decided.

**B2: the 8-bit packet counter can't tell some losses apart.** The grid counts lost packets from the difference
of consecutive counter values mod 256. A gap of exactly 256·k lost packets looks like no gap (the grid is k·256
packets too short and every later timestamp shifted, silently); a gap of 255 (mod 256) makes two consecutive
packets look like one long one (`ValueError: inconsistent rows per packet`, so preprocessing fails while
`read_header` and the import succeed). Options:
1. Count wraps from the timestamps: lost packets = `round(dt / packet_period) - 1` where the timestamp gap is
   larger than a packet period allows (the full `Source` and both lazy readers, one shared function).
2. Keep the counter, and warn (a header flag such as `suspect_gaps`) where the timestamp gap disagrees with the
   counter by a packet period or more.
3. Only document the limit.
Recommendation: 1, with 2's check as its test: the timestamps are there in every file with a counter, and the
grid is what every later step is built on. It changes `sample_index`/`grid_length` for affected files, so it
needs a decision and a note in the release.

**L2: a GPLv3+ runtime dependency (done on this branch).** `rfc3987` 1.3.8 came in through `linkml[format]` →
`jsonschema[format]`. The package imports only `linkml_runtime` (the generated classes and `migrate.py`), so
`pyproject.toml` now depends on `linkml-runtime` and `linkml` (the generators for `scripts/generate.py`) is in the
development group. `uv tree --no-dev` no longer contains `linkml`, `rfc3987`, `sphinx` or `docutils`; the tests and
the generated-code check pass. Left for the owner: confirm the licences of what `linkml-runtime` still brings
(`rdflib`, `jsonschema`, ...).

**B4: in-place writes need no reader open, and nothing waits.** A write while any reader (also in this process)
has the file open fails with `OSError` (`in-place-writing.md`). The application has to serialise (ICOanalyze: a
per-file reader/writer lock). Options: 1. keep it the application's job (documented); 2. add a `wait=` timeout
to the writers that retries on the lock error. Recommendation: 1, plus a distinct exception type (a subclass of
`OSError`, e.g. `FileBusyError`) so that an application can tell "busy, retry" from a real I/O error.

**B8: error types.** A missing counter raises `KeyError` but a missing quality channel `ValueError`;
`remove_preprocessed` raises `KeyError` or `ValueError` depending on the case. Changing them breaks callers that
catch the current types. Recommendation: one rule (`KeyError` for "no such thing", `ValueError` for "this file or
argument is wrong") applied in the next minor release, with the old types listed in the release notes. Also the
v1 and v2 `lazy.py` are near copies (every fix is made twice, as in this batch); moving the version-neutral grid
code to one module is worth it before more fixes land.

**Limits defaults.** `max_nodes` is 100 on purpose (owner's decision): a recording has about 2 to 15 nodes, a long
computation chain some dozens, and every open walks all nodes (about 20 µs each), so a small bound keeps each open
cheap and refuses a file built to be slow. A server that needs more sets it once with
`icoschema.set_default_limits(Limits(max_nodes=...))` (ICOanalyze: `ICOANALYZE_MAX_NODES`). The other defaults are
guesses for a viewer of measurement files (attributes of a few kB); they are in one place (`icoschema._safety.Limits`).

## What the tests cover

The tests compare every function with the full reader on the stored files (`test/v1/data`, `test/v2/data`,
`test/test_dual_stu.tdms`) and on generated files with lost packets, with small `SCAN_ROWS` so that block boundaries
are crossed. The memory figures above follow from the code (block sizes and what each function keeps).
