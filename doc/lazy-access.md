# Reading a file without loading its samples

`icoschema.read` (and `DatasetBundle.from_file`) builds a `DatasetBundle`, which holds every sample as a Python
object: about 32 bytes per value instead of 8 in numpy, so a 10 minute recording at 9.5 kHz with 3 channels needs
about 1 GB of lists. For an application that only shows what a file holds, or reads its data piece by piece,
these functions read only what they are asked for:

| Function | Gives | Reads |
|---|---|---|
| `read_header(path)` | `FileHeader` | attributes, `sensors` tables, shapes and dtypes, the TDMS index (and its `signalQuality` channels) |
| `open_arrays(path)` | `ArrayFile` (context manager) | the header, then the slices you ask for |
| `list_tree(path, node="/", *, offset=0, limit=None, preview=0)` | `TreeListing` | names, kinds, shapes, dtypes and attributes of one node and a page of its children; with `preview=n` the first `n` values of each dataset |
| `read_node(path, node, start=0, stop=None, *, max_values=1000)` | `NodeValues` | a slice of the first axis of any dataset or TDMS channel |

All three take HDF5 and TDMS files, told apart by their first bytes. The code is in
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

The `ArrayFile` keeps the HDF5 file open (read-only) until it is closed; use it as a context manager. A TDMS file is
not kept open (`tdmspy` opens it for each read).

## `list_tree(path, node="/", *, offset=0, limit=None, preview=0)` → `TreeListing`

`TreeListing.node` is the node, `children` its children (one level): per node (`TreeNode`) its `name`, `path` (give
it to `list_tree` to go one level deeper), `kind`, `has_children`, `child_count` (groups), `shape`, `dtype`,
`columns` (the fields of a table), `storage_size` (bytes in the file, HDF5), `attributes` (JSON-safe) and, when
asked for, `preview`/`preview_truncated` (below).

- HDF5: `kind` is `root`, `group`, `dataset`, `soft_link`, `external_link` (with `target`; links are not followed)
  or `datatype`. Children are in the file's order (by name).
- TDMS: the root has the groups as children (`/<group>`), a group its channels (`/<group>/<channel>`, `kind`
  `channel`, shape `(length,)`); attributes are the TDMS properties. A group name may contain `/`: a path is
  matched against the group names first.

`KeyError` for a node the file doesn't have, `ValueError` for a file that is neither HDF5 nor TDMS.

**Pages.** `offset` and `limit` give the children `offset` to `offset + limit` (`limit=None`: all from `offset`);
`TreeListing.total` is how many children the node has (0 for a dataset), and `offset`/`limit` are echoed. Only
the children of the page are looked at (a group of 10 000 children costs its names, not 10 000 nodes).

**Previews.** With `preview=n`, the node and each child of the page that is a dataset or TDMS channel get
`preview`: their first values in row-major order, at most `n`, read as one slice and nothing else. The slice is
whole rows of the inner axes (`(0, ..., 0, 0:m)` for the outermost axis whose inner rows fit in `n`), so a `(3, 4)`
dataset with `preview=5` shows its first row of 4. A row of a table is a dict by column; texts longer than
`PREVIEW_TEXT` (200) characters are cut. `preview_truncated` says whether there is more than is shown (more values,
or a cut text). A dataset whose type numpy can't read has no preview (`None`), as has every group and link.

## `read_node(path, node, start=0, stop=None, *, max_values=1000)` → `NodeValues`

The values of any dataset (modelled or not) or TDMS channel, for a viewer: entries `start` to `stop` of the first
axis, JSON-safe (`values`: one item per entry, a nested list for an entry with inner axes, a dict by column for a
row of a table; texts are not cut), with the node's `path`, `shape`, `dtype` and `columns`. `stop` is clamped to
the length and to as many entries as hold at most `max_values` values; `start`/`stop` of the result say what was
read. A scalar dataset is one entry. `ValueError` for a group or link, for a dataset one entry of which has more
than `max_values` values (read it with `open_arrays`), or for a negative `start`/`stop`; `KeyError` for a node the
file doesn't have.

**Memory:** `list_tree` reads names, shapes, dtypes and attributes, and with `preview=n` at most `n` values per
dataset of the page; a listing costs in proportion to the children of the page and their attributes (TDMS: the
file's index is read on each call). `read_node` reads the slice it returns: at most `max_values` values.

## What the tests cover

The tests compare every function with the full reader on the stored files (`test/v1/data`, `test/v2/data`,
`test/test_dual_stu.tdms`) and on generated files with lost packets, with small `SCAN_ROWS` so that block boundaries
are crossed. The memory figures above follow from the code (block sizes and what each function keeps).
