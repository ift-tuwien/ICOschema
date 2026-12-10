# Writing results into a file in place

`DatasetBundle.to_hdf5` writes a whole file from a bundle, and a bundle holds every sample as a Python object (see
`lazy-access.md`). To add the result of a computation to a measurement on disk, these functions write one node of the
file, from numpy arrays, and leave the rest of it as it is:

| Function | Writes |
|---|---|
| `append_computation(path, key, values, *, unit, produced_by, produced_at, params, description, source, overwrite=False)` | `/computations/<key>` from a numpy array |
| `append_computation_chunks(path, key, chunks, *, shape=None, dtype=None, ..., overwrite=False)` | the same from pieces along the first axis; returns the shape |
| `append_step(path, step, *, step_index=None, overwrite=False)` | `/steps/<node>`; returns the step as written |
| `append_preprocessed(path, *, timestamp, channels, channel_sampling_frequency, sampling_frequency_source, fill_method, producer, source=None, overwrite=False, grid="counter")` | the preprocessed table of a source |
| `append_preprocessed_chunks(path, chunks, *, channel_sampling_frequency, sampling_frequency_source, fill_method, producer, source=None, overwrite=False, grid="counter")` | the same from pieces of rows; returns the rows written |
| `remove_preprocessed(path, source=None)` | removes the preprocessed table of a source |
| `remove_computation(path, key)` | removes a computation no step lists |
| `remove_step(path, node, *, remove_outputs=True)` | removes a step and the computations only it lists |

`check_computation_key(key)` checks a key by the rule below without a file (it returns the key or raises
`ValueError`); the functions that take a key apply it, and also refuse a key that clashes with the file's
computations.

They are in `icoschema.v2` (the module is `icoschema/v2/storage/in_place.py`) and, as names of the latest schema
version, at the top level (`icoschema.append_computation`, ...). They write the layout of format 2.0 (see
`icoschema/v2/storage/hdf5.py`); what they write reads back with `DatasetBundle.from_hdf5`, `icoschema.read`,
`read_header` and `open_arrays` as if `to_hdf5` had written it.

```python
import numpy as np
import icoschema

path = "measurement.hdf5"
icoschema.append_computation(path, "fft/channel1", spectrum, unit="g", produced_by="fft", params='{"n": 4096}')
icoschema.append_computation_chunks(path, "stft/channel1", (frame[np.newaxis] for frame in frames))
icoschema.append_step(path, icoschema.ComputationStep(
    node="fft", step_index=0, producer="fft", status="ok", source_node="preprocessed",
    output_keys=["fft/channel1", "stft/channel1"],
))

# a re-run replaces the results
icoschema.remove_step(path, "fft")      # the step first, then its computations
icoschema.append_computation(path, "fft/channel1", new_spectrum, unit="g")
...
```

## Files of schema version 1

They are not written to: every function raises `ValueError` ("... migrate it first
(icoschema.migrate.convert_file)"). Convert the file (`icoschema.convert(old, new)`, see `converting.md`) and write to the new
one.

## Computations

- `values` is a numpy array of any shape with at least one axis and one value, of booleans, integers or floats (the
  reader keeps a `DerivedDataset`'s values as floats, so complex numbers, strings and records are refused). It is
  stored as it is (dtype and shape), gzip-compressed with shuffle like every other dataset, and never turned into
  Python objects.
- `key` is '/'-separated names, each non-empty and not starting with "." (`"stft/channel1/magnitude"`): the rule
  of a step's node or an attachment's name, for each part of the path. A key below an existing computation, or one
  that is a group of other computations, is refused.
- The attributes are those `to_hdf5` writes (`unit`, `produced_by`, `produced_at`, `params`, `description`, each
  text when given; `params` is opaque, e.g. JSON) and `source`, the name of a source of the file the computation
  belongs to (`read_header` reports it; the full reader keeps it as an attribute of the dataset).
- An existing computation is replaced only with `overwrite=True`.
- `append_computation_chunks` takes an iterable of arrays of one or more rows each (`frame[np.newaxis]` for a
  single frame). With `shape` the pieces must fill it exactly; without it the dataset grows with each piece.
  `dtype` (default: that of the first piece) is what is stored. Only one piece is in memory at a time; the dataset
  is chunked in about 1 MiB pieces.

## Steps

`append_step` checks the step as `DatasetBundle.to_hdf5` would: a node that is a single path segment and doesn't
name a source or a preprocessed table, every `output_keys` entry a computation in the file, a `source_node`
"preprocessed:<source>" of a source the file has; and a node not taken (unless `overwrite`). So the computations go
first and the step last. `step.step_index` is not used (as in `DatasetBundle.with_step`): the step gets
`step_index`, or by default one more than the largest in the file; a replaced step keeps its index. The readers
order the steps by index and number them 0, 1, 2, ...

`remove_step` removes the step, then (with `remove_outputs`, the default) its `output_keys` that no other step
lists. `remove_computation` refuses a computation a step lists. Groups left empty under `/computations/` are removed
with the computation.

## Preprocessed tables

`append_preprocessed` takes the columns as numpy arrays: `timestamp` (microseconds, stored as `<u8`; negative values
are refused) and `channels` by slot (`{"channel1": ..., "channel2": ...}`, stored as `<f4`), plus the attributes of
a `PreprocessedRecording` (`channel_sampling_frequency`, `sampling_frequency_source`: one of
`SamplingFrequencySource`, `fill_method`, `producer`). It checks what `DatasetBundle.with_preprocessed` checks: one
row per position of the source's gap-free grid (`ArraySource.grid_length()`, read from the counter in blocks), the
source's channels and no others, a positive finite rate. `source` may be left out for a file with one source. The
table is written in blocks of rows; the root attribute `preprocessed_table` is set after the table is in place
(a file that declares a table it doesn't have can't be read). Replacing a table (`overwrite=True`) doesn't touch
the steps that were computed from the old one.

`append_preprocessed_chunks` takes the table in pieces: an iterable of mappings with the columns of some rows each
(`{"timestamp": ..., "channel1": ..., ...}`, the source's channels and no others, of one length), in order. The
table is created with the grid length (found first, from the counter) and filled piece by piece in the staging
group; pieces with more or fewer rows than the grid, with other columns or of unequal lengths raise `ValueError`,
and like any exception (the iterator's own included) leave the file as it was.

`grid` says what a position of the table is. `"counter"` (the default) is the gap-free grid the packet counter gives,
as above. `"rows"` makes every row of the source the next sample, with no position for a lost packet: the table has
`row_count` rows. Use it for a recording whose counter cannot be trusted (two packets with one counter value give runs
of 3 and 6 rows, and `grid_length()` raises `ValueError: inconsistent rows per packet`), where the counter mode
refuses to write. The table is read with `open_arrays` and `read_header` as any other; `ArraySource.sample_index()`
and `filled_mask()` of such a source still follow the counter and keep raising.
The full readers (`icoschema.read`, `DatasetBundle.from_hdf5`), `convert` and `compact` accept such a table for a source
whose counter cannot place its rows (its table has `row_count` rows). A source whose counter is consistent is still
checked against its gap-free grid, so a rows table of such a source with lost packets (fewer rows than the grid) is
refused by them; it is read with the lazy readers.

`remove_preprocessed` removes the table of a source (by default the only one). When it was the last one, the root
attribute `preprocessed_table` is removed first, so a kill in between leaves an unknown node, not a file that
declares a table it doesn't have. The steps computed from the table are not touched.

## Crash safety

Each function builds its node under `/.icoschema_staging/` and moves it to its place only when it is complete,
attributes included (a move is a change of one link). The file is flushed when the staging group is created and
after the move. So:

- an exception while writing (a full disk, an iterator that raises, pieces that don't fit, a cancelled job) removes
  what was built: the file is as it was;
- a process killed while writing leaves the staging group and nothing else; the readers ignore it (it is not in
  `bundle.preserved`, not in `preserved_nodes`, not copied by `to_hdf5`) and the next in-place write removes it;
- the computations of a step are written before the step, and `append_step` refuses outputs that aren't there, so
  the file never has a step without its outputs (the readers would leave such a step out anyway);
- removing goes the other way round: the step first, then its computations;
- an overwrite moves the old node into the staging group before it moves the new one in (and back if that fails),
  so an exception never loses the old node; a kill between the two moves leaves the old node in the staging
  group (the node is then missing until it is written again);
- when a function returns, the file is synced to the disk (`fsync`).

A file with a node whose values or target are outside the file (external storage, a virtual dataset, an external
or soft link) is refused before it is opened for writing (`icoschema.UnsafeFileError`), and left unchanged; see
"Files that are refused" in `lazy-access.md`.

Limits: HDF5 has no journal, so a kill while the library itself writes its metadata can still damage a file (the
tests kill a writer during the data of a computation, which is where it spends its time, and read the file
afterwards). The space of a removed or abandoned node stays in the file until it is rewritten (`icoschema.compact(path)`,
see `converting.md`, or `h5repack`).

## One writer at a time

The functions open the file in h5py's append mode with HDF5's file locking (on by default). There is no lock helper
in this package; the contract is

- **one writer at a time.** While a function writes, another process can neither read nor write the file: opening
  it raises `icoschema.FileBusyError` (an `OSError`; "unable to lock file"). Nothing is corrupted, but nothing waits either.
- **no reader open while writing.** While a reader has the file open (`open_arrays`, `h5py.File(path, "r")`, in
  this process or another), a write raises `FileBusyError` instead of changing the file under it. (Tested across
  processes, for a reader and for a writer that holds the file.)
- An application that reads and writes the same file from several threads or processes serialises the writes (for
  example one job per file at a time) and closes its readers (`ArrayFile`) before it writes, or retries.
- On a file system without locks (some network shares, or `HDF5_USE_FILE_LOCKING=FALSE`) nothing stops a second
  writer: do not let two run.

Why not more: HDF5's single-writer/multiple-reader mode (SWMR) can't create datasets or groups while readers are
open, which is what these functions do, and a lock file of our own would only add a second mechanism next to the
one HDF5 already enforces, without the waiting policy, which belongs to the application (it knows whether to queue,
retry or fail).

## Memory

`append_computation` holds the caller's array and h5py's compression buffers (one chunk at a time, in C): the test
writes 5 million `float32` values (20 MB) with less than 20 MB of Python allocations at the peak (a list of them
alone would be over 150 MB). `append_computation_chunks` holds one piece. `append_preprocessed` holds the caller's
columns and one block of 1 Mi rows of the table, and reads the source's counter in blocks to find the grid length;
`append_preprocessed_chunks` holds one piece (the test writes a table of 2 million rows in pieces of 100 000 with
less than 10 MB of Python allocations at the peak).
