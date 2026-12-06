# Unreleased (the next minor release)

Everything here is new since 0.4.2; `doc/lazy-access.md` gives the reasons.

## Added

- `read_header`, `open_arrays`, `list_tree`, `read_node`, `convert`, `compact` and the in-place writers
  (`append_computation`, `append_step`, `append_preprocessed`, `remove_*`, ...): lazy reads of any file by slices,
  without loading it, and writes that change one node of a file.
- `icoschema.UnsafeFileError` (a `ValueError`): a file that reaches outside itself (external storage, virtual
  datasets, external and soft links) is refused by every reader and writer. `icoschema.Limits`,
  `default_limits()` and `set_default_limits()` bound what a file may hold (`max_nodes` is 100 by default).
- `icoschema.FileBusyError` (an `OSError`): raised when HDF5's file locking refuses an open (another process has
  the file, or a reader of this process has it open and a write is asked for). Other I/O errors stay plain
  `OSError`s. Nothing waits; the application serialises its writes.
- `Source.suspect_gaps()` and `ArraySource.suspect_gaps()` return an `icoschema.GapReport`: warnings about losses
  that the 8-bit packet counter cannot count (a gap of 256 * k lost packets looks like none; one of 255 mod 256
  makes two packets look like one). Lost packets are still counted from the counter only; the timestamps are
  used just as a heuristic for the warning.

## Changed

- The full readers (`icoschema.read`, `DatasetBundle.from_hdf5`/`from_file`, `Recording.from_hdf5`,
  `migrate.convert_file`) refuse a file that reaches outside itself, as the lazy readers do (`UnsafeFileError`). A
  soft link among the preserved nodes of a file is therefore refused instead of being copied as a link.

- `linkml` is a development dependency only; the package no longer installs it.
- **Error types follow one rule: `KeyError` for "no such thing", `ValueError` for "this file or argument is
  wrong".** These raised `ValueError` before and now raise `KeyError`; code that catches `ValueError` for them
  has to catch `KeyError`:
  - `DatasetBundle.preprocessed_for` and `computations_for_source`: an unknown source;
  - `DatasetBundle.with_preprocessed` (an unknown source) and `without_preprocessed` (a source that has no table);
  - `DatasetBundle.computations_of`, `without_steps`: an unknown step;
  - `DatasetBundle.without_picture`, `without_file` (schema version 2): a picture or file that is not there;
  - `ArraySource.quality`: a source without a quality channel;
  - the in-place writers of schema version 2 (`append_computation` and `append_preprocessed` with a `source`,
    `remove_preprocessed`): an unknown source; `remove_preprocessed` also for a source without a table.
  Unchanged: a missing counter or column (`KeyError` already), `remove_computation`, `remove_step`,
  and the attachment readers (`KeyError`); a file or value that is wrong (`ValueError`), including a step that
  reads a source that does not exist.
