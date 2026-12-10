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

- `icoschema.v2.attachments`: `add_file_from(path, name, source)` adds an embedded file from a path or a binary
  stream in pieces (built under the staging group, so a failure leaves the file as it was) and `iter_file(path,
  name)` reads one in pieces, so a large file is never held in memory.

- `append_preprocessed(grid="rows")` and `append_preprocessed_chunks(grid="rows")`: write the preprocessed table of a
  source one row per row, ignoring its packet counter, for a recording whose counter is inconsistent (the default
  `grid="counter"` refuses those).

- A file that has a preprocessed table made with `grid="rows"` can be read (`icoschema.read`,
  `DatasetBundle.from_hdf5`), converted and compacted. Before, these asked the packet counter for the length of the
  table and refused the file (`inconsistent rows per packet`). A source whose counter is inconsistent has no gap-free
  grid, so its table fits with one row per row of the source. A source with a consistent counter is still checked
  against its gap-free grid (a rows table with fewer rows than that grid is refused by the full readers, `convert`
  and `compact`). Both implementations (Python and Rust) check this.

## Changed

- Embedded files and picture sets are one namespace wherever the data acquisition stored them. `list_files` also
  lists `/embedded_files/` (`EmbeddedFileInfo.legacy` is `True` for those), `read_pictures` also the picture arrays
  at the root, `remove_file` removes from either group, and adding a file or picture over an old one needs
  `overwrite=True` and moves it to `/files/` or `/pictures/` (the empty old group is removed). Before, they only
  looked at `/files/` and `/pictures/`.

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
