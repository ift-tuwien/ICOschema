"""ICOschema: a backend-agnostic data model for sensor/hardware recordings
and their derived computations.

    from icoschema import Recording, DatasetBundle

    recording = Recording.from_hdf5("some_file.hdf5")
    df = recording.to_dataframe()

    bundle = DatasetBundle.from_hdf5("some_file.hdf5")
    bundle = bundle.with_computation("wavelet_coefficients/channel1/details", derived)
    bundle.to_hdf5("some_file.hdf5")                          # the oldest file format version that fits
    bundle.to_hdf5("some_file.hdf5", format_version="2.0")    # or a chosen one (see hdf5_format_versions())

These names are those of the latest schema version (`icoschema._schemas.LATEST`, today `icoschema.v2`). To stay
on a schema version, import from it (`from icoschema import v1`; `v1.Recording`, `v1.Source`, `v1.Sensor`, ...):
each has the complete API, and old versions stay as they were. Files of schema version 1 are read with
`icoschema.v1` and converted to version 2 with `icoschema.migrate`.

See icoschema.v2.model.recording.Recording and icoschema.v2.model.dataset_bundle.DatasetBundle for the full API.
`DerivedDataset` is a component type with no behavior beyond what's generated (see
icoschema.v2.schema.generated.dataset.DerivedDataset).

    bundle = icoschema.read("any_file.hdf5")     # a file of any schema version, as the latest (migrated if older)

Without loading the samples (for long recordings, see doc/lazy-access.md):

    header = icoschema.read_header("any_file.hdf5")         # sources, sensors, computations, ... no samples
    with icoschema.open_arrays("any_file.hdf5") as arrays:  # numpy slices of the columns, read when asked for
        values = arrays.only_source().channel(1, 0, 100_000)
    icoschema.list_tree("any_file.hdf5", "/")               # the nodes of the file, one level at a time

These (and `convert`, the attachment functions and the in-place writers) refuse an HDF5 file with a node whose
values or target are outside the file (`icoschema.UnsafeFileError`), and read within `icoschema.Limits`.

A small description for listing and searching, without images and embedded files (see doc/index.md):

    index = icoschema.extract_index("any_file.hdf5")    # a dict for json.dumps: sources, metadata, references

Converting a file of any schema version (or TDMS) to the latest one chunk by chunk (see doc/converting.md):

    icoschema.convert("old.tdms", "new.hdf5", progress=lambda done, total: ...)

Adding results to a file of the latest schema version in place, from numpy arrays (see doc/in-place-writing.md):

    icoschema.append_computation("file.hdf5", "rms/channel1", rms_values, unit="g", produced_by="rms")
    icoschema.append_step("file.hdf5", ComputationStep(node="rms", step_index=0, producer="rms",
                                                       output_keys=["rms/channel1"]))

The latest schema version is named in exactly two places: the second import below, and `LATEST` in
`icoschema/_schemas.py`. See doc/adding-a-schema-version.md.
"""

# Every schema version is importable from here: add the next one to this import when there is one.
from icoschema import v1, v2

# Version-neutral: open a file of any schema version (as the latest one).
from icoschema._convert import compact, convert
from icoschema._grid import GapReport
from icoschema._index import (
    INDEX_SCHEMA_VERSION,
    IndexTooLargeError,
    extract_index,
    strip_attachments,
)
from icoschema._lazy import open_arrays, read_header
from icoschema._read import read, schema_version_of_file
from icoschema._safety import (
    FileBusyError,
    Limits,
    UnsafeFileError,
    default_limits,
    set_default_limits,
)
from icoschema._tree import NodeValues, TreeListing, TreeNode, list_tree, read_node

# The latest schema version is the one whose names are imported here (and `LATEST` in _schemas.py).
from icoschema.v2 import (
    ArrayDataset,
    ArrayFile,
    ArraySource,
    ArrayTable,
    ChannelHeader,
    ComputationStep,
    DatasetBundle,
    DerivedDataset,
    FileHeader,
    FormatVersion,
    PreprocessedRecording,
    Recording,
    SourceHeader,
    append_computation,
    append_computation_chunks,
    append_preprocessed,
    append_preprocessed_chunks,
    append_step,
    check_computation_key,
    hdf5_format_versions,
    remove_computation,
    remove_preprocessed,
    remove_step,
)

__all__ = [
    "INDEX_SCHEMA_VERSION",
    "ArrayDataset",
    "ArrayFile",
    "ArraySource",
    "ArrayTable",
    "ChannelHeader",
    "ComputationStep",
    "DatasetBundle",
    "DerivedDataset",
    "FileBusyError",
    "FileHeader",
    "FormatVersion",
    "GapReport",
    "IndexTooLargeError",
    "Limits",
    "NodeValues",
    "PreprocessedRecording",
    "Recording",
    "SourceHeader",
    "TreeListing",
    "TreeNode",
    "UnsafeFileError",
    "append_computation",
    "append_computation_chunks",
    "append_preprocessed",
    "append_preprocessed_chunks",
    "append_step",
    "check_computation_key",
    "compact",
    "convert",
    "default_limits",
    "extract_index",
    "hdf5_format_versions",
    "list_tree",
    "open_arrays",
    "read",
    "read_header",
    "read_node",
    "remove_computation",
    "remove_preprocessed",
    "remove_step",
    "schema_version_of_file",
    "set_default_limits",
    "strip_attachments",
    "v1",
    "v2",
]
