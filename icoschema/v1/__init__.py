"""Schema version 1: the complete public API of the current schema.

    from icoschema import v1

    recording = v1.Recording(sources=[v1.Source(...)])
    bundle = v1.DatasetBundle(recording=recording)
    bundle.to_hdf5("some_file.hdf5", format_version="1.2")

Pin the schema version by importing it from here rather than from the top-level `icoschema`, which is an
alias of the latest schema version. A newer schema version is a package of its own next to this one, with the
same layout, so code importing `icoschema.v1` keeps the classes, and the type checking, it was written against.

This package is self-contained: everything in it imports from the rest of the package only relatively (the one
exception is the version-neutral `icoschema._version`), so that the next schema version starts as a copy of it.
The names here are the objects defined in its submodules, not copies. The file format versions
(`hdf5_format_versions()`, `FormatVersion`) are those of the HDF5 layouts this schema version can be stored in.
"""

from .model.dataset_bundle import DatasetBundle
from .model.header import (
    ChannelHeader,
    ConversionHeader,
    DatasetHeader,
    EmbeddedFileHeader,
    FileHeader,
    PictureHeader,
    PreprocessedHeader,
    ProvenanceHeader,
    QualityHeader,
    SensorHeader,
    SourceHeader,
    StepHeader,
)
from .model.preprocessed_recording import PreprocessedRecording
from .model.recording import Recording
from .model.source import Source
from .schema.generated.dataset import (
    ChannelMetadata,
    Compensation,
    ComputationStatus,
    ComputationStep,
    Conversion,
    DerivedDataset,
    FrequencyCompensation,
    HardwareMetadata,
    LinearConversion,
    NoConversion,
    PolynomialConversion,
    Provenance,
    QualityChannel,
    RecordingData,
    RecordingMetadata,
    SamplingFrequencySource,
    Sensor,
)
from .storage.hdf5 import (
    FormatVersion,
    readable_versions,
    writable_versions,
)
from .storage.lazy import (
    ArrayDataset,
    ArrayFile,
    ArraySource,
    ArrayTable,
    open_arrays,
    read_header,
)


def hdf5_format_versions(*, writable: bool = False) -> tuple[str, ...]:
    """The HDF5 file format versions this package reads ("legacy" is the unversioned layout), or with
    `writable=True` the ones `to_hdf5(format_version=...)` can write."""
    return writable_versions() if writable else readable_versions()


__all__ = [
    "ArrayDataset",
    "ArrayFile",
    "ArraySource",
    "ArrayTable",
    "ChannelHeader",
    "ChannelMetadata",
    "Compensation",
    "ComputationStatus",
    "ComputationStep",
    "Conversion",
    "ConversionHeader",
    "DatasetBundle",
    "DatasetHeader",
    "DerivedDataset",
    "EmbeddedFileHeader",
    "FileHeader",
    "FormatVersion",
    "FrequencyCompensation",
    "HardwareMetadata",
    "LinearConversion",
    "NoConversion",
    "PictureHeader",
    "PolynomialConversion",
    "PreprocessedHeader",
    "PreprocessedRecording",
    "Provenance",
    "ProvenanceHeader",
    "QualityChannel",
    "QualityHeader",
    "Recording",
    "RecordingData",
    "RecordingMetadata",
    "SamplingFrequencySource",
    "Sensor",
    "SensorHeader",
    "Source",
    "SourceHeader",
    "StepHeader",
    "hdf5_format_versions",
    "open_arrays",
    "read_header",
]
