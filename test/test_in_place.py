"""The in-place writes at the top level (`icoschema.append_computation`, ...): those of the latest schema version,
read back by the version-neutral readers; a file of an older schema version is converted first."""

import shutil
from pathlib import Path

import numpy as np
import pytest

import icoschema
from icoschema import _schemas, migrate

ROOT = Path(__file__).resolve().parent
V1_FILE = ROOT / "v1" / "data" / "hdf5_1.4_1ch.hdf5"
NAMES = (
    "append_computation",
    "append_computation_chunks",
    "append_preprocessed",
    "append_step",
    "remove_computation",
    "remove_step",
)


def test_the_top_level_functions_are_those_of_the_latest_schema_version() -> None:
    latest = _schemas.schema(_schemas.LATEST)
    for name in NAMES:
        assert getattr(icoschema, name) is getattr(latest, name), name


def test_a_file_of_an_older_version_is_converted_before_it_is_written_to(tmp_path: Path) -> None:
    old = tmp_path / "old.hdf5"
    shutil.copy(V1_FILE, old)
    with pytest.raises(ValueError, match=r"migrate it first \(icoschema\.migrate\.convert_file\)"):
        icoschema.append_computation(str(old), "rms", np.ones(3))

    new = str(tmp_path / "new.hdf5")
    migrate.convert_file(str(old), new)
    icoschema.append_computation(new, "rms/channel1", np.arange(6.0).reshape(2, 3), unit="g")
    icoschema.append_step(
        new, icoschema.ComputationStep(node="rms", step_index=0, producer="test", output_keys=["rms/channel1"])
    )

    bundle = icoschema.read(new)
    assert bundle.computations["rms/channel1"].shape == [2, 3]
    assert [str(step.node) for step in bundle.steps][-1] == "rms"
    with icoschema.open_arrays(new) as arrays:
        np.testing.assert_array_equal(arrays.computations["rms/channel1"].read(1), [[3.0, 4.0, 5.0]])
