"""`icoschema.extract_index`: the description of a file for listing and searching, without images and files."""

import json
import shutil
from pathlib import Path

import pytest

import icoschema
from icoschema import _index
from icoschema.v2 import DatasetBundle

ROOT = Path(__file__).resolve().parent
PACKETS = ROOT / "v2" / "data" / "hdf5_2.0_1ch.hdf5"
MULTI = ROOT / "v2" / "data" / "hdf5_2.0_3ch_multi.hdf5"
TDMS = ROOT / "test_dual_stu.tdms"
V1_FILE = ROOT / "v1" / "data" / "hdf5_1.0_1ch.hdf5"
WITH_SENSORS = ROOT / "v2" / "test_with_sensors.hdf5"


@pytest.mark.parametrize("path", [PACKETS, MULTI, TDMS, V1_FILE], ids=lambda p: p.name)
def test_the_index_of_any_file_is_plain_json(path: Path) -> None:
    index = icoschema.extract_index(path)

    assert json.loads(json.dumps(index)) == index
    assert index["index_schema_version"] == icoschema.INDEX_SCHEMA_VERSION
    assert index["file"]["size"] == path.stat().st_size
    assert index["sources"], "every recording has a source"
    assert all(source["channels"] for source in index["sources"])


def test_a_bundle_lists_all_its_sources() -> None:
    names = [source["name"] for source in icoschema.extract_index(MULTI)["sources"]]
    assert names == [source.name for source in icoschema.read_header(MULTI).sources]
    assert len(names) > 1


def test_pictures_and_files_are_references_only(tmp_path: Path) -> None:
    path = tmp_path / "with_attachments.hdf5"
    shutil.copy(PACKETS, path)
    big_image = "A" * 100_000
    bundle = (
        DatasetBundle.from_hdf5(str(path))
        .with_picture("post__pictures", [big_image, big_image])
        .with_file(
            "report", b"x" * 5000, mime="application/pdf", original_name="Report 1.pdf"
        )
    )
    bundle.to_hdf5(str(path))

    index = icoschema.extract_index(path)

    assert index["pictures"] == [
        {"name": "post__pictures", "path": "pictures/post__pictures", "count": 2}
    ]
    assert index["files"] == [
        {
            "name": "report",
            "path": "files/report",
            "size": 5000,
            "mime": "application/pdf",
            "original_name": "Report 1.pdf",
        }
    ]
    assert big_image not in json.dumps(index)
    assert len(json.dumps(index)) < 20_000


def test_pre_and_post_metadata_are_parsed() -> None:
    source = icoschema.extract_index(WITH_SENSORS)["sources"][0]
    header = icoschema.read_header(WITH_SENSORS).sources[0]

    assert header.pre_metadata is not None, "the fixture has metadata"
    assert source["pre_metadata"] == icoschema.strip_attachments(
        json.loads(header.pre_metadata)
    )
    assert isinstance(source["pre_metadata"], dict)


def test_strip_attachments_replaces_images_and_long_text() -> None:
    long_text = "B" * (_index.MAX_INLINE_TEXT + 1)
    metadata = {
        "profile": "p",
        "parameters": {
            "pre_pictures": ["aGVsbG8=", "d29ybGQ="],
            "name": "tool 7",
            "note": long_text,
            "nested": [{"x_pictures": ["a"]}],
        },
    }

    stripped = icoschema.strip_attachments(metadata)

    assert stripped["profile"] == "p"
    assert stripped["parameters"]["name"] == "tool 7"
    assert stripped["parameters"]["pre_pictures"] == {
        "reference": "pictures",
        "count": 2,
    }
    assert stripped["parameters"]["nested"] == [
        {"x_pictures": {"reference": "pictures", "count": 1}}
    ]
    assert stripped["parameters"]["note"]["reference"] == "text"
    assert stripped["parameters"]["note"]["bytes"] == len(long_text)
    assert len(stripped["parameters"]["note"]["sha256"]) == 64
    assert metadata["parameters"]["pre_pictures"] == ["aGVsbG8=", "d29ybGQ="], (
        "the input is not changed"
    )


def test_an_index_over_the_limit_is_an_error() -> None:
    with pytest.raises(icoschema.IndexTooLargeError, match="more than the 10 allowed"):
        icoschema.extract_index(PACKETS, max_bytes=10)


def test_an_unsafe_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.hdf5"
    path.write_bytes(b"not a recording")
    with pytest.raises(ValueError):
        icoschema.extract_index(path)
