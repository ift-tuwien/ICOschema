"""`suspect_gaps`: a warning for the losses an 8-bit packet counter cannot count. The grid is always counted from
the counter (the timestamps of a Bluetooth recording vary far too much for that); the timestamps are only used to
notice a packet that came much later than its counter explains."""

from pathlib import Path

import numpy as np
import pytest

import icoschema
from icoschema import _grid
from icoschema import v2 as api

INTERVAL = 1000  # microseconds between two packets


def recording(
    packets: int, rows_per_packet: int, lost: set[int], *, jitter: float = 0.0, counter_wraps_lost: bool = True
) -> tuple[list[int], list[int]]:
    """Counter and timestamps of `packets` packets of which those in `lost` never arrived. The time is the true
    one (`packet * INTERVAL`) plus a random delay of up to `jitter` intervals."""
    rng = np.random.default_rng(1)
    counter: list[int] = []
    timestamps: list[int] = []
    for packet in range(packets):
        if packet in lost:
            continue
        delay = float(rng.uniform(0, jitter)) * INTERVAL if jitter else 0.0
        for row in range(rows_per_packet):
            counter.append(packet % 256)
            timestamps.append(int(packet * INTERVAL + delay + row * 10))
    return counter, timestamps


def write(path: Path, counter: list[int], timestamps: list[int]) -> None:
    channel = api.ChannelMetadata(sensor=api.Sensor(name="s", unit="g"), conversion=api.NoConversion())
    source = api.Source(
        name="source1",
        hardware_metadata=api.HardwareMetadata(channel1_metadata=channel),
        recording_metadata=api.RecordingMetadata(start_time="2026-03-04T05:06:07"),
        recording_data=api.RecordingData(
            timestamp=timestamps, counter=counter, channel1=[float(i) for i in range(len(counter))]
        ),
    )
    api.DatasetBundle(recording=api.Recording(sources=[source])).to_hdf5(str(path))


def reports(path: Path) -> tuple[icoschema.GapReport, icoschema.GapReport]:
    """The report of the full `Source` and of the lazy `ArraySource` (they must agree)."""
    full = api.DatasetBundle.from_hdf5(str(path)).recording.only_source().suspect_gaps()
    with icoschema.open_arrays(path) as arrays:
        lazy = next(iter(arrays.sources.values())).suspect_gaps()
    return full, lazy


@pytest.fixture(params=[1, 3], ids=["1row", "3rows"])
def rows_per_packet(request: pytest.FixtureRequest) -> int:
    return int(request.param)


@pytest.fixture(params=[7, 64, _grid.SCAN_ROWS], ids=lambda n: f"chunk{n}")
def chunks(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(_grid, "SCAN_ROWS", request.param)
    return int(request.param)


def check(tmp_path: Path, counter: list[int], timestamps: list[int]) -> icoschema.GapReport:
    path = tmp_path / "f.hdf5"
    write(path, counter, timestamps)
    full, lazy = reports(path)
    assert full == lazy
    return full


def test_a_clean_recording_is_not_suspect_even_with_wildly_varying_times(
    tmp_path: Path, rows_per_packet: int, chunks: int
) -> None:
    counter, timestamps = recording(2000, rows_per_packet, set(), jitter=5.0)
    report = check(tmp_path, counter, timestamps)
    assert not report.suspect and report.timestamps_checked


def test_a_gap_the_counter_explains_is_not_suspect(tmp_path: Path, rows_per_packet: int, chunks: int) -> None:
    counter, timestamps = recording(2000, rows_per_packet, {0, 5, *range(300, 340), *range(900, 1100)}, jitter=2.0)
    assert not check(tmp_path, counter, timestamps).suspect


@pytest.mark.parametrize("lost", [256, 512, 768])
def test_a_gap_of_256_k_packets_is_flagged_and_the_grid_is_not_corrected(
    tmp_path: Path, rows_per_packet: int, chunks: int, lost: int
) -> None:
    gone = set(range(700, 700 + lost))
    counter, timestamps = recording(2500, rows_per_packet, gone, jitter=3.0)
    report = check(tmp_path, counter, timestamps)
    assert report.suspect and report.hidden_gaps == 1 and report.inconsistent_run_lengths == ()
    assert report.first_hidden_row == 700 * rows_per_packet
    # counted from the counter, as always: the grid does not have the lost packets in it
    source = api.DatasetBundle.from_hdf5(str(tmp_path / "f.hdf5")).recording.only_source()
    assert source.sample_index()[-1] + 1 == (2500 - lost) * rows_per_packet


def test_a_loss_over_256_packets_the_counter_counts_short_is_flagged(
    tmp_path: Path, rows_per_packet: int, chunks: int
) -> None:
    counter, timestamps = recording(2500, rows_per_packet, set(range(700, 1000)))  # 300 lost: the counter says 44
    report = check(tmp_path, counter, timestamps)
    assert report.hidden_gaps == 1


def test_a_gap_of_255_packets_is_flagged_and_the_grid_still_raises(
    tmp_path: Path, rows_per_packet: int, chunks: int
) -> None:
    counter, timestamps = recording(2500, rows_per_packet, set(range(700, 955)), jitter=1.0)
    report = check(tmp_path, counter, timestamps)
    assert report.suspect
    assert len(report.inconsistent_run_lengths) == 2  # the normal packet size and the merged one
    assert max(report.inconsistent_run_lengths) == 2 * rows_per_packet
    source = api.DatasetBundle.from_hdf5(str(tmp_path / "f.hdf5")).recording.only_source()
    with pytest.raises(ValueError, match=r"inconsistent rows per packet.*suspect_gaps"):
        source.rows_per_packet()
    with (
        icoschema.open_arrays(tmp_path / "f.hdf5") as arrays,
        pytest.raises(ValueError, match=r"inconsistent rows per packet.*suspect_gaps"),
    ):
        next(iter(arrays.sources.values())).rows_per_packet()


def test_the_first_and_last_packet_may_be_cut(tmp_path: Path, chunks: int) -> None:
    counter, timestamps = recording(500, 3, set())
    counter, timestamps = counter[1:-1], timestamps[1:-1]  # starts and ends in the middle of a packet
    assert not check(tmp_path, counter, timestamps).suspect


def test_without_regular_packets_only_the_packet_sizes_are_checked(tmp_path: Path) -> None:
    counter, timestamps = recording(5, 1, set())
    report = check(tmp_path, counter, timestamps)
    assert not report.suspect and not report.timestamps_checked


def test_a_source_without_a_counter_has_nothing_to_report() -> None:
    path = Path(__file__).resolve().parent / "test_dual_stu.tdms"
    with icoschema.open_arrays(path) as arrays:
        for source in arrays.sources.values():
            assert source.suspect_gaps() == icoschema.GapReport()
    assert not icoschema.GapReport().suspect


def test_the_report_is_exported() -> None:
    assert "GapReport" in icoschema.__all__
