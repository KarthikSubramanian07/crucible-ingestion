"""Thermo Avantage .vgd XPS region files and ThermoXpsIngestor, fully offline.

No instrument data is needed: a small compound-file writer below lays out the streams
Avantage writes (VGData, VGDataAxes, VGSpaceAxes, the summary and acquisition property
sets) in 512-byte sectors, with streams under 4096 bytes in the mini stream as real
files have them. Sample names, folders and dates are made up.

    uv run pytest tests/test_thermo_xps_ingestor.py
"""
from __future__ import annotations

import json
import struct
import tracemalloc
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from crucible_ingestion.client import set_client
from crucible_ingestion.data_ingestion import parse
from crucible_ingestion.ingestors import thermo_xps_ingestor
from crucible_ingestion.ingestors.registry import capabilities, find_supported_ingestor
from crucible_ingestion.ingestors.thermo_xps_ingestor import (
    ACQUISITION_STREAM,
    SUMMARY_STREAM,
    CompoundFile,
    ThermoXpsIngestor,
    VgdFormatError,
    VgdSnapshotError,
    experiment_path,
    load_vgd_file,
    parse_vgd,
    plot_region,
    region_name,
    sample_from_path,
    split_core_level,
)

SECTOR, MINI, CUTOFF = 512, 64, 4096
FREE, END, FATSECT = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFD
HV = 1486.68
ACQUIRED = datetime(2024, 6, 18, 9, 30, tzinfo=UTC)
CREATED = ACQUIRED - timedelta(minutes=8)
EXPERIMENT = "20240618_film-7"
SETTING = "X-Ray001 400um"
# the account folder of the instrument computer in the recorded path; never ingested
ACCOUNT = "instrument-operator"
# kinds of axis in VGSpaceAxes
ENERGY, X_AXIS, Y_AXIS, ANGLE, LEVEL_INDEX, ETCH_TIME = 1, 3, 4, 5, 6, 8
STORAGE, STREAM, ROOT = 1, 2, 5


# ------------------------------------------------------- compound-file writer
def _pad(data: bytes, size: int) -> bytes:
    return data + b"\x00" * (-len(data) % size)


def dir_entry(name: str, kind: int, *, right: int = FREE, child: int = FREE,
              start: int = END, size: int = 0) -> bytes:
    enc = name.encode("utf-16-le") + b"\x00\x00"
    e = bytearray(128)
    e[: len(enc)] = enc
    struct.pack_into("<HBB", e, 64, len(enc), kind, 1)
    struct.pack_into("<III", e, 68, FREE, right, child)
    struct.pack_into("<III", e, 116, start, size, 0)
    return bytes(e)


def file_header(*, n_fat: int, dir_start: int, minifat_start: int = END, n_minifat: int = 0,
                difat_start: int = END, n_difat: int = 0, difat=()) -> bytes:
    header = bytearray(512)
    header[:8] = bytes.fromhex("d0cf11e0a1b11ae1")
    struct.pack_into("<HHHHH", header, 0x18, 0x3E, 3, 0xFFFE, 9, 6)
    struct.pack_into("<IIIIIIII", header, 0x2C, n_fat, dir_start, 0, CUTOFF,
                     minifat_start, n_minifat, difat_start, n_difat)
    listed = list(difat)[:109]
    struct.pack_into("<109I", header, 0x4C, *(listed + [FREE] * (109 - len(listed))))
    return bytes(header)


def compound_bytes(streams: dict[str, bytes], storages: int = 0) -> bytes:
    """The streams (flat names) as a version-3 compound file.

    `storages` adds that many storages after the streams, each one inside the one
    before it and each holding an empty stream, all with names of the full 31 characters.
    """
    names = list(streams)
    small = [n for n in names if len(streams[n]) < CUTOFF]
    big = [n for n in names if len(streams[n]) >= CUTOFF]

    mini_stream = b""
    minifat: list[int] = []
    mini_start: dict[str, int] = {}
    for n in small:
        data = streams[n]
        if not data:
            mini_start[n] = END
            continue
        first = len(mini_stream) // MINI
        count = -(-len(data) // MINI)
        mini_start[n] = first
        minifat += [first + i + 1 for i in range(count - 1)] + [END]
        mini_stream += _pad(data, MINI)

    dir_sectors = -(-(len(names) + 1 + 2 * storages) * 128 // SECTOR)
    minifat_sectors = -(-len(minifat) * 4 // SECTOR) if minifat else 0
    ministream_sectors = -(-len(mini_stream) // SECTOR)
    big_sectors = {n: -(-len(streams[n]) // SECTOR) for n in big}
    body = dir_sectors + minifat_sectors + ministream_sectors + sum(big_sectors.values())
    n_fat = 1
    while n_fat * (SECTOR // 4) < body + n_fat:
        n_fat += 1

    fat: list[int] = [FATSECT] * n_fat
    cursor = n_fat

    def chain(count: int) -> int:
        nonlocal cursor
        start = cursor
        fat.extend(start + i + 1 for i in range(count - 1))
        fat.append(END)
        cursor += count
        return start

    dir_start = chain(dir_sectors)
    minifat_start = chain(minifat_sectors) if minifat_sectors else END
    ministream_start = chain(ministream_sectors) if ministream_sectors else END
    big_start = {n: chain(c) for n, c in big_sectors.items()}
    fat += [FREE] * (n_fat * (SECTOR // 4) - len(fat))

    count = len(names) + 2 * storages
    entries = [dir_entry("Root Entry", ROOT, child=1 if count else FREE,
                         start=ministream_start, size=len(mini_stream))]
    for i, n in enumerate(names):
        start = mini_start[n] if n in mini_start else big_start[n]
        entries.append(dir_entry(n, STREAM, right=i + 2 if i + 1 < count else FREE,
                                 start=start, size=len(streams[n])))
    for k in range(storages):
        # a storage, the stream it holds, and as that stream's sibling the next storage
        at = len(names) + 1 + 2 * k
        entries.append(dir_entry(f"{k:031d}", STORAGE, child=at + 1))
        entries.append(dir_entry("i" * 31, STREAM, right=at + 2 if k + 1 < storages else FREE))
    directory = _pad(b"".join(entries), SECTOR)

    out = file_header(n_fat=n_fat, dir_start=dir_start, minifat_start=minifat_start,
                      n_minifat=minifat_sectors, difat=range(n_fat))
    out += struct.pack(f"<{len(fat)}I", *fat) + directory
    if minifat_sectors:
        out += _pad(struct.pack(f"<{len(minifat)}I", *minifat), SECTOR)
    out += _pad(mini_stream, SECTOR)
    for n in big:
        out += _pad(streams[n], SECTOR)
    return out


# ------------------------------------------------------------- property sets
def _lpwstr(text: str) -> bytes:
    raw = (text + "\x00").encode("utf-16-le")
    return struct.pack("<II", 31, len(raw) // 2) + _pad(raw, 4)


def _r4(value: float) -> bytes:
    return struct.pack("<If", 4, value)


def _filetime(when: datetime) -> bytes:
    ticks = int((when - datetime(1601, 1, 1, tzinfo=UTC)).total_seconds()) * 10**7
    return struct.pack("<IQ", 64, ticks)


def property_set(props: dict[int, bytes]) -> bytes:
    """A one-section property set; the values are already [type][data] encoded."""
    table = b""
    values = b""
    base = 8 + 8 * len(props)
    for pid, value in props.items():
        table += struct.pack("<II", pid, base + len(values))
        values += _pad(value, 4)
    section = struct.pack("<II", 8 + len(table) + len(values), len(props)) + table + values
    header = struct.pack("<HHI", 0xFFFE, 0, 0x00020006) + b"\x00" * 16 + struct.pack("<I", 1)
    return header + b"\x11" * 16 + struct.pack("<I", 48) + section


def acquisition_stream(*, title, sweeps, pass_energy, dwell, hv, gun, sample, acquired,
                       changed: dict[int, bytes] | None = None) -> bytes:
    props: dict[int, bytes] = {
        1: struct.pack("<Ih", 2, 1200),
        6: _lpwstr("K-Alpha+"),
        16: _lpwstr(rf"C:\UserData\{ACCOUNT}\Data\run\Experiment\{SETTING}"
                    rf"\{sample}\Depth Profile\{title}.VGD"),
        17: _lpwstr(" v5.988 : Build 06539"),
        306: struct.pack("<Ii", 3, sweeps),
        404: _r4(pass_energy),
        305: _r4(dwell),
        406: _r4(4.2),
        411: _lpwstr("Standard"),
        605: _lpwstr("Default FG03 mode"),
        106: _r4(12000.0),
        107: _r4(0.006),
        108: _r4(400.0),
        303: _filetime(acquired),
    }
    if hv is not None:
        props[105] = _r4(hv)
    if gun:
        props[704] = _r4(2000.0)
        props[708] = _lpwstr("Ar+")
        props[709] = _lpwstr("2000, High (monatomic)")
    props.update(changed or {})
    return property_set(props)


def summary_stream(title: str, changed: dict[int, bytes] | None = None) -> bytes:
    return property_set({
        1: struct.pack("<Ih", 2, 1200),
        2: _lpwstr(title),
        3: _lpwstr(EXPERIMENT),
        12: _filetime(CREATED),
        **(changed or {}),
    })


def _axis(count: int, start: float, step: float, kind: int, *, values=None,
          label: str = "", unit: str = "") -> bytes:
    """One axis record: three strings, count, start, step, a flag byte, values, kind."""
    def text(value: str) -> bytes:
        raw = (value + "\x00").encode("utf-16-le")
        return struct.pack("<i", len(raw)) + raw

    out = text(label) + text("") + text(unit) + struct.pack("<idd", count, start, step)
    if values is None:
        out += b"\x01"
    else:
        out += b"\x00" + struct.pack(f"<{len(values)}d", *values)
    return out + struct.pack("<i", kind)


def space_axes(n: int, ke0: float, step: float, levels: list[float], *,
               level_kind: int = ETCH_TIME, units: tuple[str, str] = ("", "")) -> bytes:
    """The axes of a region file: energy, then per level its value and its index."""
    axes = [_axis(n, ke0, step, ENERGY, unit=units[0])]
    if len(levels) > 1:
        mean_step = (levels[-1] - levels[0]) / (len(levels) - 1)
        axes.append(_axis(len(levels), levels[0], mean_step, level_kind, values=levels, unit=units[1]))
        axes.append(_axis(len(levels), 0.0, 1.0, LEVEL_INDEX))
    return struct.pack("<Ii", 0x20000, len(axes)) + b"".join(axes)


def data_axes(*last: int) -> bytes:
    """VGDataAxes: a version, the number of data axes, then (first, last, number, 0) per axis."""
    records = b"".join(struct.pack("<4i", 0, n, k + 1, 0) for k, n in enumerate(last))
    return struct.pack("<2i", 0x20000, len(last)) + records


def region_bytes(*, title="C1s Scan", be_hi=298.0, n=300, step=0.1, levels=(0.0, 30.3, 60.6),
                 sweeps=5, pass_energy=50.0, dwell=0.05, hv=HV, peak_be=284.8,
                 gun=True, sample="film-7", level_kind=ETCH_TIME, units=("", ""),
                 acquired=ACQUIRED, acquisition=None, summary=None) -> bytes:
    """A region file; `acquisition` and `summary` replace properties of the two sets by id."""
    photon = hv or 1486.6
    ke0 = photon - be_hi
    be = photon - (ke0 + step * np.arange(n))
    blocks = [200.0 + 5000.0 / (1 + i) * np.exp(-0.5 * ((be - peak_be) / 0.6) ** 2)
              for i in range(len(levels))]
    return compound_bytes({
        "VGData": np.concatenate(blocks).astype("<f8").tobytes(),
        "VGDataAxes": data_axes(n - 1, len(levels) - 1),
        "VGSpaceAxes": space_axes(n, ke0, step, list(levels), level_kind=level_kind, units=units),
        SUMMARY_STREAM: summary_stream(title, summary),
        ACQUISITION_STREAM: acquisition_stream(
            title=title, sweeps=sweeps, pass_energy=pass_energy, dwell=dwell, hv=hv, gun=gun,
            sample=sample, acquired=acquired, changed=acquisition),
        "VersionInfo": b"\x01\x00\x00\x00",
    })


def snapshot_bytes() -> bytes:
    """A camera image stored the way Avantage does: pixels in VGData, X and Y axes in micrometres.

    The X axis starts at 0 with a step of a few units, as an energy axis could: only
    its kind and unit say that it is not one.
    """
    width, height = 64, 48
    axes = (_axis(width, 0.0, 4.62, X_AXIS, label="X", unit="\u00b5m")
            + _axis(height, 0.0, 4.73, Y_AXIS, label="Y", unit="\u00b5m"))
    return compound_bytes({
        "VGData": np.arange(width * height, dtype="<f8").tobytes(),
        "VGDataAxes": data_axes(width - 1, height - 1),
        "VGSpaceAxes": struct.pack("<Ii", 0x20000, 2) + axes,
    })


def restreamed(data: bytes, **changes: bytes) -> bytes:
    """The compound file `data` with some of its streams replaced."""
    cf = CompoundFile(data, "source.vgd")
    streams = {name: cf.read(name) for name in cf.streams}
    streams.update({{"acquisition": ACQUISITION_STREAM}.get(k, k): v for k, v in changes.items()})
    return compound_bytes(streams)


def opaque(tmp_path: Path, data: bytes, name: str = "f3a9c1e0") -> str:
    """The bytes at a path with no name or extension of its own, as the worker stages them."""
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def traced_peak(call) -> int:
    """The most memory, in bytes, that was allocated at one time while `call` ran."""
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def refused(data: bytes) -> None:
    with pytest.raises(VgdFormatError):
        parse_vgd(data, "hostile.vgd")


# ------------------------------------------------------------------ reader
def test_compound_file_reader_reads_mini_and_regular_streams():
    cf = CompoundFile(region_bytes(n=400), "C1s Scan.VGD")  # VGData over the cutoff: regular sectors
    assert cf.streams["VGData"] == 3 * 400 * 8
    assert len(cf.read("VGDataAxes")) == 40  # from the mini stream
    assert cf.properties(SUMMARY_STREAM)[2].as_text() == "C1s Scan"
    assert cf.properties("no such stream") == {}
    with pytest.raises(VgdFormatError, match="no stream"):
        cf.read("no such stream")


def test_region_file_values(tmp_path):
    region = load_vgd_file(opaque(tmp_path, region_bytes()), "C1s Scan.VGD")
    assert region.title == "C1s Scan"
    assert region.counts.shape == (3, 300)
    assert region.etch_times_s == pytest.approx([0.0, 30.3, 60.6])
    assert region.ke_start == pytest.approx(HV - 298.0)
    assert region.ke_step == pytest.approx(0.1)
    be = region.binding_energy()
    # photon energy minus kinetic energy: the recorded work function is not taken off
    assert be[0] == pytest.approx(298.0)
    assert be[np.argmax(region.counts[0])] == pytest.approx(284.8, abs=0.06)
    assert region.counts[0].max() > region.counts[2].max()
    assert region.photon_energy_eV == pytest.approx(HV, abs=1e-3)
    assert region.photon_energy_assumed is False
    assert region.pass_energy_eV == pytest.approx(50.0)
    assert region.dwell_time_s == pytest.approx(0.05)
    assert region.sweeps_completed == 5
    assert region.work_function == pytest.approx(4.2)
    assert region.lens_mode == "Standard"
    assert region.instrument_model == "K-Alpha+"
    assert region.software_version == "v5.988 : Build 06539"
    assert region.sample_name == "film-7"
    assert region.experiment == EXPERIMENT
    assert region.date_acquired == ACQUIRED
    assert region.ion_gun == {"description": "Ar+ 2000, High (monatomic)", "species": "Ar+",
                              "mode": "2000, High (monatomic)", "energy_eV": 2000.0}


def test_axis_labels_and_units_do_not_move_the_values(tmp_path):
    # the axis records hold strings of any length, so nothing sits at a fixed offset
    data = region_bytes(units=("eV", "s"))
    region = load_vgd_file(opaque(tmp_path, data), "labelled.vgd")
    assert region.ke_start == pytest.approx(HV - 298.0)
    assert region.ke_step == pytest.approx(0.1)
    assert region.etch_times_s == pytest.approx([0.0, 30.3, 60.6])


def test_one_data_axis_is_one_spectrum():
    # no real file with a single data axis was at hand: this is the layout of the
    # two-axis files with its second record left out, 24 bytes instead of 40
    assert len(data_axes(299)) == 24
    energy_only = struct.pack("<Ii", 0x20000, 1) + _axis(300, HV - 298.0, 0.1, ENERGY)
    single = restreamed(region_bytes(levels=(0.0,), gun=False),
                        VGDataAxes=data_axes(299), VGSpaceAxes=energy_only)
    region = parse_vgd(single, "C1s Scan.VGD")
    assert region.counts.shape == (1, 300)
    assert region.etch_times_s is None and not region.is_depth_profile
    assert region.binding_energy()[0] == pytest.approx(298.0)

    # two axes named, one given
    cut = restreamed(region_bytes(), VGDataAxes=data_axes(299, 2)[:24])
    with pytest.raises(VgdFormatError, match="VGDataAxes is too short"):
        parse_vgd(cut, "C1s Scan.VGD")
    # a third axis would make VGData a block this reader has no shape for
    for axes in (data_axes(299, 2, 4), data_axes(), struct.pack("<2i", 0x20000, -1)):
        with pytest.raises(VgdFormatError, match="data axes, a region file has one or two"):
            parse_vgd(restreamed(region_bytes(), VGDataAxes=axes), "C1s Scan.VGD")


UNTIMED_LEVELS = pytest.mark.parametrize("axes", [
    # a second axis of another kind: the same rising numbers, but not seconds of etching
    space_axes(300, HV - 298.0, 0.1, [0.0, 15.0, 30.0], level_kind=ANGLE),
    # the energy axis alone
    struct.pack("<Ii", 0x20000, 1) + _axis(300, HV - 298.0, 0.1, ENERGY),
    # an etch-time axis for another number of levels
    space_axes(300, HV - 298.0, 0.1, [0.0, 30.3]),
    # etch times that do not rise
    space_axes(300, HV - 298.0, 0.1, [0.0, 30.3, 30.3]),
    # the level axis cut off part way
    space_axes(300, HV - 298.0, 0.1, [0.0, 30.3, 60.6])[:70],
], ids=["angle", "energy-only", "other-count", "not-rising", "cut-off"])


@UNTIMED_LEVELS
def test_levels_without_etch_times_are_not_given_any(axes):
    region = parse_vgd(restreamed(region_bytes(), VGSpaceAxes=axes), "C1s Scan.VGD")
    assert region.counts.shape == (3, 300)
    assert region.etch_times_s is None
    assert not region.is_depth_profile
    block = region.to_dict()
    assert block["num_levels"] == 3
    assert "etch_time" not in str(block)


def test_region_and_sample_names():
    assert split_core_level("C1s Scan") == ("C", "1s")
    assert split_core_level("Ag3d Scan") == ("Ag", "3d")
    assert split_core_level("Ti2p3/2") == ("Ti", "2p3/2")
    assert split_core_level("XPS Survey") == (None, None)
    assert region_name("Si2p Scan") == "Si 2p"
    assert region_name("XPS Survey") == "XPS Survey"
    assert region_name("Valence Scan") == "Valence"
    assert sample_from_path(r"C:\Data\Experiment\gun\film-7\Depth Profile\C1s Scan.VGD") == "film-7"
    assert sample_from_path(r"C:\Data\film-8\Depth Profile\C1s Scan.VGD") == "film-8"
    assert sample_from_path("film-8/Depth Profile/C1s Scan.VGD") == "film-8"
    assert sample_from_path("C1s Scan.VGD") is None
    assert sample_from_path(None) is None


def test_a_folder_outside_the_avantage_layout_is_not_taken_for_the_sample():
    # neither an 'Experiment' folder above it nor a profile folder below it: the
    # folder that holds the file may be an account folder, so it is not the sample
    account = r"C:\Users\some.person\C1s Scan.VGD"
    assert sample_from_path(account) is None
    assert experiment_path(account) == "C1s Scan.VGD"
    assert sample_from_path(r"D:\Data\film-8\C1s Scan.VGD") is None
    assert sample_from_path("Depth Profile/C1s Scan.VGD") is None
    # a file directly in the 'Experiment' folder has no sample folder either
    assert sample_from_path(r"C:\Users\some.person\run 3\Experiment\C1s Scan.VGD") is None
    assert experiment_path(r"C:\Users\some.person\run 3\Experiment\C1s Scan.VGD") == (
        r"run 3\Experiment\C1s Scan.VGD")

    region = parse_vgd(region_bytes(acquisition={16: _lpwstr(account)}), "C1s Scan.VGD")
    assert region.sample_name is None and region.recorded_path == "C1s Scan.VGD"
    assert "some.person" not in str(region.to_dict())


def test_recorded_path_keeps_the_experiment_and_drops_the_computer_folders():
    full = rf"C:\UserData\Some Person\XPS\run 3\Experiment\{SETTING}\film-7\Depth Profile\C1s Scan.VGD"
    kept = rf"run 3\Experiment\{SETTING}\film-7\Depth Profile\C1s Scan.VGD"
    assert experiment_path(full) == kept
    assert experiment_path(full.replace("\\", "/")[2:]) == kept.replace("\\", "/")
    # no 'Experiment' folder: from the sample folder down
    assert experiment_path(r"D:\Users\Some Person\film-8\Depth Profile\C1s Scan.VGD") == (
        r"film-8\Depth Profile\C1s Scan.VGD")
    # neither: the file name only
    assert experiment_path(r"D:\Users\Some Person\film-8\C1s Scan.VGD") == "C1s Scan.VGD"
    assert experiment_path("C1s Scan.VGD") == "C1s Scan.VGD"
    assert experiment_path(None) is None and experiment_path("") is None

    # the block of a region file holds the shortened path and nothing of the account folder
    block = parse_vgd(region_bytes(), "C1s Scan.VGD").to_dict()
    assert block["dataset_filename"] == rf"run\Experiment\{SETTING}\film-7\Depth Profile\C1s Scan.VGD"
    assert ACCOUNT not in str(block) and "UserData" not in str(block)


# ------------------------------------------------- files that are not region files
NOT_COMPOUND = b"not a compound file at all\n" * 40
OTHER_COMPOUND = compound_bytes({"WordDocument": b"\x00" * 600})


def test_camera_snapshot_is_recognised_and_refused(tmp_path):
    with pytest.raises(VgdSnapshotError, match="camera snapshot"):
        load_vgd_file(opaque(tmp_path, snapshot_bytes()), "film-7.vgd")


def test_damaged_region_file_is_not_called_a_snapshot():
    good = region_bytes()
    for start, step in ((HV - 298.0, 0.0), (float("nan"), 0.1), (-5.0, 0.1), (HV - 298.0, 900.0)):
        bad = restreamed(good, VGSpaceAxes=space_axes(300, start, step, [0.0, 30.3, 60.6]))
        with pytest.raises(VgdFormatError, match="no usable energy axis") as caught:
            parse_vgd(bad, "C1s Scan.VGD")
        assert not isinstance(caught.value, VgdSnapshotError)
    # an energy axis for another number of points than the data has
    bad = restreamed(good, VGSpaceAxes=space_axes(299, HV - 298.0, 0.1, [0.0, 30.3, 60.6]))
    with pytest.raises(VgdFormatError, match="no usable energy axis"):
        parse_vgd(bad, "C1s Scan.VGD")
    # no axis record at all
    with pytest.raises(VgdFormatError, match="first axis"):
        parse_vgd(restreamed(good, VGSpaceAxes=struct.pack("<Ii", 0x20000, 1) + b"\x00" * 30), "x.vgd")
    with pytest.raises(VgdFormatError, match="names 0 axes"):
        parse_vgd(restreamed(good, VGSpaceAxes=b"\x00" * 60), "x.vgd")


def test_spatial_first_axis_is_refused_even_when_it_reads_like_energies():
    # a map along a line: the first axis has no kind this reader knows, only its unit
    line = struct.pack("<Ii", 0x20000, 1) + _axis(300, 0.0, 2.0, 99, label="X", unit="\u00b5m")
    with pytest.raises(VgdSnapshotError, match="300 X"):
        parse_vgd(restreamed(region_bytes(levels=(0.0,)), VGSpaceAxes=line), "line.vgd")


def test_other_content_with_the_extension_is_refused(tmp_path):
    with pytest.raises(VgdFormatError):
        load_vgd_file(opaque(tmp_path, NOT_COMPOUND, "text"), "notes.vgd")
    with pytest.raises(VgdFormatError, match="without Avantage spectrum streams"):
        load_vgd_file(opaque(tmp_path, OTHER_COMPOUND, "doc"), "report.vgd")
    with pytest.raises(VgdFormatError, match="cannot be read"):
        load_vgd_file(str(tmp_path / "missing"), "gone.vgd")


DAMAGED = pytest.mark.parametrize("mutate", [
    lambda b: b[:100],                               # truncated header
    lambda b: b[:512],                               # a header and nothing else
    lambda b: b[:2000],                              # truncated body
    lambda b: b[:512] + b"\xff" * (len(b) - 512),    # destroyed allocation table
    lambda b: b[:0x1E] + b"\x07\x00" + b[0x20:],     # unsupported sector size
    lambda b: b[:0x30] + struct.pack("<I", 0xFFFF) + b[0x34:],  # directory outside the file
], ids=["short", "header-only", "truncated", "no-fat", "sector-size", "directory"])


@DAMAGED
def test_damaged_files_fail_cleanly(tmp_path, mutate):
    with pytest.raises(VgdFormatError):
        load_vgd_file(opaque(tmp_path, mutate(region_bytes())), "bad.vgd")


def test_looping_sector_chain_is_refused():
    good = region_bytes(n=600)
    (dir_start,) = struct.unpack_from("<I", good, 0x30)
    raw = bytearray(good)
    struct.pack_into("<I", raw, 512 + 4 * dir_start, dir_start)  # the directory chain points at itself
    with pytest.raises(VgdFormatError, match="broken sector chain"):
        CompoundFile(bytes(raw), "loop.vgd")

    # the chain of a stream that comes back to its own first sector
    cf = CompoundFile(good, "good.vgd")
    first = cf._where["VGData"][0]
    raw = bytearray(good)
    struct.pack_into("<I", raw, 512 + 4 * (first + 1), first)
    with pytest.raises(VgdFormatError, match="broken sector chain"):
        CompoundFile(bytes(raw), "loop.vgd").read("VGData")


def test_data_shorter_than_the_axes_is_refused(tmp_path):
    good = region_bytes()
    short = restreamed(good, VGData=CompoundFile(good, "good.vgd").read("VGData")[:-800])
    with pytest.raises(VgdFormatError, match="the axes need 900"):
        load_vgd_file(opaque(tmp_path, short), "short.vgd")


# ------------------------------------------- files built to waste memory or time
def crowded_property_set(n_props: int) -> bytes:
    """A property set whose n_props properties all point at the start of the section."""
    table = b"".join(struct.pack("<II", 1000 + k, 8) for k in range(n_props))
    section = struct.pack("<II", 8 + len(table), n_props) + table
    header = struct.pack("<HHI", 0xFFFE, 0, 0x00020006) + b"\x00" * 16 + struct.pack("<I", 1)
    return header + b"\x11" * 16 + struct.pack("<I", 48) + section


def crowded_properties() -> bytes:
    """A region file with one property more than the limit."""
    return restreamed(region_bytes(), acquisition=crowded_property_set(
        thermo_xps_ingestor.MAX_PROPERTIES + 1))


def inflated_table(extra: int = 50) -> bytes:
    """A region file with extra table-of-tables sectors that all name sector 0, and a table count to match.

    Each repeat used to add 128 entries to the allocation table, a gigabyte per megabyte of file.
    """
    good = region_bytes()
    n_sectors = (len(good) - SECTOR) // SECTOR
    inflated = bytearray(good)
    for i in range(extra):
        following = n_sectors + i + 1 if i + 1 < extra else END
        inflated += struct.pack("<128I", *([0] * 127 + [following]))
    struct.pack_into("<I", inflated, 0x2C, 1 + 127 * extra)
    struct.pack_into("<II", inflated, 0x44, n_sectors, extra)
    return bytes(inflated)


def padded_axes() -> bytes:
    """A region file whose axis stream is followed by padding up to over the limit."""
    axes = space_axes(300, HV - 298.0, 0.1, [0.0, 30.3, 60.6])
    return restreamed(region_bytes(), VGSpaceAxes=axes + b"\x00" * thermo_xps_ingestor.MAX_AXES_BYTES)


def nested_storages(count: int = 1000) -> bytes:
    """One stream and `count` storages, each inside the one before it."""
    return compound_bytes({"VGData": b"\x00" * 64}, storages=count)


def test_properties_share_the_stream_instead_of_copying_it():
    # each property used to hold its own copy of the stream from its offset to the end,
    # so memory grew with the square of the number of properties
    n = thermo_xps_ingestor.MAX_PROPERTIES
    cf = CompoundFile(restreamed(region_bytes(), acquisition=crowded_property_set(n)), "many.vgd")
    props = cf.properties(ACQUISITION_STREAM)
    assert len(props) == n
    stream = cf.read(ACQUISITION_STREAM)
    assert all(len(p.data) == len(stream) for p in props.values())
    assert len({id(p.data) for p in props.values()}) == 1  # one bytes object, shared
    assert "data=" not in repr(props[1000])
    # a value is decoded where it lies and never past the end of the section
    assert props[1000].as_text() is None and props[1000].as_float() is None  # no such type
    cut = thermo_xps_ingestor.PropertyValue(5, stream, len(stream) - 4, len(stream))
    assert cut.as_float() is None and cut.as_datetime() is None and cut.as_text() is None


def test_property_table_over_the_limit_is_refused(monkeypatch):
    with pytest.raises(VgdFormatError, match="over the limit of 4096"):
        parse_vgd(crowded_properties(), "many.vgd")

    monkeypatch.setattr(thermo_xps_ingestor, "MAX_PROPERTY_BYTES", 256)
    with pytest.raises(VgdFormatError, match="over the 256-byte limit"):
        parse_vgd(region_bytes(), "C1s Scan.VGD")


def test_allocation_table_cannot_outgrow_the_file():
    good = region_bytes()
    n_sectors = (len(good) - SECTOR) // SECTOR

    # the same table sector named twice in the header
    twice = bytearray(good)
    struct.pack_into("<I", twice, 0x2C, 2)
    struct.pack_into("<II", twice, 0x4C, 0, 0)
    with pytest.raises(VgdFormatError, match="listed twice"):
        CompoundFile(bytes(twice), "twice.vgd")

    # the same table sector named over and over by sectors of the table of tables
    with pytest.raises(VgdFormatError, match="allocation table"):
        CompoundFile(inflated_table(), "inflated.vgd")

    # a count of table sectors beyond the sectors of the file
    counted = bytearray(good)
    struct.pack_into("<I", counted, 0x2C, n_sectors + 1)
    with pytest.raises(VgdFormatError, match="allocation table larger than the file"):
        CompoundFile(bytes(counted), "counted.vgd")

    # the table read from a sound file has one entry per sector of its table sectors
    assert len(CompoundFile(good, "good.vgd")._fat) == SECTOR // 4


def test_allocation_tables_take_four_bytes_an_entry():
    # every sector of the file named as a sector of the allocation table: as a list of
    # Python integers the table took about nine times the file
    n_sectors = 4000
    n_difat = -(-(n_sectors - 109) // 127)
    body = bytearray(b"\x41" * (n_sectors * SECTOR))
    listed = list(range(109, n_sectors))
    for i in range(n_difat):
        chunk = listed[i * 127:(i + 1) * 127]
        chunk += [FREE] * (127 - len(chunk))
        struct.pack_into("<128I", body, i * SECTOR, *chunk, i + 1 if i + 1 < n_difat else END)
    data = file_header(n_fat=n_sectors, dir_start=n_sectors - 1, difat=range(109),
                       difat_start=0, n_difat=n_difat) + bytes(body)
    assert traced_peak(lambda: refused(data)) < 2 * len(data)


def test_table_of_tables_is_read_only_as_far_as_the_table_needs():
    # every sector chained as a sector of the table of tables and a header that asks
    # for all of them, in a file whose table needs none: they used to be read all the same
    n_sectors = 4000
    body = np.full((n_sectors, 128), 0x41414141, dtype="<u4")
    body[:, 127] = np.arange(1, n_sectors + 1)
    body[-1, 127] = END
    data = file_header(n_fat=1, dir_start=5, difat=[3], difat_start=0,
                       n_difat=0xFFFFFFFF) + body.tobytes()
    assert traced_peak(lambda: refused(data)) < len(data) // 4


def test_storages_are_not_entered():
    # a stream inside a storage is not a stream of the root, and the paths of nested
    # storages are never built: 1000 of them used to cost 60 times the file
    nested = nested_storages()
    cf = CompoundFile(nested, "nested.vgd")
    assert cf.streams == {"VGData": 64}
    assert not cf.exists("i" * 31)
    assert traced_peak(lambda: CompoundFile(nested, "nested.vgd")) < 2 * len(nested)
    with pytest.raises(VgdFormatError, match="without Avantage spectrum streams"):
        parse_vgd(nested, "nested.vgd")

    # the streams of a region file are found beside a storage, as real files have one
    cf = CompoundFile(region_bytes(), "C1s Scan.VGD")
    with_storage = compound_bytes({name: cf.read(name) for name in cf.streams}, storages=3)
    assert parse_vgd(with_storage, "C1s Scan.VGD").counts.shape == (3, 300)


def test_a_small_file_is_read_without_reserving_the_size_limit(tmp_path):
    path = opaque(tmp_path, region_bytes())
    assert traced_peak(lambda: load_vgd_file(path, "C1s Scan.VGD")) < 1024 * 1024


def test_padded_axis_stream_is_refused_without_being_searched(monkeypatch):
    # the level values used to be looked for at every byte offset of the stream
    with pytest.raises(VgdFormatError, match="VGSpaceAxes is .* over the limit"):
        parse_vgd(padded_axes(), "padded.vgd")

    # under the limit the axis records are read once, in order, and the padding ignored:
    # values that sit elsewhere in the stream are not found by a search
    calls = []
    read_axis = thermo_xps_ingestor._read_axis
    monkeypatch.setattr(thermo_xps_ingestor, "_read_axis",
                        lambda raw, off: calls.append(off) or read_axis(raw, off))
    energy_only = struct.pack("<Ii", 0x20000, 3) + _axis(300, HV - 298.0, 0.1, ENERGY)
    hidden = energy_only + b"\x00" * 4000 + struct.pack("<3d", 0.0, 30.3, 60.6) + b"\x00" * 4000
    region = parse_vgd(restreamed(region_bytes(), VGSpaceAxes=hidden), "hidden.vgd")
    assert region.etch_times_s is None
    assert len(calls) <= thermo_xps_ingestor.MAX_AXES


def many_levels(n_levels: int, n: int = 2) -> bytes:
    """A region file of n_levels etch levels with n points each."""
    times = [30.0 * i for i in range(n_levels)]
    return restreamed(region_bytes(n=n), VGData=np.ones(n * n_levels, "<f8").tobytes(),
                      VGDataAxes=data_axes(n - 1, n_levels - 1),
                      VGSpaceAxes=space_axes(n, 1000.0, 0.1, times))


def test_level_and_axis_counts_are_capped():
    assert parse_vgd(many_levels(thermo_xps_ingestor.MAX_LEVELS), "levels.vgd").num_levels == 500
    with pytest.raises(VgdFormatError, match="2 x 501 values is over the limit"):
        parse_vgd(many_levels(thermo_xps_ingestor.MAX_LEVELS + 1), "levels.vgd")
    crowded = struct.pack("<Ii", 0x20000, thermo_xps_ingestor.MAX_AXES + 1)
    with pytest.raises(VgdFormatError, match="names 9 axes"):
        parse_vgd(restreamed(region_bytes(), VGSpaceAxes=crowded + b"\x00" * 40), "axes.vgd")


def test_size_limit(tmp_path, monkeypatch):
    path = opaque(tmp_path, region_bytes())
    monkeypatch.setattr(thermo_xps_ingestor, "MAX_FILE_BYTES", 1024)
    with pytest.raises(VgdFormatError, match="over the 1024-byte limit"):
        load_vgd_file(path, "big.vgd")


def endless_text() -> bytes:
    """A region file whose text properties are 65,535 characters each or hold control characters."""
    endless = _lpwstr("A" * 65_535)
    return region_bytes(
        summary={2: endless, 3: endless},
        acquisition={6: endless, 16: endless, 17: endless, 411: _lpwstr("Stan\x07dard"),
                     605: _lpwstr("Default\r\nFG03"), 708: endless, 709: endless})


def test_text_values_are_capped_and_free_of_control_characters():
    limit = thermo_xps_ingestor.MAX_TEXT_CHARS
    region = parse_vgd(endless_text(), "C1s Scan.VGD")
    # the title falls back to the file name, the other values are left out
    assert region.title == "C1s Scan"
    assert region.experiment is None and region.instrument_model is None
    assert region.recorded_path is None and region.sample_name is None
    assert region.software_version is None and region.lens_mode is None
    assert region.flood_gun_mode is None and region.ion_gun == {}
    assert len(str(region.to_dict())) < 2000

    # a value of exactly the limit is kept, one character more is not
    at = parse_vgd(region_bytes(acquisition={411: _lpwstr("m" * limit)}), "C1s Scan.VGD")
    over = parse_vgd(region_bytes(acquisition={411: _lpwstr("m" * (limit + 1))}), "C1s Scan.VGD")
    assert at.lens_mode == "m" * limit and over.lens_mode is None
    # padding after the first NUL is not part of the value, whatever it holds
    padded = struct.pack("<II", 31, 12) + "Standard".encode("utf-16-le") + b"\x00\x00\x00\xd8\x07\x00\x00\x00"
    assert parse_vgd(region_bytes(acquisition={411: padded}), "C1s Scan.VGD").lens_mode == "Standard"


def _ticks(value: int) -> bytes:
    """A FILETIME property of that many 100 ns ticks since 1601."""
    return struct.pack("<IQ", 64, value)


YEAR_9999 = 2650467743999999999


def test_dates_outside_a_plausible_window_are_absent():
    # the acquisition start is damage: the creation time of the summary is used
    for bad in (1, YEAR_9999, 2**64 - 1):
        region = parse_vgd(region_bytes(acquisition={303: _ticks(bad), 304: _ticks(bad)}), "C1s Scan.VGD")
        assert region.date_acquired == CREATED
        assert region.date_completed is None
    # a date after tomorrow has not happened yet
    ahead = datetime.now(UTC) + timedelta(days=3)
    assert parse_vgd(region_bytes(acquired=ahead), "C1s Scan.VGD").date_acquired == CREATED
    # no date at all
    undated = region_bytes(acquisition={303: _ticks(1)}, summary={12: _ticks(YEAR_9999)})
    assert parse_vgd(undated, "C1s Scan.VGD").date_acquired is None


# ---------------------------------------------------------------- ingestor
TEST_DSID = "0tj5ftr59szcd0000g7f5yd9xr"


class FakeDatasets:
    def __init__(self, existing=None):
        self.existing = existing

    def get(self, dsid, include_metadata=True):
        return self.existing

    def list_files(self, dsid):
        return []


@pytest.fixture
def offline_client():
    set_client(SimpleNamespace(datasets=FakeDatasets()))
    yield
    set_client(None)


def ingestor(path: str, file_name: str) -> ThermoXpsIngestor:
    return ThermoXpsIngestor(file_to_upload=path, file_name=file_name, unique_id="x")


def test_matches_by_name_and_content(tmp_path):
    path = opaque(tmp_path, region_bytes())
    assert ingestor(path, "C1s Scan.VGD").is_file_supported()
    assert ingestor(path, "c1s scan.vgd").is_file_supported()
    assert not ingestor(path, "C1s Scan.txt").is_file_supported()
    # without a file name the opaque path is all there is to match on
    assert not ThermoXpsIngestor(file_to_upload=path, unique_id="x").is_file_supported()

    ig, name = find_supported_ingestor(path, "x", file_name="C1s Scan.VGD")
    assert name == "ThermoXpsIngestor"
    assert isinstance(ig, ThermoXpsIngestor)


def test_camera_snapshot_is_not_ingested(tmp_path):
    path = opaque(tmp_path, snapshot_bytes())
    assert not ingestor(path, "film-7.vgd").is_file_supported()
    assert find_supported_ingestor(path, "x", file_name="film-7.vgd") == (None, None)


def test_files_the_reader_refuses_are_not_supported(tmp_path, monkeypatch):
    unreadable = {
        "text": NOT_COMPOUND,
        "document": OTHER_COMPOUND,
        "properties": crowded_properties(),
        "table": inflated_table(),
        "axes": padded_axes(),
        "storages": nested_storages(),
        "levels": many_levels(thermo_xps_ingestor.MAX_LEVELS + 1),
    }
    for name, data in unreadable.items():
        assert not ingestor(opaque(tmp_path, data, name), f"{name}.vgd").is_file_supported(), name
    assert not ingestor(str(tmp_path / "missing"), "gone.vgd").is_file_supported()

    path = opaque(tmp_path, region_bytes(), "big")
    assert ingestor(path, "big.vgd").is_file_supported()
    monkeypatch.setattr(thermo_xps_ingestor, "MAX_FILE_BYTES", 1024)
    assert not ingestor(path, "big.vgd").is_file_supported()


@DAMAGED
def test_damaged_files_are_not_supported(tmp_path, mutate):
    assert not ingestor(opaque(tmp_path, mutate(region_bytes())), "bad.vgd").is_file_supported()


@UNTIMED_LEVELS
def test_levels_without_etch_times_get_no_etch_events(tmp_path, offline_client, axes):
    data = restreamed(region_bytes(), VGSpaceAxes=axes)
    packet = parse(opaque(tmp_path, data), "dsid_levels", file_name="C1s Scan.VGD")
    md = packet.scientific_metadata
    # the three spectra are there, numbered by index; no duration is stated anywhere
    assert md["total_spectra"] == 3
    assert [s["index"] for s in md["spectra"]] == [1, 2, 3]
    assert "events" not in md and "depth_profile" not in md
    block = md["regions"]["C1s Scan.VGD"]
    assert block["num_levels"] == 3
    assert "cumulative_etch_times_s" not in block
    assert "etch_time" not in json.dumps(md)
    assert "depth profile" not in packet.keywords
    assert [t["caption"] for t in packet.thumbnails] == ["C1s Scan", "C1s Scan depth map"]


def test_account_folder_of_the_recorded_path_never_reaches_the_packet(tmp_path, offline_client):
    packet = parse(opaque(tmp_path, region_bytes()), "dsid_path", file_name="C1s Scan.VGD")
    assert packet.scientific_metadata["regions"]["C1s Scan.VGD"]["dataset_filename"] == (
        rf"run\Experiment\{SETTING}\film-7\Depth Profile\C1s Scan.VGD")
    assert ACCOUNT not in json.dumps(packet.to_dict())
    assert "UserData" not in json.dumps(packet.to_dict())


def test_a_file_saved_outside_the_avantage_layout_names_no_sample(tmp_path, offline_client):
    # no 'Experiment' folder: the folder that holds the file is an account folder here
    loose = region_bytes(acquisition={16: _lpwstr(r"C:\Users\some.person\C1s Scan.VGD")})
    packet = parse(opaque(tmp_path, loose), "dsid_loose", file_name="C1s Scan.VGD")
    md = packet.scientific_metadata
    assert "sample_name" not in md
    assert md["regions"]["C1s Scan.VGD"]["dataset_filename"] == "C1s Scan.VGD"
    assert "some.person" not in json.dumps(packet.to_dict())


def test_endless_text_never_reaches_the_packet(tmp_path, offline_client):
    packet = parse(opaque(tmp_path, endless_text()), "dsid_text", file_name="C1s Scan.VGD")
    body = json.dumps(packet.to_dict()["scientific_metadata"])
    assert "AAAA" not in body and "\\u0007" not in body and "\\r" not in body
    assert len(body) < 4000
    assert max(len(k) for k in packet.keywords) < 20


def test_a_file_without_a_plausible_date_takes_the_time_of_the_upload(tmp_path, offline_client):
    undated = region_bytes(acquisition={303: _ticks(1)}, summary={12: _ticks(YEAR_9999)})
    packet = parse(opaque(tmp_path, undated), "dsid_dates", file_name="C1s Scan.VGD")
    assert "date_acquired" not in packet.scientific_metadata
    assert "date_acquired" not in packet.scientific_metadata["regions"]["C1s Scan.VGD"]
    assert packet.dataset_fields["timestamp"][:2] == "20"


def test_a_plot_draws_a_bounded_number_of_levels(monkeypatch):
    drawn = []
    monkeypatch.setattr(thermo_xps_ingestor, "_figure_image",
                        lambda fig: drawn.append(len(fig.axes[0].lines)) or Image.new("RGB", (4, 4)))
    plot_region(parse_vgd(many_levels(thermo_xps_ingestor.MAX_LEVELS), "levels.vgd"), "levels")
    plot_region(parse_vgd(region_bytes(), "C1s Scan.VGD"), "C1s Scan")
    # 40 of the 500 levels, and all three of a file that has three
    assert drawn == [thermo_xps_ingestor.MAX_PLOT_LEVELS, 3]


def test_a_long_noisy_spectrum_is_drawn_with_a_bounded_number_of_points(monkeypatch):
    # a noisy line of 120,000 points costs the renderer hundreds of MB; the plot keeps
    # the lowest and highest count of each stretch instead, so the spike stays drawn
    n = 120_000
    counts = 200.0 + 50.0 * np.random.default_rng(1).random(n)
    counts[70_001] = 5_000.0
    data = compound_bytes({
        "VGData": counts.astype("<f8").tobytes(),
        "VGDataAxes": data_axes(n - 1),
        "VGSpaceAxes": struct.pack("<Ii", 0x20000, 1) + _axis(n, 100.0, 0.01, ENERGY),
    })
    lines = []
    monkeypatch.setattr(thermo_xps_ingestor, "_figure_image",
                        lambda fig: lines.extend(fig.axes[0].lines) or Image.new("RGB", (4, 4)))
    plot_region(parse_vgd(data, "C1s Scan.VGD"), "C1s Scan")
    (line,) = lines
    x, y = np.asarray(line.get_xdata()), np.asarray(line.get_ydata())
    assert len(y) <= thermo_xps_ingestor.MAX_PLOT_POINTS
    assert y.max() == counts.max() and y.min() == counts.min()
    assert np.all(np.diff(x) <= 0)  # still in order along the energy axis

    # every point of a spectrum that fits, and at most the cap for any length
    assert len(thermo_xps_ingestor.envelope_indices(counts[:2_000])) == 2_000
    for size in (4_001, 9_999, 120_000, 2_000_000):
        keep = thermo_xps_ingestor.envelope_indices(np.random.default_rng(size).random(size))
        assert len(keep) <= thermo_xps_ingestor.MAX_PLOT_POINTS
        assert keep[0] >= 0 and keep[-1] < size and np.all(np.diff(keep) >= 0)


# ------------------------------------------------------------------ packet
def test_depth_profile_packet(tmp_path, offline_client):
    path = opaque(tmp_path, region_bytes())
    packet = parse(path, "dsid_depth", file_name="C1s Scan.VGD")

    assert packet.ingestion_class == "ThermoXpsIngestor"
    df = packet.dataset_fields
    assert df["measurement"] == "XPS"
    assert df["data_type"] == "XPS Spectrum"
    assert df["data_format"] == "VGD"
    assert df["dataset_name"] == "C1s Scan.VGD"
    assert df["timestamp"] == ACQUIRED.isoformat()
    # no Crucible instrument record is known, so none is claimed
    assert df["instrument_name"] is None
    assert df["instrument_id"] is None
    assert df["instrument_mfid"] is None
    assert {"XPS", "XPS Spectrum", "Thermo Avantage", "K-Alpha+", "depth profile"} <= set(packet.keywords)

    md = packet.scientific_metadata
    json.dumps(md)
    assert md["source_file"] == "C1s Scan.VGD"
    assert md["vendor"] == "Thermo Scientific"
    assert md["acquisition_software"] == "Avantage"
    assert md["software_version"] == "v5.988 : Build 06539"
    assert md["instrument_model"] == "K-Alpha+"
    assert md["experiment"] == EXPERIMENT
    assert md["sample_name"] == "film-7"
    assert md["technique"] == "XPS"
    assert md["date_acquired"] == ACQUIRED.isoformat()
    assert md["photon_energy_eV"] == pytest.approx(HV, abs=1e-3)
    assert "photon_energy_assumed" not in md
    assert md["anode_voltage_V"] == 12000.0
    assert md["emission_current_A"] == pytest.approx(0.006)
    assert md["xray_spot_size_um"] == 400.0
    assert md["flood_gun_mode"] == "Default FG03 mode"
    assert md["total_spectra"] == 3
    assert md["spectra_summary"] == ["C 1s (3x, pass energy 50 eV, sweeps 5)"]

    # the same per-spectrum keys the Kratos ingestor writes, one entry per etch level
    assert [s["index"] for s in md["spectra"]] == [1, 2, 3]
    spec = md["spectra"][1]
    assert spec["region"] == "C 1s"
    assert spec["technique"] == "XPS"
    assert spec["chemical_symbol"] == "C"
    assert spec["transition"] == "1s"
    assert spec["pass_energy_eV"] == 50.0
    assert spec["dwell_time_s"] == 0.05
    assert spec["sweeps_completed"] == 5
    assert spec["date_acquired"] == ACQUIRED.isoformat()
    assert spec["abscissa_label"] == "Kinetic Energy"
    assert spec["abscissa_unit"] == "eV"
    assert spec["ordinate_label"] == "Intensity"
    assert spec["ordinate_unit"] == "counts"
    assert spec["start_energy"] == pytest.approx(HV - 298.0)
    assert spec["step_size"] == pytest.approx(0.1)
    assert spec["num_points"] == 300
    assert spec["binding_energy_range_eV"] == pytest.approx([298.0, 268.1])
    assert spec["photon_energy_eV"] == pytest.approx(HV, abs=1e-3)
    assert spec["work_function"] == 4.2
    assert spec["source_file"] == "C1s Scan.VGD"
    assert not any(isinstance(v, (list, dict)) and len(v) > 2 for v in spec.values())
    # a spectrum carries the time etched before it under the name the events use for
    # it; etch_time_s is the length of one cycle, as in the Kratos events
    assert spec["etch_level"] == 1
    assert spec["cumulative_etch_time_s"] == 30.3
    assert "etch_time_s" not in spec

    assert md["depth_profile"] == {
        "levels": 3,
        "cumulative_etch_times_s": [0.0, 30.3, 60.6],
        "total_etch_time_s": 60.6,
        "ion_gun": {"description": "Ar+ 2000, High (monatomic)", "species": "Ar+",
                    "mode": "2000, High (monatomic)", "energy_eV": 2000.0},
    }
    assert md["events"] == [
        {"event_type": "Ion Gun Etch", "cycle": 1, "etch_time_s": 30.3,
         "cumulative_etch_time_s": 30.3, "beam_voltage_V": 2000.0, "ion_species": "Ar+",
         "ion_gun_mode": "2000, High (monatomic)"},
        {"event_type": "Ion Gun Etch", "cycle": 2, "etch_time_s": 30.3,
         "cumulative_etch_time_s": 60.6, "beam_voltage_V": 2000.0, "ion_species": "Ar+",
         "ion_gun_mode": "2000, High (monatomic)"},
    ]
    assert [s["cumulative_etch_time_s"] for s in md["spectra"][1:]] == [
        e["cumulative_etch_time_s"] for e in md["events"]]

    block = md["regions"]["C1s Scan.VGD"]
    assert block["title"] == "C1s Scan"
    assert block["num_levels"] == 3
    assert block["cumulative_etch_times_s"] == [0.0, 30.3, 60.6]
    assert block["dataset_filename"].endswith(r"film-7\Depth Profile\C1s Scan.VGD")
    assert block["ion_gun"]["species"] == "Ar+"

    # every level in one plot, then the depth map
    assert [t["caption"] for t in packet.thumbnails] == ["C1s Scan", "C1s Scan depth map"]
    assert all(t["replace"] for t in packet.thumbnails)
    assert packet.samples == [] and packet.children == []


def test_single_level_region_has_no_depth_profile(tmp_path, offline_client):
    path = opaque(tmp_path, region_bytes(title="XPS Survey", be_hi=1350.0, n=1361, step=1.0,
                                         levels=(0.0,), pass_energy=200.0, dwell=0.01,
                                         sweeps=2, gun=False))
    packet = parse(path, "dsid_single", file_name="XPS Survey.VGD")
    md = packet.scientific_metadata
    assert md["total_spectra"] == 1
    assert md["spectra_summary"] == ["XPS Survey (1x, pass energy 200 eV, sweeps 2)"]
    spec = md["spectra"][0]
    assert spec["region"] == "XPS Survey"
    assert spec["num_points"] == 1361
    assert "chemical_symbol" not in spec and "cumulative_etch_time_s" not in spec
    assert "events" not in md and "depth_profile" not in md
    assert "cumulative_etch_times_s" not in md["regions"]["XPS Survey.VGD"]
    assert "depth profile" not in packet.keywords
    assert [t["caption"] for t in packet.thumbnails] == ["XPS Survey"]


def test_missing_photon_energy_is_assumed_and_flagged(tmp_path, offline_client):
    path = opaque(tmp_path, region_bytes(hv=None))
    md = parse(path, "dsid_hv", file_name="C1s Scan.VGD").scientific_metadata
    assert md["photon_energy_eV"] == 1486.6
    assert md["photon_energy_assumed"] is True
    assert md["regions"]["C1s Scan.VGD"]["photon_energy_assumed"] is True
    assert md["spectra"][0]["binding_energy_range_eV"][0] == pytest.approx(298.0)


def test_timestamp_falls_back_to_the_creation_time(tmp_path, offline_client):
    bare = restreamed(region_bytes(), acquisition=property_set({1: struct.pack("<Ih", 2, 1200)}))
    packet = parse(opaque(tmp_path, bare), "dsid_ts", file_name="C1s Scan.VGD")
    assert packet.dataset_fields["timestamp"] == CREATED.isoformat()
    md = packet.scientific_metadata
    assert "pass_energy_eV" not in md["spectra"][0]
    assert "instrument_model" not in md
    assert md["spectra_summary"] == ["C 1s (3x)"]


# ----------------------------------------------- several files, one dataset
class Record:
    """The scientific metadata and timestamp of a dataset record, updated the way the push does it.

    push_packet() sends the packet's metadata with overwrite=False, a PATCH that merges
    into what the record holds: a key of the packet replaces the record's, a key the
    packet lacks stays as it was. The timestamp of the packet replaces the record's.
    """

    def __init__(self):
        self.metadata: dict = {}
        self.timestamp: str | None = None

    def ingest(self, path: str, file_name: str, cls=None) -> dict:
        existing = {"unique_id": TEST_DSID, "timestamp": self.timestamp,
                    "scientific_metadata": json.loads(json.dumps(self.metadata))}
        set_client(SimpleNamespace(datasets=FakeDatasets(existing if self.metadata else None)))
        packet = parse(path, TEST_DSID, file_name=file_name)
        if cls is not None:
            assert packet.ingestion_class == cls.__name__
        self.metadata.update(json.loads(json.dumps(packet.scientific_metadata)))
        self.timestamp = packet.dataset_fields["timestamp"]
        return packet.scientific_metadata


def test_region_files_of_one_sample_can_share_a_dataset(tmp_path):
    record = Record()
    o1s = {"title": "O1s Scan", "be_hi": 540.0, "n": 200, "peak_be": 530.2, "sweeps": 10}
    try:
        first = record.ingest(opaque(tmp_path, region_bytes(), "a"), "C1s Scan.VGD")
        assert first["source_file"] == "C1s Scan.VGD"
        assert "events" in first and "depth_profile" in first

        # the dataset record now holds the C 1s metadata; a sibling region file arrives
        merged = record.ingest(opaque(tmp_path, region_bytes(**o1s), "b"), "O1s Scan.VGD")
        assert sorted(merged["regions"]) == ["C1s Scan.VGD", "O1s Scan.VGD"]
        assert merged["total_spectra"] == 6
        assert merged["spectra_summary"] == ["C 1s (3x, pass energy 50 eV, sweeps 5)",
                                             "O 1s (3x, pass energy 50 eV, sweeps 10)"]
        assert [(s["region"], s["etch_level"]) for s in merged["spectra"]] == [
            ("C 1s", 0), ("C 1s", 1), ("C 1s", 2), ("O 1s", 0), ("O 1s", 1), ("O 1s", 2)]
        assert len(merged["events"]) == 2  # the etch cycles are shared, not repeated per region
        assert merged["depth_profile"]["levels"] == 3
        # the record no longer names the first file alone
        assert merged["source_file"] == ["C1s Scan.VGD", "O1s Scan.VGD"]
        assert record.metadata["source_file"] == ["C1s Scan.VGD", "O1s Scan.VGD"]

        # re-ingesting a region file that changed replaces its own block and the summary
        grown = opaque(tmp_path, region_bytes(levels=(0.0, 30.3, 60.6, 90.9)), "c")
        again = record.ingest(grown, "C1s Scan.VGD")
        assert sorted(again["regions"]) == ["C1s Scan.VGD", "O1s Scan.VGD"]
        assert again["regions"]["C1s Scan.VGD"]["num_levels"] == 4
        assert again["total_spectra"] == 7
        # the sibling is still at three levels, so there is no common list of cycles yet.
        # The keys are sent empty, because a key left out of the packet would keep the
        # three-level profile and its two events on the record.
        assert again["events"] == [] and again["depth_profile"] == {}
        assert record.metadata["events"] == [] and record.metadata["depth_profile"] == {}
        assert record.metadata["total_spectra"] == 7

        grown = opaque(tmp_path, region_bytes(levels=(0.0, 30.3, 60.6, 90.9), **o1s), "d")
        both = record.ingest(grown, "O1s Scan.VGD")
        assert both["total_spectra"] == 8
        assert both["depth_profile"]["cumulative_etch_times_s"] == [0.0, 30.3, 60.6, 90.9]
        assert len(both["events"]) == 3
        assert len(record.metadata["events"]) == 3
        assert record.metadata["depth_profile"]["levels"] == 4

        # a file re-ingested without its etch times takes the etch events off the record
        untimed = restreamed(region_bytes(levels=(0.0, 30.3, 60.6, 90.9)), VGSpaceAxes=space_axes(
            300, HV - 298.0, 0.1, [0.0, 30.3, 60.6, 90.9], level_kind=ANGLE))
        record.ingest(opaque(tmp_path, untimed, "e"), "C1s Scan.VGD")
        assert record.metadata["events"] == [] and record.metadata["depth_profile"] == {}
        assert "cumulative_etch_times_s" not in record.metadata["regions"]["C1s Scan.VGD"]
        assert "cumulative_etch_times_s" in record.metadata["regions"]["O1s Scan.VGD"]
        spectra = record.metadata["spectra"]
        assert [("cumulative_etch_time_s" in s) for s in spectra] == [False] * 4 + [True] * 4
    finally:
        set_client(None)


def test_a_shared_dataset_starts_with_its_earliest_region_file(tmp_path):
    # the survey is measured first and the regions after it; the files arrive in any order
    def region_at(minutes: int, title: str) -> bytes:
        return region_bytes(title=title, acquired=ACQUIRED + timedelta(minutes=minutes))

    record = Record()
    try:
        record.ingest(opaque(tmp_path, region_at(7, "C1s Scan"), "a"), "C1s Scan.VGD")
        assert record.timestamp == (ACQUIRED + timedelta(minutes=7)).isoformat()
        record.ingest(opaque(tmp_path, region_at(0, "XPS Survey"), "b"), "XPS Survey.VGD")
        assert record.timestamp == ACQUIRED.isoformat()
        # a later file ingested last does not move the start of the dataset
        md = record.ingest(opaque(tmp_path, region_at(3, "O1s Scan"), "c"), "O1s Scan.VGD")
        assert md["date_acquired"] == ACQUIRED.isoformat()
        assert record.timestamp == ACQUIRED.isoformat()
    finally:
        set_client(None)


def test_samples_that_share_a_dataset_keep_their_own_depth_profiles(tmp_path):
    # the same recipe on a second sample: its etch times differ by milliseconds, so
    # the two samples used to have no profile and no events at all
    other = {"sample": "film-8", "levels": (0.0, 30.301, 60.602)}
    record = Record()
    try:
        md = record.ingest(opaque(tmp_path, region_bytes(), "a"), "film-7 C1s Scan.VGD")
        assert md["depth_profile"]["levels"] == 3 and "depth_profiles" not in md

        md = record.ingest(opaque(tmp_path, region_bytes(**other), "b"), "film-8 C1s Scan.VGD")
        # the profile of the dataset is taken off the record and one per sample written
        assert md["depth_profile"] == {} and record.metadata["depth_profile"] == {}
        assert sorted(md["depth_profiles"]) == ["film-7", "film-8"]
        assert md["depth_profiles"]["film-7"]["cumulative_etch_times_s"] == [0.0, 30.3, 60.6]
        assert md["depth_profiles"]["film-8"]["cumulative_etch_times_s"] == [0.0, 30.301, 60.602]
        assert md["depth_profiles"]["film-8"]["total_etch_time_s"] == 60.602
        # the sample name the first file wrote gives way to the list of both
        assert md["sample_names"] == ["film-7", "film-8"] and md["sample_name"] is None
        assert [(e["sample_name"], e["cycle"], e["cumulative_etch_time_s"]) for e in md["events"]] == [
            ("film-7", 1, 30.3), ("film-7", 2, 60.6), ("film-8", 1, 30.301), ("film-8", 2, 60.602)]
        assert md["total_spectra"] == 6

        # a second region of the second sample joins the profile of that sample
        o1s = region_bytes(title="O1s Scan", be_hi=540.0, n=200, peak_be=530.2, **other)
        md = record.ingest(opaque(tmp_path, o1s, "c"), "film-8 O1s Scan.VGD")
        assert sorted(md["depth_profiles"]) == ["film-7", "film-8"]
        assert len(md["events"]) == 4

        # one sample whose region files disagree has no profile; the other keeps its own
        grown = region_bytes(levels=(0.0, 30.301, 60.602, 90.903), sample="film-8")
        md = record.ingest(opaque(tmp_path, grown, "d"), "film-8 C1s Scan.VGD")
        assert sorted(md["depth_profiles"]) == ["film-7"]
        assert [e["sample_name"] for e in md["events"]] == ["film-7", "film-7"]
    finally:
        set_client(None)


def test_a_sample_name_entered_on_the_record_outlasts_the_files(tmp_path):
    # a name no region file records was typed in by a person: neither one sample
    # nor two replace it, while the list of the samples in the files is kept beside it
    record = Record()
    record.metadata["sample_name"] = "wafer 12"
    try:
        md = record.ingest(opaque(tmp_path, region_bytes(), "a"), "film-7 C1s Scan.VGD")
        assert md["sample_name"] == "wafer 12" and "sample_names" not in md
        md = record.ingest(opaque(tmp_path, region_bytes(sample="film-8"), "b"), "film-8 C1s Scan.VGD")
        assert md["sample_name"] == "wafer 12" and md["sample_names"] == ["film-7", "film-8"]
    finally:
        set_client(None)


def test_spectra_summary_counts_by_region_and_settings(tmp_path):
    # as KratosXpsIngestor writes it: one line for the same region measured with the
    # same settings, however many files it came in, and a line of its own otherwise
    record = Record()
    try:
        record.ingest(opaque(tmp_path, region_bytes(), "a"), "C1s Scan.VGD")
        record.ingest(opaque(tmp_path, region_bytes(), "b"), "C1s Scan repeat.VGD")
        md = record.ingest(opaque(tmp_path, region_bytes(sweeps=20), "c"), "C1s Scan long.VGD")
        assert md["total_spectra"] == 9
        assert md["spectra_summary"] == ["C 1s (3x, pass energy 50 eV, sweeps 20)",
                                         "C 1s (6x, pass energy 50 eV, sweeps 5)"]
    finally:
        set_client(None)


def test_a_single_region_file_writes_no_empty_summary_keys(tmp_path):
    # empty events and depth_profile only ever replace values the record already holds
    record = Record()
    try:
        survey = region_bytes(title="XPS Survey", be_hi=1350.0, n=1361, step=1.0, levels=(0.0,), gun=False)
        for _ in range(2):  # the second time the record exists
            md = record.ingest(opaque(tmp_path, survey), "XPS Survey.VGD")
            assert "events" not in md and "depth_profile" not in md
            assert md["source_file"] == "XPS Survey.VGD"
        assert "events" not in record.metadata and "depth_profile" not in record.metadata
    finally:
        set_client(None)


def test_values_entered_on_the_record_are_kept(tmp_path):
    record = {
        "unique_id": TEST_DSID,
        "dataset_name": "Copper foil, C 1s",
        "scientific_metadata": {"sample_name": "wafer 12", "operator_note": "after anneal"},
    }
    set_client(SimpleNamespace(datasets=FakeDatasets(record)))
    try:
        packet = parse(opaque(tmp_path, region_bytes()), TEST_DSID, file_name="C1s Scan.VGD")
        assert packet.dataset_fields["dataset_name"] == "Copper foil, C 1s"
        md = packet.scientific_metadata
        assert md["sample_name"] == "wafer 12"
        assert md["operator_note"] == "after anneal"
        assert md["total_spectra"] == 3
    finally:
        set_client(None)


# -------------------------------------------------------------- instrument
def test_existing_instrument_is_kept(tmp_path):
    record = {
        "unique_id": TEST_DSID,
        "instrument": {"unique_id": "0tqx9999999999999999999999",
                       "instrument_name": "Some XPS", "instrument_id": None},
    }
    set_client(SimpleNamespace(datasets=FakeDatasets(record)))
    try:
        df = parse(opaque(tmp_path, region_bytes()), TEST_DSID, file_name="C1s Scan.VGD").dataset_fields
        assert df["instrument_mfid"] == "0tqx9999999999999999999999"
        assert df["instrument_name"] == "Some XPS"
    finally:
        set_client(None)


def test_instrument_constants_apply_once_filled_in(tmp_path, offline_client, monkeypatch):
    monkeypatch.setattr(thermo_xps_ingestor, "THERMO_XPS_INSTRUMENT_MFID", "0tqx8888888888888888888888")
    monkeypatch.setattr(thermo_xps_ingestor, "THERMO_XPS_INSTRUMENT_ID", "thermo_xps")
    monkeypatch.setattr(thermo_xps_ingestor, "THERMO_XPS_INSTRUMENT_NAME", "Thermo XPS")
    packet = parse(opaque(tmp_path, region_bytes()), "dsid_inst", file_name="C1s Scan.VGD")
    df = packet.dataset_fields
    assert df["instrument_mfid"] == "0tqx8888888888888888888888"
    assert df["instrument_id"] == "thermo_xps"
    assert df["instrument_name"] == "Thermo XPS"
    assert "Thermo XPS" in packet.keywords


def test_listed_in_capabilities():
    cap = next(c for c in capabilities() if c["name"] == "ThermoXpsIngestor")
    assert cap["file_extensions"] == [".vgd"]
    assert "Avantage" in cap["description"]
