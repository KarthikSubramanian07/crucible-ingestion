"""ThermoXpsArchiveIngestor (a .zip of a Thermo Avantage XPS folder), fully offline.

The region files inside the archives come from the compound-file writer of
test_thermo_xps_ingestor; no instrument data is needed.

    uv run pytest tests/test_thermo_xps_archive_ingestor.py
"""
from __future__ import annotations

import json
import lzma
import struct
import tracemalloc
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from test_thermo_xps_ingestor import (
    ACQUIRED,
    SETTING,
    FakeDatasets,
    Record,
    ingestor,
    opaque,
    region_bytes,
    snapshot_bytes,
)

from crucible_ingestion.client import set_client
from crucible_ingestion.data_ingestion import parse
from crucible_ingestion.ingestors import thermo_xps_archive_ingestor as archive_ingestor
from crucible_ingestion.ingestors.registry import (
    capabilities,
    find_supported_ingestor,
    ingestor_list,
)
from crucible_ingestion.ingestors.thermo_xps_archive_ingestor import (
    ThermoXpsArchiveIngestor,
    read_vgd_archive,
)
from crucible_ingestion.ingestors.thermo_xps_ingestor import VgdFormatError

ROOT = f"run/Experiment/{SETTING}"
O1S = {"title": "O1s Scan", "be_hi": 540.0, "n": 200, "peak_be": 530.2, "sweeps": 10}


@pytest.fixture
def offline_client():
    set_client(SimpleNamespace(datasets=FakeDatasets()))
    yield
    set_client(None)


@pytest.fixture
def quick_plots(monkeypatch):
    """Blank thumbnails, for the tests that are about something else."""
    blank = Image.new("RGB", (8, 8))
    monkeypatch.setattr(archive_ingestor, "plot_region", lambda region, caption: blank)
    monkeypatch.setattr(archive_ingestor, "plot_depth_map", lambda region, caption: blank)


def archive(tmp_path: Path, members: dict[str, bytes], name: str = "blob",
            compression: int = zipfile.ZIP_DEFLATED) -> str:
    """The members as a zip at a path with no name of its own, as the worker stages it."""
    path = tmp_path / name
    with zipfile.ZipFile(path, "w", compression) as zf, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a test of duplicate names writes one twice
        for member, data in members.items():
            zf.writestr(member, data)
    return str(path)


def sample_folder(sample: str, levels=(0.0, 30.3, 60.6), root: str = ROOT) -> dict[str, bytes]:
    """The members of one sample folder: two region files, the camera snapshot and what is not .vgd."""
    folder = f"{root}/{sample}" if root else sample
    return {
        f"{folder}/{sample}.vgd": snapshot_bytes(),
        f"{folder}/Depth Profile/C1s Scan.VGD": region_bytes(sample=sample, levels=levels),
        f"{folder}/Depth Profile/O1s Scan.VGD": region_bytes(sample=sample, levels=levels, **O1S),
        f"{folder}/Depth Profile/notes.txt": b"etched with Ar+\n",
        f"__MACOSX/{folder}/Depth Profile/._C1s Scan.VGD": b"\x00\x05\x16\x07",
    }


def sample_archive(tmp_path: Path, name: str = "blob", samples=("film-7",), extra=None) -> str:
    """A zipped Avantage experiment folder with the given samples."""
    members: dict[str, bytes] = {}
    for sample in samples:
        members.update(sample_folder(sample))
    members.update(extra or {})
    return archive(tmp_path, members, name)


def supported(path: str, file_name: str) -> bool:
    return ThermoXpsArchiveIngestor(file_to_upload=path, file_name=file_name,
                                    unique_id="x").is_file_supported()


def patch_directory(path: str, member: str, *, version: int | None = None, flags: int = 0,
                    name: bytes | None = None) -> None:
    """Change the entry of a member in the central directory of an archive, in place."""
    data = bytearray(Path(path).read_bytes())
    raw = member.encode()
    at = data.rfind(raw)  # the directory follows the members, so its copy of the name is the last
    entry = at - 46
    assert data[entry:entry + 4] == b"PK\x01\x02"
    if version is not None:
        struct.pack_into("<H", data, entry + 6, version)
    (held,) = struct.unpack_from("<H", data, entry + 8)
    struct.pack_into("<H", data, entry + 8, held | flags)
    if name is not None:
        assert len(name) == len(raw)
        data[at:at + len(raw)] = name
    Path(path).write_bytes(bytes(data))


def traced_peak(call) -> int:
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# ----------------------------------------------------------------- the packet
def test_archive_of_a_sample_folder_is_one_dataset(tmp_path, offline_client):
    path = sample_archive(tmp_path, extra={f"{ROOT}/film-7/Depth Profile/broken.vgd": region_bytes()[:2000]})
    ig, name = find_supported_ingestor(path, "x", file_name="film-7.zip")
    assert name == "ThermoXpsArchiveIngestor"
    assert isinstance(ig, ThermoXpsArchiveIngestor)

    packet = parse(path, "dsid_zip", file_name="film-7.zip")
    assert packet.ingestion_class == "ThermoXpsArchiveIngestor"
    assert packet.dataset_fields["measurement"] == "XPS"
    assert packet.dataset_fields["data_format"] == "zip"
    assert packet.dataset_fields["timestamp"] == ACQUIRED.isoformat()
    assert {"XPS", "Thermo Avantage", "K-Alpha+", "depth profile"} <= set(packet.keywords)
    md = packet.scientific_metadata
    json.dumps(md)
    assert md["source_file"] == "film-7.zip"
    assert md["sample_name"] == "film-7" and "sample_names" not in md
    assert md["vendor"] == "Thermo Scientific" and md["instrument_model"] == "K-Alpha+"
    assert sorted(md["regions"]) == ["film-7/Depth Profile/C1s Scan.VGD",
                                     "film-7/Depth Profile/O1s Scan.VGD"]
    assert md["total_spectra"] == 6
    assert md["spectra_summary"] == ["C 1s (3x, pass energy 50 eV, sweeps 5)",
                                     "O 1s (3x, pass energy 50 eV, sweeps 10)"]
    assert {s["source_file"] for s in md["spectra"]} == set(md["regions"])
    # one sample: the same flat keys a dataset of single region files has
    assert len(md["events"]) == 2 and "sample_name" not in md["events"][0]
    assert md["depth_profile"]["cumulative_etch_times_s"] == [0.0, 30.3, 60.6]
    assert "depth_profiles" not in md
    skipped = {s["file"].rsplit("/", 1)[-1]: s["reason"] for s in md["skipped_files"]}
    assert skipped["film-7.vgd"] == "camera snapshot or map, not a spectrum"
    assert skipped["broken.vgd"].startswith("not readable")
    assert len(skipped) == 2  # the resource fork and the notes are not .vgd members at all
    assert [t["caption"] for t in packet.thumbnails] == [
        "film-7/C1s Scan", "film-7/O1s Scan", "film-7/C1s Scan depth map", "film-7/O1s Scan depth map"]
    assert all(t["replace"] for t in packet.thumbnails)


def test_two_samples_have_their_own_depth_profiles(tmp_path, offline_client, quick_plots):
    # the same recipe on both samples: the etch times of the second differ by milliseconds
    members = {**sample_folder("film-7"), **sample_folder("film-8", levels=(0.0, 30.301, 60.602))}
    md = parse(archive(tmp_path, members), "dsid_zip2", file_name="run.zip").scientific_metadata
    assert sorted(md["regions"]) == [
        "film-7/Depth Profile/C1s Scan.VGD", "film-7/Depth Profile/O1s Scan.VGD",
        "film-8/Depth Profile/C1s Scan.VGD", "film-8/Depth Profile/O1s Scan.VGD"]
    assert md["sample_names"] == ["film-7", "film-8"] and "sample_name" not in md
    assert md["regions"]["film-8/Depth Profile/C1s Scan.VGD"]["sample_name"] == "film-8"
    assert md["total_spectra"] == 12
    # counted over the samples, as KratosXpsIngestor counts a region measured several times
    assert md["spectra_summary"] == ["C 1s (6x, pass energy 50 eV, sweeps 5)",
                                     "O 1s (6x, pass energy 50 eV, sweeps 10)"]
    assert "depth_profile" not in md
    assert md["depth_profiles"]["film-7"]["cumulative_etch_times_s"] == [0.0, 30.3, 60.6]
    assert md["depth_profiles"]["film-8"]["cumulative_etch_times_s"] == [0.0, 30.301, 60.602]
    assert [(e["sample_name"], e["cycle"], e["cumulative_etch_time_s"]) for e in md["events"]] == [
        ("film-7", 1, 30.3), ("film-7", 2, 60.6), ("film-8", 1, 30.301), ("film-8", 2, 60.602)]
    assert [s["cumulative_etch_time_s"] for s in md["spectra"]
            if s["source_file"] == "film-8/Depth Profile/C1s Scan.VGD"] == [0.0, 30.301, 60.602]


# ------------------------------------------------------------------- the keys
def test_keys_start_at_the_sample_folder_whatever_was_zipped(tmp_path):
    region = region_bytes()
    expected = ["film-7/Depth Profile/C1s Scan.VGD"]
    names = [
        f"{ROOT}/film-7/Depth Profile/C1s Scan.VGD",               # the experiment folder
        "film-7/Depth Profile/C1s Scan.VGD",                       # the sample folder
        "Depth Profile/C1s Scan.VGD",                              # what is in the sample folder
        "export/Depth Profile/C1s Scan.VGD",                       # a folder named after nothing
        "C:\\data\\run\\film-7\\Depth Profile\\C1s Scan.VGD",      # a drive and backslashes
        "/abs/./film-7//Depth Profile/C1s Scan.VGD",               # a root, '.' and an empty step
    ]
    for n, name in enumerate(names):
        regions, skipped = read_vgd_archive(archive(tmp_path, {name: region}, f"blob{n}"))
        assert [key for key, _ in regions] == expected, name
        assert regions[0][1].sample_name == "film-7" and regions[0][1].source_file == expected[0]
        assert skipped == []

    # a file that records no sample belongs to the folder above its profile folder
    unnamed = region_bytes(acquisition={16: struct.pack("<II", 31, 1) + b"\x00\x00\x00\x00"})
    regions, _ = read_vgd_archive(archive(tmp_path, {"run/wafer 3/Depth Profile/C1s Scan.VGD": unnamed}))
    assert [(key, r.sample_name) for key, r in regions] == [("wafer 3/Depth Profile/C1s Scan.VGD", "wafer 3")]
    regions, _ = read_vgd_archive(archive(tmp_path, {"C1s Scan.VGD": unnamed}))
    assert [(key, r.sample_name) for key, r in regions] == [("C1s Scan.VGD", None)]


def test_two_folders_of_one_sample_are_told_apart(tmp_path, offline_client, quick_plots):
    # the sample measured under two x-ray settings, and one member written twice
    members = {
        "run/Experiment/X-Ray001 400um/film-7/Depth Profile/C1s Scan.VGD": region_bytes(),
        "run/Experiment/X-Ray002 200um/film-7/Depth Profile/C1s Scan.VGD": region_bytes(levels=(0.0, 45.0)),
    }
    path = tmp_path / "blob"
    with zipfile.ZipFile(path, "w") as zf, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for member, data in members.items():
            zf.writestr(member, data)
        zf.writestr("run/Experiment/X-Ray001 400um/film-7/Depth Profile/C1s Scan.VGD", region_bytes(**O1S))
    md = parse(str(path), "dsid_twice", file_name="run.zip").scientific_metadata
    assert sorted(md["regions"]) == ["film-7 (2)/Depth Profile/C1s Scan.VGD",
                                     "film-7/Depth Profile/C1s Scan.VGD"]
    assert md["regions"]["film-7/Depth Profile/C1s Scan.VGD"]["num_levels"] == 3
    assert md["regions"]["film-7 (2)/Depth Profile/C1s Scan.VGD"]["num_levels"] == 2
    assert md["sample_names"] == ["film-7", "film-7 (2)"]
    assert sorted(md["depth_profiles"]) == ["film-7", "film-7 (2)"]
    assert md["total_spectra"] == 5
    assert md["skipped_files"] == [{
        "file": "run/Experiment/X-Ray001 400um/film-7/Depth Profile/C1s Scan.VGD",
        "reason": "duplicate member name"}]


def test_member_names_that_cannot_be_keys_are_listed(tmp_path, offline_client, quick_plots):
    region = region_bytes()
    members = {
        "film-7/Depth Profile/C1s Scan.VGD": region,
        "film-7/../../etc/C1s Scan.VGD": region,
        "film-7/Depth\nProfile\x07/O1s Scan.VGD": region,
        "film-7/" + "d" * 600 + "/N1s Scan.VGD": region,
    }
    packet = parse(archive(tmp_path, members), "dsid_names", file_name="run.zip")
    md = packet.scientific_metadata
    assert list(md["regions"]) == ["film-7/Depth Profile/C1s Scan.VGD"]
    assert sorted(s["reason"] for s in md["skipped_files"]) == [
        "name over 512 characters", "name with '..' in it", "name with control characters"]
    body = json.dumps(packet.to_dict()["scientific_metadata"])
    assert "\\n" not in body and "\\u0007" not in body
    assert all(len(s["file"]) <= archive_ingestor.MAX_CAPTION_CHARS for s in md["skipped_files"])
    assert len(body) < 8000

    # no key has a drive, a root, '..' or a control character in it
    for key in md["regions"]:
        assert not key.startswith("/") and ":" not in key and ".." not in key.split("/")


# ------------------------------------------------------- members left out
def test_damaged_and_unreadable_members_are_skipped_not_fatal(tmp_path):
    good = region_bytes()
    path = archive(tmp_path, {
        "film-7/Depth Profile/C1s Scan.VGD": good,
        "film-7/Depth Profile/N1s Scan.VGD": good,
        "film-7/Depth Profile/O1s Scan.VGD": region_bytes(**O1S),
        "film-7/Depth Profile/Si2p Scan.VGD": good[:2000],
    })
    # the deflate stream of one member is damaged and another asks for a password
    data = bytearray(Path(path).read_bytes())
    at = data.find(b"film-7/Depth Profile/N1s Scan.VGD") + len("film-7/Depth Profile/N1s Scan.VGD")
    data[at + 40:at + 60] = b"\xff" * 20
    Path(path).write_bytes(bytes(data))
    patch_directory(path, "film-7/Depth Profile/O1s Scan.VGD", flags=0x1)

    regions, skipped = read_vgd_archive(path)
    assert [key for key, _ in regions] == ["film-7/Depth Profile/C1s Scan.VGD"]
    reasons = {s["file"].rsplit("/", 1)[-1]: s["reason"] for s in skipped}
    assert sorted(reasons) == ["N1s Scan.VGD", "O1s Scan.VGD", "Si2p Scan.VGD"]
    assert all(reason.startswith("not readable") for reason in reasons.values())
    assert "password" in reasons["O1s Scan.VGD"]
    assert supported(path, "film-7.zip")


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA], ids=["bzip2", "lzma"])
def test_members_not_deflated_are_listed_and_never_decompressed(tmp_path, method):
    # zipfile gives one read of such a member no size limit: a kilobyte of bzip2 can hold gigabytes
    path = tmp_path / "blob"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("film-7/Depth Profile/C1s Scan.VGD", region_bytes())
        zf.writestr("film-7/Depth Profile/O1s Scan.VGD", b"\x00" * (8 * 1024 * 1024), compress_type=method)
    peak = traced_peak(lambda: read_vgd_archive(path))
    regions, skipped = read_vgd_archive(path)
    assert [key for key, _ in regions] == ["film-7/Depth Profile/C1s Scan.VGD"]
    assert skipped == [{"file": "film-7/Depth Profile/O1s Scan.VGD",
                        "reason": "compressed with a method other than deflate"}]
    assert peak < 1024 * 1024


def test_whatever_an_archive_raises_it_is_not_supported(tmp_path, monkeypatch):
    # a version of the format zipfile does not read: it refuses the whole archive
    newer = sample_archive(tmp_path, "newer")
    patch_directory(newer, f"{ROOT}/film-7/Depth Profile/C1s Scan.VGD", version=255)
    with pytest.raises(VgdFormatError, match="not a readable zip archive"):
        read_vgd_archive(newer)
    assert not supported(newer, "film-7.zip")

    # a name flagged as UTF-8 that is not
    name = "film-7/Depth Profile/C1s Scan.VGD"
    garbled = archive(tmp_path, {name: region_bytes()}, "garbled")
    patch_directory(garbled, name, flags=0x800, name=b"\xff\xfe" + name.encode()[2:])
    with pytest.raises(VgdFormatError, match="not a readable zip archive"):
        read_vgd_archive(garbled)
    assert not supported(garbled, "film-7.zip")

    # cut anywhere, and with its tail overwritten
    whole = Path(sample_archive(tmp_path, "whole")).read_bytes()
    for n, data in enumerate([whole[:100], whole[:len(whole) // 2], whole[:-5], whole[:-60] + b"\xff" * 60]):
        assert not supported(opaque(tmp_path, data, f"cut{n}"), "film-7.zip")

    # anything else that reading could raise
    good = sample_archive(tmp_path, "good")
    for error in (lzma.LZMAError("damaged"), KeyError("member"), RecursionError(), MemoryError(),
                  UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")):
        def fail(path, error=error):
            raise error
        monkeypatch.setattr(archive_ingestor, "read_vgd_archive", fail)
        assert not supported(good, "film-7.zip")


def test_reading_stops_after_many_unreadable_members_in_a_row(tmp_path, monkeypatch):
    broken = region_bytes()[:2000]
    parsed = []
    parse_vgd = archive_ingestor.parse_vgd
    monkeypatch.setattr(archive_ingestor, "parse_vgd",
                        lambda data, name: parsed.append(name) or parse_vgd(data, name))

    members = {f"film-7/Depth Profile/A{n:03d} Scan.VGD": broken for n in range(200)}
    members["film-7/Depth Profile/Z Scan.VGD"] = region_bytes()
    hopeless = archive(tmp_path, members, "hopeless")
    with pytest.raises(VgdFormatError, match="25 .vgd members in a row are not readable"):
        read_vgd_archive(hopeless)
    assert len(parsed) == archive_ingestor.MAX_UNREADABLE_RUN
    assert not supported(hopeless, "film-7.zip")

    # fewer than that between readable members is an archive with some damage
    members = {f"film-7/Depth Profile/A{n:03d} Scan.VGD": broken for n in range(10)}
    members["film-7/Depth Profile/M Scan.VGD"] = region_bytes()
    members.update({f"film-7/Depth Profile/N{n:03d} Scan.VGD": broken for n in range(20)})
    regions, skipped = read_vgd_archive(archive(tmp_path, members, "some"))
    assert [key for key, _ in regions] == ["film-7/Depth Profile/M Scan.VGD"]
    assert len(skipped) == 30


# ------------------------------------------------------------------- limits
def test_directory_is_checked_before_it_is_loaded(tmp_path, monkeypatch):
    crowded = tmp_path / "crowded"
    with zipfile.ZipFile(crowded, "w") as zf:
        for n in range(archive_ingestor.MAX_ARCHIVE_ENTRIES + 1):
            zf.writestr(f"film-7/Depth Profile/{n}.vgd", b"")

    path = sample_archive(tmp_path)

    def loaded(*args, **kwargs):
        raise AssertionError("the directory was loaded")

    with monkeypatch.context() as patched:
        patched.setattr(archive_ingestor.zipfile, "ZipFile", loaded)
        with pytest.raises(VgdFormatError, match="declares 5001 entries"):
            read_vgd_archive(crowded)
        # a directory that is large for the entries it declares
        patched.setattr(archive_ingestor, "MAX_ARCHIVE_DIRECTORY_BYTES", 100)
        with pytest.raises(VgdFormatError, match="declares a directory of"):
            read_vgd_archive(path)
    assert not supported(str(crowded), "film-7.zip")
    assert traced_peak(lambda: supported(str(crowded), "film-7.zip")) < 512 * 1024

    # an end record that declares fewer entries than the directory holds
    lying = bytearray(Path(sample_archive(tmp_path, "lying")).read_bytes())
    end = lying.rfind(b"PK\x05\x06")
    struct.pack_into("<2H", lying, end + 8, 1, 1)
    monkeypatch.setattr(archive_ingestor, "MAX_ARCHIVE_ENTRIES", 3)
    with pytest.raises(VgdFormatError, match="archive has 5 entries, over the limit of 3"):
        read_vgd_archive(opaque(tmp_path, bytes(lying), "lying"))


def test_zip64_end_record_counts(tmp_path):
    data = bytearray(Path(sample_archive(tmp_path)).read_bytes())
    end = data.rfind(b"PK\x05\x06")
    # the short end record says 'see the zip64 record', which declares the entries
    zip64 = struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, 70_000, 70_000,
                        struct.unpack_from("<L", data, end + 12)[0], struct.unpack_from("<L", data, end + 16)[0])
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 0, end, 1)
    struct.pack_into("<2H", data, end + 8, 0xFFFF, 0xFFFF)
    crafted = bytes(data[:end]) + zip64 + locator + bytes(data[end:])
    with pytest.raises(VgdFormatError, match="declares 70000 entries"):
        read_vgd_archive(opaque(tmp_path, crafted, "zip64"))


def test_the_archive_is_opened_once(tmp_path, offline_client, quick_plots, monkeypatch):
    path = sample_archive(tmp_path)
    opened = []
    real = zipfile.ZipFile
    monkeypatch.setattr(archive_ingestor.zipfile, "ZipFile",
                        lambda *args, **kwargs: opened.append(args) or real(*args, **kwargs))
    packet = parse(path, "dsid_once", file_name="film-7.zip")
    assert packet.ingestion_class == "ThermoXpsArchiveIngestor"
    assert len(opened) == 1


def test_archive_limits(tmp_path, monkeypatch):
    path = sample_archive(tmp_path)
    c1s, o1s = "film-7/Depth Profile/C1s Scan.VGD", "film-7/Depth Profile/O1s Scan.VGD"
    with monkeypatch.context() as patched:
        patched.setattr(archive_ingestor, "MAX_ARCHIVE_VGD_FILES", 2)
        with pytest.raises(VgdFormatError, match="over 2 .vgd files"):
            read_vgd_archive(path)
    with monkeypatch.context() as patched:
        # room for the first region file only: the budget runs out before the second
        patched.setattr(archive_ingestor, "MAX_ARCHIVE_BYTES", len(region_bytes()) + 100)
        regions, skipped = read_vgd_archive(path)
        assert [key for key, _ in regions] == [c1s]
        assert [s["reason"] for s in skipped] == ["over the size limit"] * 2
    with monkeypatch.context() as patched:
        patched.setattr(archive_ingestor, "MAX_ARCHIVE_SPECTRA", 4)
        regions, skipped = read_vgd_archive(path)
        assert [key for key, _ in regions] == [c1s]
        assert {"file": f"{ROOT}/{o1s}", "reason": "over the limit of spectra per archive"} in skipped
    with monkeypatch.context() as patched:
        # a member larger than a region file may be is not read at all
        patched.setattr(archive_ingestor, "MAX_FILE_BYTES", len(region_bytes(**O1S)) + 1)
        regions, skipped = read_vgd_archive(path)
        assert [key for key, _ in regions] == [o1s]
        assert {s["reason"] for s in skipped} == {"over the size limit"}
    with monkeypatch.context() as patched:
        # the list of members left out is bounded as well
        patched.setattr(archive_ingestor, "MAX_SKIPPED_LISTED", 1)
        _, skipped = read_vgd_archive(sample_archive(tmp_path, "three", samples=("film-7", "film-8", "film-9")))
        assert len(skipped) == 2 and skipped[-1] == {"file": "2 more", "reason": "not listed"}


# ---------------------------------------------------------------- detection
def test_archive_detection(tmp_path):
    good = sample_archive(tmp_path)
    assert supported(good, "film-7.zip")
    assert supported(good, "FILM-7.ZIP")
    assert not supported(good, "film-7.tar")
    assert not ingestor(good, "film-7.zip").is_file_supported()  # the region ingestor wants .vgd

    assert not supported(archive(tmp_path, {"folder/readme.txt": b"no spectra here"}, "plain"), "plain.zip")
    assert not supported(archive(tmp_path, {"film-7/film-7.vgd": snapshot_bytes()}, "snap"), "snap.zip")
    assert not supported(opaque(tmp_path, b"PK\x03\x04 not really a zip", "junk"), "junk.zip")
    assert not supported(opaque(tmp_path, region_bytes(), "vgd"), "region.zip")
    assert not supported(str(tmp_path / "missing"), "gone.zip")


def test_registered_before_the_general_zip_ingestors():
    names = [cls.__name__ for cls in ingestor_list]
    assert names.index("ThermoXpsArchiveIngestor") < names.index("InSituPlIngestor")
    cap = next(c for c in capabilities() if c["name"] == "ThermoXpsArchiveIngestor")
    assert cap["file_extensions"] == [".zip"]
    assert "Avantage" in cap["description"]


# ------------------------------------------------- ingesting an archive again
def test_an_archive_ingested_again_replaces_every_block(tmp_path, quick_plots):
    record = Record()
    try:
        first = record.ingest(sample_archive(tmp_path, "one"), "film-7.zip", ThermoXpsArchiveIngestor)
        assert first["total_spectra"] == 6 and len(first["skipped_files"]) == 1
        assert first["source_file"] == "film-7.zip"

        # the archive is zipped again without its O 1s file and its snapshot, and
        # with a C 1s file that has grown by a level
        grown = archive(tmp_path, {
            f"{ROOT}/film-7/Depth Profile/C1s Scan.VGD": region_bytes(levels=(0.0, 30.3, 60.6, 90.9))}, "two")
        again = record.ingest(grown, "film-7.zip", ThermoXpsArchiveIngestor)
        assert list(again["regions"]) == ["film-7/Depth Profile/C1s Scan.VGD"]
        assert list(record.metadata["regions"]) == ["film-7/Depth Profile/C1s Scan.VGD"]
        # the spectra of the file that is gone are not counted a second time
        assert record.metadata["total_spectra"] == 4
        assert record.metadata["spectra_summary"] == ["C 1s (4x, pass energy 50 eV, sweeps 5)"]
        assert len(record.metadata["events"]) == 3
        assert record.metadata["depth_profile"]["levels"] == 4
        assert record.metadata["skipped_files"] == []
        assert record.metadata["source_file"] == "film-7.zip"

        # a second sample joins: the flat profile is taken off the record
        both = archive(tmp_path, {**sample_folder("film-7"),
                                  **sample_folder("film-8", levels=(0.0, 30.301, 60.602))}, "three")
        record.ingest(both, "film-7.zip", ThermoXpsArchiveIngestor)
        assert record.metadata["depth_profile"] == {}
        assert sorted(record.metadata["depth_profiles"]) == ["film-7", "film-8"]
        assert record.metadata["total_spectra"] == 12
        assert record.timestamp == ACQUIRED.isoformat()
        # the one sample name gives way to the list of both
        assert record.metadata["sample_name"] is None
        assert record.metadata["sample_names"] == ["film-7", "film-8"]

        # and the second sample leaves again: so do its name, profile and events
        record.ingest(archive(tmp_path, sample_folder("film-7"), "four"), "film-7.zip",
                      ThermoXpsArchiveIngestor)
        assert record.metadata["sample_name"] == "film-7"
        assert record.metadata["sample_names"] == []
        assert record.metadata["depth_profiles"] == {}
        assert record.metadata["depth_profile"]["levels"] == 3
        assert {key.split("/")[0] for key in record.metadata["regions"]} == {"film-7"}
        assert all("sample_name" not in event for event in record.metadata["events"])
    finally:
        set_client(None)


# --------------------------------------------------------------- thumbnails
def test_thumbnails_are_spread_over_the_samples(tmp_path, offline_client, monkeypatch):
    titles = []

    def plot(region, caption):
        titles.append(caption)
        return Image.new("RGB", (8, 8))

    monkeypatch.setattr(archive_ingestor, "plot_region", plot)
    monkeypatch.setattr(archive_ingestor, "plot_depth_map", plot)
    monkeypatch.setattr(archive_ingestor, "MAX_THUMBNAILS", 6)
    long_sample = "film-" + "9" * 300
    path = sample_archive(tmp_path, samples=("film-7", "film-8", long_sample, "wafer"))
    packet = parse(path, "dsid_thumbs", file_name="run.zip")
    captions = [t["caption"] for t in packet.thumbnails]
    # one of every sample before any sample has a second; 16 plots were possible
    assert len(captions) == 6 and len(set(captions)) == 6
    assert captions[0] == "film-7/C1s Scan" and captions[1] == "film-8/C1s Scan"
    assert captions[3] == "wafer/C1s Scan" and captions[4] == "film-7/O1s Scan"
    # a long sample name is shortened in the caption and more in the title of the plot
    assert captions[2].startswith("film-999") and captions[2].endswith("/C1s Scan")
    assert len(captions[2]) <= archive_ingestor.MAX_CAPTION_CHARS
    assert max(len(title) for title in titles) <= archive_ingestor.MAX_PLOT_TITLE_CHARS


def test_real_plots_of_an_archive(tmp_path, offline_client):
    packet = parse(sample_archive(tmp_path, samples=("film-7", "film-8")), "dsid_plots", file_name="run.zip")
    assert [t["caption"] for t in packet.thumbnails] == [
        "film-7/C1s Scan", "film-8/C1s Scan", "film-7/O1s Scan", "film-8/O1s Scan",
        "film-7/C1s Scan depth map", "film-8/C1s Scan depth map",
        "film-7/O1s Scan depth map", "film-8/O1s Scan depth map"]
    assert all(len(t["thumbnail"]) > 1000 for t in packet.thumbnails)
