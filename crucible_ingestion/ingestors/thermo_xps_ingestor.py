"""Thermo Scientific Avantage XPS region files (.vgd).

Avantage, the software of the Thermo K-Alpha, Nexsa and ESCALAB instruments, saves
an experiment as a folder tree with one Microsoft compound file per acquisition:

    <experiment>/Experiment/<x-ray setting>/<sample>/<sample>.vgd      camera snapshot
    <experiment>/Experiment/<x-ray setting>/<sample>/Depth Profile/
        XPS Survey.VGD   C1s Scan.VGD   O1s Scan.VGD   ...            one file per region

One region file holds one energy region at every etch level of a depth profile (a
single level when nothing was etched). The streams read here, all directly under
the root of the compound file:

    VGData       counts, little-endian float64, one block of num_points per level
    VGDataAxes   int32 values: a version, the number of data axes, then per axis its
                 first index, its last index, its number and a zero. The first axis
                 runs over the points of a spectrum; a second one, when there is
                 one, over the levels
    VGSpaceAxes  a version (uint32), the number of axes (int32), then one record per
                 axis: three length-prefixed UTF-16 strings (label, a second label,
                 unit), the point count (int32), start and step (float64), a flag
                 byte (0: one float64 per point follows), and the kind of axis
                 (int32). The first axis of a region file is kinetic energy (kind 1);
                 a depth profile adds the cumulative etch time in seconds per level
                 (kind 8) and the level index (kind 6)
    \\x05SummaryInformation           region title, experiment name, creation time
    \\x05Q5nw4m3lIjudbfwyAayojlptCa   Avantage acquisition properties (ACQ_* ids below)

Counts are raw totals over all sweeps. The energy axis is kinetic energy, so
binding energy = photon energy - kinetic energy. The analyser work function the
file records (4.2 eV in every file seen) is kept as metadata (work_function) and is
not subtracted, because the stored kinetic energies already allow for it: photon
energy minus kinetic energy alone puts the C 1s line of the files seen at 284.7 to
285.7 eV, and taking another 4.2 eV off would move every peak by that much.
KratosXpsIngestor converts its kinetic energies the same way.

A sample-level .vgd can instead be a camera snapshot (a 1280 x 960 image stored in
the same streams). Its axes are X and Y (kinds 3 and 4, in micrometres); a file whose
first axis is spatial is refused as an image, never read as a spectrum.

ThermoXpsIngestor takes one region file. ThermoXpsArchiveIngestor, in
thermo_xps_archive_ingestor, takes a .zip of a sample or experiment folder.

The layout was read off the files of one K-Alpha+ (Avantage v5.988): region files
of depth profiles and one snapshot. A file with a single data axis is read as one
spectrum by extending that layout; no such file was at hand to check it against.
Levels whose axis is not the etch-time kind are still read as spectra, but no etch
time, etch event or depth profile is written for them: nothing is stated that the
file does not.

The compound-file reader below is deliberately small and defensive: only the
standard library and numpy. A file over MAX_FILE_BYTES is refused. Below that, the
time and memory spent on a file grow in proportion to its size: the allocation
tables are arrays of four bytes per entry built from distinct sectors of the file,
a sector chain is followed for as many sectors as its stream needs and never
through a sector twice, only the streams directly under the root are listed
(storages are not entered), and the directory, the property sets, the axis stream
and the number of points and levels are capped. Text values are capped at
MAX_TEXT_CHARS, so the metadata of a file is at most MAX_LEVELS spectrum entries of
bounded size. Any damage is reported as VgdFormatError. The thumbnails are capped
on their own terms: a plot draws at most MAX_PLOT_LEVELS levels of at most
MAX_PLOT_POINTS points each, however long the spectra are.
"""
from __future__ import annotations

import itertools
import logging
import math
import os
import re
import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, ClassVar

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .crucible_ingestor import CrucibleDatasetIngestor

logger = logging.getLogger(__name__)

# No Crucible instrument record is known for a Thermo XPS yet. Fill these in once the
# instrument is registered; while the MFID is None the dataset's instrument is left
# unset and the model named in the file is recorded as scientific metadata only.
THERMO_XPS_INSTRUMENT_MFID: str | None = None
THERMO_XPS_INSTRUMENT_ID: str | None = None
THERMO_XPS_INSTRUMENT_NAME: str | None = None

# Excitation energy assumed (and flagged) when the file records none.
DEFAULT_PHOTON_ENERGY_EV = 1486.6

# Region files are 25 to 400 kB and a camera snapshot about 10 MB; the limit leaves
# room for MAX_POINTS values (16 MB).
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_DIR_ENTRIES = 10_000
# A VGData stream with more values than this is not a spectrum.
MAX_POINTS = 2_000_000
# Depth profiles have 10 to 35 levels. Every level adds a spectrum entry to the metadata.
MAX_LEVELS = 500
# Levels drawn in one thumbnail; the depth map shows all of them.
MAX_PLOT_LEVELS = 40
# Points drawn per line of a thumbnail. Region files have at most about 2,000; a
# longer spectrum is drawn as the lowest and highest count of each stretch, because
# the renderer needs hundreds of MB for a noisy line of 100,000 points.
MAX_PLOT_POINTS = 4_000
# The property sets of a region file are under 5 kB with fewer than 100 properties.
MAX_PROPERTY_BYTES = 1024 * 1024
MAX_PROPERTIES = 4_096
# Text values are under 110 characters. The longest is the recorded path, and Windows
# does not write a path over 260.
MAX_TEXT_CHARS = 260
# VGSpaceAxes is a few hundred bytes: three short records and one value per level.
MAX_AXES = 8
MAX_AXIS_TEXT_BYTES = 512
MAX_AXES_BYTES = 4_096 + 16 * MAX_LEVELS

CFB_MAGIC = bytes.fromhex("d0cf11e0a1b11ae1")
_FREESECT = 0xFFFFFFFF
_ENDOFCHAIN = 0xFFFFFFFE
_NOSTREAM = 0xFFFFFFFF
_STREAM, _ROOT = 2, 5
# name, name length, type, colour, left, right, child, (class id, state, times), start, size
_DIR_ENTRY = struct.Struct("<64sHBB3I36x3I")

SUMMARY_STREAM = "\x05SummaryInformation"
ACQUISITION_STREAM = "\x05Q5nw4m3lIjudbfwyAayojlptCa"

# Property ids of the summary stream.
SUM_TITLE, SUM_SUBJECT, SUM_CREATED = 2, 3, 12
# Property ids of the Avantage acquisition stream.
ACQ_INSTRUMENT = 6
ACQ_RECORDED_PATH = 16
ACQ_SOFTWARE_VERSION = 17
ACQ_PHOTON_ENERGY = 105
ACQ_ANODE_VOLTAGE = 106
ACQ_EMISSION_CURRENT = 107
ACQ_SPOT_SIZE = 108
ACQ_STARTED, ACQ_FINISHED = 303, 304
ACQ_DWELL_TIME = 305
ACQ_SWEEPS = 306
ACQ_PASS_ENERGY = 404
ACQ_WORK_FUNCTION = 406
ACQ_LENS_MODE = 411
ACQ_FLOOD_GUN_MODE = 605
ACQ_ION_ENERGY = 704
ACQ_ION_SPECIES, ACQ_ION_MODE = 708, 709

# Kinds of axis in VGSpaceAxes, as seen in files of Avantage v5.988.
AXIS_ENERGY = 1
AXIS_X, AXIS_Y = 3, 4
AXIS_LEVEL_INDEX = 6
AXIS_ETCH_TIME = 8
_LENGTH_UNITS = {"µm", "μm", "um", "nm", "mm"}

_FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=UTC)
# A date before this, or more than a day ahead of the clock, is damage and not a date.
_EARLIEST_DATE = datetime(1990, 1, 1, tzinfo=UTC)
PROFILE_FOLDERS = {"depth profile", "depthprofile", "profile", "snapshot", "snapshots"}
_TITLE_SUFFIX_RE = re.compile(r"\s*\b(scan|region|spectrum|snapshot)\b\s*$", re.IGNORECASE)
_CORE_LEVEL_RE = re.compile(r"^([A-Z][a-z]?)\s*([1-9][spdfgh](?:[1-9]/2)?)$")

# The key under 'depth_profiles' for the blocks of a dataset that name no sample.
UNNAMED_SAMPLE = "unnamed sample"

# Top-level metadata rebuilt from the per-file blocks whenever they change.
DERIVED_KEYS = ("source_file", "date_acquired", "total_spectra", "spectra_summary",
                "spectra", "events", "depth_profile", "depth_profiles",
                "sample_name", "sample_names")
# Written in place of a derived key the record holds and the rebuild no longer has.
# The push merges metadata into the record key by key, so a key that is only left
# out of the packet would stay on the record with its old value.
CLEARED_VALUES: dict[str, Any] = {"events": [], "depth_profile": {}, "depth_profiles": {},
                                  "sample_name": None, "sample_names": []}


class VgdFormatError(ValueError):
    """Not a readable Avantage region file, or over a safety limit."""


class VgdSnapshotError(VgdFormatError):
    """An Avantage camera snapshot or map: valid, but not a spectrum."""


# ------------------------------------------------------------ compound file
def _is_control(char: str) -> bool:
    return ord(char) < 0x20 or 0x7F <= ord(char) < 0xA0


@dataclass(frozen=True)
class PropertyValue:
    """One property of a property set: its variant type and where its value is.

    `data` is the whole property-set stream, shared by every property of the set
    and never copied; the value is decoded on demand from `offset` (the byte after
    the type) and may not run past `end`.
    """

    vt: int
    data: bytes = field(repr=False)
    offset: int
    end: int
    codepage: int | None = None

    def _unpack(self, fmt: str) -> Any:
        if self.offset < 0 or self.offset + struct.calcsize(fmt) > min(self.end, len(self.data)):
            return None
        return struct.unpack_from(fmt, self.data, self.offset)[0]

    def as_int(self) -> int | None:
        if self.vt in (2, 18):
            value = self._unpack("<h" if self.vt == 2 else "<H")
        elif self.vt in (3, 19, 22, 23):
            value = self._unpack("<i" if self.vt in (3, 22) else "<I")
        elif self.vt == 11:
            value = self._unpack("<h")
            return None if value is None else int(value != 0)
        else:
            return None
        return None if value is None else int(value)

    def as_float(self) -> float | None:
        if self.vt in (4, 5):
            value = self._unpack("<f" if self.vt == 4 else "<d")
        else:
            value = self.as_int()
        if value is None or not math.isfinite(value):
            return None
        return float(value)

    def as_text(self) -> str | None:
        """A string property up to its first NUL (Avantage pads its strings).

        None for a value that is longer than MAX_TEXT_CHARS, does not decode or holds
        control characters. Such a value is damage, and what is returned here goes
        into the metadata of every spectrum and into the keywords of the dataset.
        """
        if self.vt not in (30, 31):
            return None
        count = self._unpack("<I")
        if count is None:
            return None
        wide = self.vt == 31 or self.codepage == 1200
        width = 2 if wide else 1
        first = self.offset + 4
        # no more is looked at than one character over the limit
        size = min(2 * count if self.vt == 31 else count, (MAX_TEXT_CHARS + 1) * width)
        body = self.data[first: max(first, min(self.end, len(self.data), first + size))]
        body = body[: len(body) - len(body) % width]
        stop = next((i for i in range(0, len(body), width) if not any(body[i: i + width])), len(body))
        try:
            text = body[:stop].decode("utf-16-le" if wide else "cp1252").strip()
        except UnicodeDecodeError:
            return None
        if len(text) > MAX_TEXT_CHARS or any(_is_control(c) for c in text):
            return None
        return text or None

    def as_datetime(self) -> datetime | None:
        """A VT_FILETIME (100 ns ticks since 1601-01-01 UTC) that is a plausible date."""
        if self.vt != 64:
            return None
        ticks = self._unpack("<Q")
        if not ticks:
            return None
        try:
            value = _FILETIME_EPOCH + timedelta(microseconds=ticks // 10)
        except OverflowError:
            return None
        if not _EARLIEST_DATE <= value <= datetime.now(UTC) + timedelta(days=1):
            return None
        return value


class CompoundFile:
    """Read-only view of a Microsoft compound file (OLE2 / [MS-CFB]) held in memory.

    `streams` maps the name of every stream directly under the root to its size.
    Storages are not entered: a region file keeps everything read here at the root,
    and the paths of nested storages can add up to far more than the directory that
    describes them.

    The input is untrusted. Sector numbers are checked against the buffer, the
    allocation tables are numpy arrays built from distinct sectors of the file, a
    chain is followed only as far as its stream needs and never through a sector
    twice, and the directory is capped.
    """

    def __init__(self, data: bytes, name: str = "file") -> None:
        if len(data) > MAX_FILE_BYTES:
            raise VgdFormatError(f"{name}: {len(data)} bytes is over the {MAX_FILE_BYTES}-byte limit")
        self.name = name
        self._buf = data
        try:
            self._parse_header()
            self._fat = self._read_fat()
            self._directory = self._read_directory()
            _, kind, _, _, child, start, size = self._entry(0)
            if kind != _ROOT:
                raise VgdFormatError(f"{name}: no root directory entry")
            self._mini_stream = self._stream_bytes(start, size)
            self._minifat = self._read_minifat()
            self._where = self._root_streams(child)
            self.streams: dict[str, int] = {stream: size for stream, (_, size) in self._where.items()}
        except VgdFormatError:
            raise
        except (struct.error, IndexError, ValueError) as err:
            raise VgdFormatError(f"{name}: damaged compound file ({err})") from err

    def _parse_header(self) -> None:
        buf = self._buf
        if len(buf) < 512 or buf[:8] != CFB_MAGIC:
            raise VgdFormatError(f"{self.name}: not a compound file")
        (byte_order,) = struct.unpack_from("<H", buf, 0x1C)
        sector_shift, mini_shift = struct.unpack_from("<HH", buf, 0x1E)
        if byte_order != 0xFFFE or sector_shift not in (9, 12) or mini_shift != 6:
            raise VgdFormatError(f"{self.name}: unsupported compound file layout")
        self._ssz = 1 << sector_shift
        self._mssz = 1 << mini_shift
        (self._n_fat, self._dir_start, _txn, self._cutoff, self._minifat_start,
         self._n_minifat, self._difat_start, self._n_difat) = struct.unpack_from("<8I", buf, 0x2C)
        self._n_sectors = max(0, (len(buf) - self._ssz) // self._ssz)
        if self._n_sectors == 0:
            raise VgdFormatError(f"{self.name}: a compound file header without sectors")
        # every sector as a row of uint32: a view on the buffer, not a copy
        per = self._ssz // 4
        self._rows = np.frombuffer(buf, dtype="<u4", count=self._n_sectors * per,
                                   offset=self._ssz).reshape(self._n_sectors, per)

    def _sector(self, n: int) -> memoryview:
        if n >= self._n_sectors:
            raise VgdFormatError(f"{self.name}: sector {n} is outside the file")
        off = (n + 1) * self._ssz
        return memoryview(self._buf)[off: off + self._ssz]

    def _read_fat(self) -> np.ndarray:
        """The allocation table: one uint32 per sector, four bytes each.

        It has one entry per sector, so it cannot need more sectors than the file
        holds, and a sector listed twice would only repeat entries: both are ways to
        make a small file ask for a table far larger than itself.
        """
        if self._n_fat > self._n_sectors:
            raise VgdFormatError(f"{self.name}: allocation table larger than the file")
        listed = np.frombuffer(self._buf, dtype="<u4", count=109, offset=0x4C)
        beyond = self._n_fat - len(listed)
        if beyond > 0:
            # as many sectors of the table of tables as the table needs, whatever
            # number of them the header gives
            per = self._ssz // 4 - 1
            parts = [listed]
            n = self._difat_start
            for _ in range(-(-beyond // per)):
                if n in (_ENDOFCHAIN, _FREESECT):
                    break
                if n >= self._n_sectors:
                    raise VgdFormatError(f"{self.name}: sector {n} is outside the file")
                parts.append(self._rows[n, :per])
                n = int(self._rows[n, per])
            listed = np.concatenate(parts)
        listed = listed[: self._n_fat]
        sectors = listed[(listed != _FREESECT) & (listed != _ENDOFCHAIN)]
        if sectors.size == 0:
            raise VgdFormatError(f"{self.name}: empty allocation table")
        if int(sectors.max()) >= self._n_sectors:
            raise VgdFormatError(f"{self.name}: sector {int(sectors.max())} is outside the file")
        ordered = np.sort(sectors)
        twice = ordered[1:][ordered[1:] == ordered[:-1]]
        if twice.size:
            raise VgdFormatError(f"{self.name}: allocation table sector {int(twice[0])} is listed twice")
        return self._rows[sectors].reshape(-1)

    def _chain(self, start: int, table: np.ndarray, space: int, count: int | None = None) -> list[int]:
        """The sectors of the chain from `start`: all of them, or the first `count`.

        `space` is the number of sectors there are. A chain that leaves them, passes
        through a sector twice or (when all of it is wanted) does not end is broken.
        """
        bound = min(space, len(table))
        most = bound if count is None else count
        out: list[int] = []
        n = start
        while n != _ENDOFCHAIN and len(out) < most:
            if n >= bound:
                raise VgdFormatError(f"{self.name}: broken sector chain")
            out.append(n)
            n = int(table[n])
        if (count is None and n != _ENDOFCHAIN) or len(set(out)) != len(out):
            raise VgdFormatError(f"{self.name}: broken sector chain")
        return out

    def _stream_bytes(self, start: int, size: int, mini: bool = False) -> bytes:
        """`size` bytes of the stream that starts at `start`, from the mini stream or the file."""
        if size == 0:
            return b""
        if size > len(self._buf):
            raise VgdFormatError(f"{self.name}: stream larger than the file")
        if mini:
            unit, get = self._mssz, self._mini_sector
            chain = self._chain(start, self._minifat, len(self._mini_stream) // unit, -(-size // unit))
        else:
            unit, get = self._ssz, self._sector
            chain = self._chain(start, self._fat, self._n_sectors, -(-size // unit))
        data = b"".join(get(n) for n in chain)
        if len(data) < size:
            raise VgdFormatError(f"{self.name}: stream shorter than its declared size")
        return data if len(data) == size else data[:size]

    def _read_directory(self) -> bytes:
        chain = self._chain(self._dir_start, self._fat, self._n_sectors)
        if not chain:
            raise VgdFormatError(f"{self.name}: no root directory entry")
        if len(chain) * (self._ssz // 128) > MAX_DIR_ENTRIES:
            raise VgdFormatError(f"{self.name}: too many directory entries")
        return b"".join(self._sector(n) for n in chain)

    def _entry(self, i: int) -> tuple[str, int, int, int, int, int, int]:
        """(name, type, left, right, child, start sector, size) of directory entry i."""
        raw, name_len, kind, _colour, left, right, child, start, size_lo, size_hi = (
            _DIR_ENTRY.unpack_from(self._directory, 128 * i))
        name = raw[: max(0, min(64, name_len) - 2)].decode("utf-16-le", "replace")
        size = size_lo if self._ssz == 512 else size_lo | (size_hi << 32)
        return name, kind, left, right, child, start, size

    def _root_streams(self, first: int) -> dict[str, tuple[int, int]]:
        """name -> (start sector, size) of the streams directly under the root."""
        entries = len(self._directory) // 128
        found: dict[str, tuple[int, int]] = {}
        seen: set[int] = set()
        stack = [first]
        while stack:
            i = stack.pop()
            if i == _NOSTREAM:
                continue
            if i >= entries or i in seen:
                raise VgdFormatError(f"{self.name}: broken directory tree")
            seen.add(i)
            name, kind, left, right, _child, start, size = self._entry(i)
            stack += [left, right]
            if kind == _STREAM:
                found[name] = (start, size)
        return found

    def _read_minifat(self) -> np.ndarray:
        if self._n_minifat == 0 or self._minifat_start == _ENDOFCHAIN:
            return np.empty(0, dtype="<u4")
        chain = self._chain(self._minifat_start, self._fat, self._n_sectors)
        return self._rows[np.asarray(chain, dtype=np.intp)].reshape(-1)

    def _mini_sector(self, n: int) -> memoryview:
        off = n * self._mssz
        if off + self._mssz > len(self._mini_stream):
            raise VgdFormatError(f"{self.name}: mini sector {n} is outside the mini stream")
        return memoryview(self._mini_stream)[off: off + self._mssz]

    def exists(self, name: str) -> bool:
        return name in self._where

    def read(self, name: str) -> bytes:
        if name not in self._where:
            raise VgdFormatError(f"{self.name}: no stream {name!r}")
        start, size = self._where[name]
        try:
            return self._stream_bytes(start, size, mini=size < self._cutoff)
        except (struct.error, IndexError) as err:
            raise VgdFormatError(f"{self.name}: damaged stream {name!r} ({err})") from err

    def properties(self, name: str) -> dict[int, PropertyValue]:
        """The first section of a property-set stream as id -> typed value."""
        if not self.exists(name):
            return {}
        if self.streams[name] > MAX_PROPERTY_BYTES:
            raise VgdFormatError(
                f"{self.name}: property set {name!r} is over the {MAX_PROPERTY_BYTES}-byte limit")
        data = self.read(name)
        try:
            if len(data) < 48:
                raise VgdFormatError(f"{self.name}: property set {name!r} is too short")
            (n_sections,) = struct.unpack_from("<I", data, 24)
            if n_sections < 1:
                return {}
            (sec_off,) = struct.unpack_from("<I", data, 44)
            if sec_off + 8 > len(data):
                raise VgdFormatError(f"{self.name}: property section outside {name!r}")
            sec_size, n_props = struct.unpack_from("<II", data, sec_off)
            end = min(len(data), sec_off + sec_size)
            if n_props > MAX_PROPERTIES:
                raise VgdFormatError(
                    f"{self.name}: {n_props} properties in {name!r}, over the limit of {MAX_PROPERTIES}")
            if 8 + 8 * n_props > sec_size:
                raise VgdFormatError(f"{self.name}: property table larger than its section")
            found: dict[int, tuple[int, int]] = {}
            for k in range(n_props):
                pid, off = struct.unpack_from("<II", data, sec_off + 8 + 8 * k)
                at = sec_off + off
                if at + 4 > end:
                    continue
                (vt,) = struct.unpack_from("<I", data, at)
                found[pid] = (vt & 0xFFFF, at + 4)
            codepage = None
            if 1 in found:
                vt, at = found[1]
                codepage = PropertyValue(vt, data, at, end).as_int()
                if codepage is not None:
                    codepage &= 0xFFFF
            return {pid: PropertyValue(vt, data, at, end, codepage) for pid, (vt, at) in found.items()}
        except struct.error as err:
            raise VgdFormatError(f"{self.name}: damaged property set {name!r} ({err})") from err


# -------------------------------------------------------------- region file
@dataclass
class VgdRegion:
    """One Avantage region file: a single energy region at every etch level."""

    source_file: str
    title: str
    ke_start: float
    ke_step: float
    counts: np.ndarray  # shape (num_levels, num_points), raw totals
    # cumulative etch time of every level; None unless the file has an etch-time axis
    etch_times_s: list[float] | None
    photon_energy_eV: float
    photon_energy_assumed: bool = False
    experiment: str | None = None
    sample_name: str | None = None
    recorded_path: str | None = None
    instrument_model: str | None = None
    software_version: str | None = None
    date_acquired: datetime | None = None
    date_completed: datetime | None = None
    pass_energy_eV: float | None = None
    dwell_time_s: float | None = None
    sweeps_completed: int | None = None
    work_function: float | None = None
    lens_mode: str | None = None
    anode_voltage_V: float | None = None
    emission_current_A: float | None = None
    xray_spot_size_um: float | None = None
    flood_gun_mode: str | None = None
    ion_gun: dict[str, Any] = field(default_factory=dict)

    @property
    def num_points(self) -> int:
        return int(self.counts.shape[1])

    @property
    def num_levels(self) -> int:
        return int(self.counts.shape[0])

    @property
    def is_depth_profile(self) -> bool:
        """Several levels whose etch times the file records."""
        return self.num_levels > 1 and self.etch_times_s is not None

    def kinetic_energy(self) -> np.ndarray:
        return self.ke_start + self.ke_step * np.arange(self.num_points)

    def binding_energy(self) -> np.ndarray:
        # the recorded work function is not subtracted: see the module docstring
        return self.photon_energy_eV - self.kinetic_energy()

    def to_dict(self) -> dict[str, Any]:
        """The JSON block stored under scientific_metadata['regions'][<file name>].

        Everything `spectra_from_block` needs is here, so the per-spectrum summary can
        be rebuilt from the dataset record when other region files share the dataset.
        """
        symbol, transition = split_core_level(self.title)
        be = self.binding_energy()
        data = {
            "source_file": self.source_file,
            "title": self.title,
            "region": region_name(self.title),
            "chemical_symbol": symbol,
            "transition": transition,
            "technique": "XPS",
            "dataset_filename": self.recorded_path,
            "experiment": self.experiment,
            "sample_name": self.sample_name,
            "date_acquired": _iso(self.date_acquired),
            "date_completed": _iso(self.date_completed),
            "pass_energy_eV": self.pass_energy_eV,
            "dwell_time_s": self.dwell_time_s,
            "sweeps_completed": self.sweeps_completed,
            "work_function": self.work_function,
            "lens_mode": self.lens_mode,
            "photon_energy_eV": self.photon_energy_eV,
            "photon_energy_assumed": True if self.photon_energy_assumed else None,
            "abscissa_label": "Kinetic Energy",
            "abscissa_unit": "eV",
            "ordinate_label": "Intensity",
            "ordinate_unit": "counts",
            "start_energy": self.ke_start,
            "step_size": self.ke_step,
            "num_points": self.num_points,
            "binding_energy_range_eV": [round(float(be[0]), 6), round(float(be[-1]), 6)],
            "num_levels": self.num_levels,
            "cumulative_etch_times_s": ([round(t, 3) for t in self.etch_times_s]
                                        if self.is_depth_profile else None),
            "ion_gun": (self.ion_gun or None) if self.num_levels > 1 else None,
        }
        return {k: v for k, v in data.items() if v is not None}


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def clean_title(title: str) -> str:
    return _TITLE_SUFFIX_RE.sub("", title).strip() or title.strip()


def split_core_level(title: str) -> tuple[str | None, str | None]:
    """('C', '1s') for 'C1s Scan'; (None, None) for a survey or valence region."""
    match = _CORE_LEVEL_RE.match(clean_title(title))
    return (match.group(1), match.group(2)) if match else (None, None)


def region_name(title: str) -> str:
    """'C 1s' for 'C1s Scan', the way Kratos names regions; else the title without 'Scan'."""
    symbol, transition = split_core_level(title)
    return f"{symbol} {transition}" if symbol else clean_title(title)


def _path_parts(recorded_path: str) -> tuple[str, list[str]]:
    """(separator, folders and file name) of a recorded path, without its drive or root."""
    windows = "\\" in recorded_path
    pure = PureWindowsPath(recorded_path) if windows else PurePosixPath(recorded_path)
    parts = [p for p in pure.parts if p != pure.anchor and p not in ("/", "\\")]
    return ("\\" if windows else "/"), parts


def _avantage_layout(parts: list[str]) -> tuple[int, int | None]:
    """(index of the first part kept, index of the sample folder or None) of a recorded path.

    Only the Avantage folder layout says which folder is the sample: an 'Experiment'
    folder above it, or a profile folder ('Depth Profile') below it. The folder that
    holds a file saved anywhere else is as likely an account folder of the instrument
    computer, so it is neither kept nor taken for the sample.
    """
    last = len(parts) - 1
    sample = last - 1
    while sample >= 0 and parts[sample].strip().lower() in PROFILE_FOLDERS:
        sample -= 1
    anchors = [i for i, p in enumerate(parts[:-1]) if p.strip().lower() == "experiment"]
    if anchors:
        return max(0, anchors[-1] - 1), (sample if sample > anchors[-1] else None)
    if sample < last - 1:  # under a profile folder: the folder above it is the sample
        return max(0, sample), (sample if sample >= 0 else None)
    return last, None


def experiment_path(recorded_path: str | None) -> str | None:
    """The recorded path from the experiment folder down.

    Avantage records the full Windows path of the file, which starts with folders of
    the instrument computer (often an account folder named after a person). Only the
    part that describes the measurement is kept: from the folder above 'Experiment'
    down, or from the sample folder down when there is no such folder but a profile
    folder. A path with neither keeps only the file name.
    """
    if not recorded_path:
        return None
    sep, parts = _path_parts(recorded_path)
    if not parts:
        return None
    return sep.join(parts[_avantage_layout(parts)[0]:])


def sample_from_path(recorded_path: str | None) -> str | None:
    """The sample folder of a region file: the folder that holds it, above 'Depth Profile'.

    None unless the path has the Avantage layout (see _avantage_layout).
    """
    if not recorded_path:
        return None
    parts = _path_parts(recorded_path)[1]
    if not parts:
        return None
    sample = _avantage_layout(parts)[1]
    return parts[sample].strip() if sample is not None else None


def _data_axes(cf: CompoundFile) -> tuple[int, int]:
    """(points per spectrum, levels) from VGDataAxes.

    The stream gives its number of data axes and four int32 values for each: first
    index, last index, axis number, zero. One axis is a single spectrum; with two,
    the second runs over the levels. More axes than that are not a region file.
    """
    raw = cf.read("VGDataAxes")
    if len(raw) < 8:
        raise VgdFormatError(f"{cf.name}: VGDataAxes is too short")
    _version, n_axes = struct.unpack_from("<2i", raw)
    if n_axes not in (1, 2):
        raise VgdFormatError(f"{cf.name}: {n_axes} data axes, a region file has one or two")
    if len(raw) < 8 + 16 * n_axes:
        raise VgdFormatError(f"{cf.name}: VGDataAxes is too short")
    last = [struct.unpack_from("<i", raw, 12 + 16 * axis)[0] for axis in range(n_axes)]
    return last[0] + 1, (max(1, last[1] + 1) if n_axes == 2 else 1)


@dataclass(frozen=True)
class VgdAxis:
    """One axis record of VGSpaceAxes."""

    label: str
    unit: str
    count: int
    start: float
    step: float
    values: tuple[float, ...] | None  # one per point when the axis is not linear
    kind: int | None

    @property
    def is_spatial(self) -> bool:
        return self.kind in (AXIS_X, AXIS_Y) or self.unit in _LENGTH_UNITS

    def points(self) -> list[float]:
        if self.values is not None:
            return [float(v) for v in self.values]
        return [self.start + self.step * i for i in range(self.count)]


def _read_axis(raw: bytes, off: int) -> tuple[VgdAxis, int]:
    """The axis record at `off` and the offset after it; ValueError if there is none."""
    texts = []
    for _ in range(3):
        (size,) = struct.unpack_from("<i", raw, off)
        if not 0 <= size <= MAX_AXIS_TEXT_BYTES or size % 2 or off + 4 + size > len(raw):
            raise ValueError("axis text")
        text = raw[off + 4: off + 4 + size].decode("utf-16-le", errors="replace")
        texts.append(text.split("\x00", 1)[0].strip())
        off += 4 + size
    count, start, step = struct.unpack_from("<idd", raw, off)
    off += 20
    if not 1 <= count <= MAX_POINTS or off >= len(raw):
        raise ValueError("axis count")
    linear = raw[off] != 0
    off += 1
    values = None
    if not linear:
        values = struct.unpack_from(f"<{count}d", raw, off)
        off += 8 * count
    kind = None
    if off + 4 <= len(raw):
        (kind,) = struct.unpack_from("<i", raw, off)
        off += 4
    return VgdAxis(texts[0], texts[2], count, float(start), float(step), values, kind), off


def _space_axes(cf: CompoundFile) -> list[VgdAxis]:
    """The axis records of VGSpaceAxes, in order; the first one must be readable.

    One pass over a stream of capped size: a record that does not read ends the list,
    nothing is searched for at other offsets.
    """
    size = cf.streams["VGSpaceAxes"]
    if size > MAX_AXES_BYTES:
        raise VgdFormatError(f"{cf.name}: VGSpaceAxes is {size} bytes, over the limit of {MAX_AXES_BYTES}")
    raw = cf.read("VGSpaceAxes")
    if len(raw) < 12:
        raise VgdFormatError(f"{cf.name}: VGSpaceAxes is too short")
    (n_axes,) = struct.unpack_from("<i", raw, 4)
    if not 1 <= n_axes <= MAX_AXES:
        raise VgdFormatError(f"{cf.name}: VGSpaceAxes names {n_axes} axes")
    axes: list[VgdAxis] = []
    off = 8
    for _ in range(n_axes):
        try:
            axis, off = _read_axis(raw, off)
        except (struct.error, ValueError) as err:
            if not axes:
                raise VgdFormatError(f"{cf.name}: the first axis of VGSpaceAxes is not readable") from err
            break
        axes.append(axis)
    return axes


def _looks_like_energy(axis: VgdAxis, n_points: int) -> bool:
    return (axis.count == n_points and n_points >= 2
            and math.isfinite(axis.start) and math.isfinite(axis.step)
            and 0.0 <= axis.start < 20_000.0 and 1e-4 <= abs(axis.step) <= 50.0)


def _etch_times(axes: list[VgdAxis], n_levels: int, name: str) -> list[float] | None:
    """Cumulative etch time in seconds per level, or None when the file records none.

    Only an axis of the etch-time kind with one rising value per level counts. The
    levels of any other axis (an angle, a position, a kind not seen yet) are never
    numbered and passed off as seconds.
    """
    if n_levels <= 1:
        return None
    for axis in axes[1:]:
        if axis.kind != AXIS_ETCH_TIME or axis.count != n_levels:
            continue
        values = axis.points()
        if (all(math.isfinite(v) and 0.0 <= v < 1e7 for v in values)
                and all(b > a for a, b in itertools.pairwise(values))):
            return values
    kinds = [axis.kind for axis in axes[1:]]
    logger.info(f"{name}: {n_levels} levels without an etch-time axis (axis kinds {kinds}); "
                "no etch times are recorded")
    return None


def _in_range(value: float | None, low: float, high: float, digits: int) -> float | None:
    if value is None or not low <= value <= high:
        return None
    return round(value, digits)


def is_avantage(cf: CompoundFile) -> bool:
    return all(cf.exists(s) for s in ("VGData", "VGDataAxes", "VGSpaceAxes"))


def parse_vgd(data: bytes, name: str = "file.vgd") -> VgdRegion:
    """Read the bytes of one Avantage .vgd region file.

    Raises VgdSnapshotError for a file whose first axis is spatial (a camera snapshot
    or a map) and VgdFormatError for anything else that is not a readable region file.
    """
    cf = CompoundFile(data, name)
    if not is_avantage(cf):
        raise VgdFormatError(f"{name}: a compound file without Avantage spectrum streams")
    try:
        axes = _space_axes(cf)
        energy = axes[0]
        if energy.is_spatial:
            along = " x ".join(f"{a.count} {a.label or 'points'}" for a in axes[:2])
            raise VgdSnapshotError(
                f"{name}: an Avantage camera snapshot or map ({along}), not a spectrum")
        n_points, n_levels = _data_axes(cf)
        if not _looks_like_energy(energy, n_points):
            raise VgdFormatError(
                f"{name}: no usable energy axis ({energy.count} points for {n_points} values, "
                f"start {energy.start:g}, step {energy.step:g})")
        ke_start, ke_step = energy.start, energy.step
        if n_levels > MAX_LEVELS or n_points * n_levels > MAX_POINTS:
            raise VgdFormatError(f"{name}: {n_points} x {n_levels} values is over the limit")
        raw = cf.read("VGData")
        if len(raw) < 8 * n_points * n_levels:
            raise VgdFormatError(
                f"{name}: VGData holds {len(raw) // 8} values, the axes need {n_points * n_levels}")
        counts = np.array(np.frombuffer(raw, dtype="<f8", count=n_points * n_levels), dtype=float)
        counts = counts.reshape(n_levels, n_points)
        del raw
        if not np.all(np.isfinite(counts)):
            raise VgdFormatError(f"{name}: VGData holds non-finite values")
        etch_times = _etch_times(axes, n_levels, name)
        summary = cf.properties(SUMMARY_STREAM)
        acq = cf.properties(ACQUISITION_STREAM)
    except struct.error as err:
        raise VgdFormatError(f"{name}: damaged Avantage streams ({err})") from err

    def text(props: dict[int, PropertyValue], pid: int) -> str | None:
        return props[pid].as_text() if pid in props else None

    def number(pid: int) -> float | None:
        return acq[pid].as_float() if pid in acq else None

    def when(props: dict[int, PropertyValue], pid: int) -> datetime | None:
        return props[pid].as_datetime() if pid in props else None

    photon_energy = _in_range(number(ACQ_PHOTON_ENERGY), 100.0, 20_000.0, 3)
    sweeps = acq[ACQ_SWEEPS].as_int() if ACQ_SWEEPS in acq else None
    full_path = text(acq, ACQ_RECORDED_PATH)

    ion_species, ion_mode = text(acq, ACQ_ION_SPECIES), text(acq, ACQ_ION_MODE)
    ion_gun: dict[str, Any] = {}
    if ion_species or ion_mode:
        ion_gun = {
            "description": " ".join(p for p in (ion_species, ion_mode) if p),
            "species": ion_species,
            "mode": ion_mode,
            "energy_eV": _in_range(number(ACQ_ION_ENERGY), 1.0, 100_000.0, 3),
        }
        ion_gun = {k: v for k, v in ion_gun.items() if v is not None}

    return VgdRegion(
        source_file=PurePosixPath(name).name,
        title=text(summary, SUM_TITLE) or Path(name).stem,
        ke_start=float(ke_start),
        ke_step=float(ke_step),
        counts=counts,
        etch_times_s=etch_times,
        photon_energy_eV=photon_energy if photon_energy is not None else DEFAULT_PHOTON_ENERGY_EV,
        photon_energy_assumed=photon_energy is None,
        experiment=text(summary, SUM_SUBJECT),
        sample_name=sample_from_path(full_path),
        recorded_path=experiment_path(full_path),
        instrument_model=text(acq, ACQ_INSTRUMENT),
        software_version=text(acq, ACQ_SOFTWARE_VERSION),
        date_acquired=when(acq, ACQ_STARTED) or when(summary, SUM_CREATED),
        date_completed=when(acq, ACQ_FINISHED),
        pass_energy_eV=_in_range(number(ACQ_PASS_ENERGY), 0.5, 500.0, 4),
        dwell_time_s=_in_range(number(ACQ_DWELL_TIME), 1e-4, 100.0, 6),
        sweeps_completed=sweeps if sweeps is not None and 0 < sweeps < 100_000 else None,
        work_function=_in_range(number(ACQ_WORK_FUNCTION), 2.0, 7.0, 4),
        lens_mode=text(acq, ACQ_LENS_MODE),
        anode_voltage_V=_in_range(number(ACQ_ANODE_VOLTAGE), 100.0, 100_000.0, 3),
        emission_current_A=_in_range(number(ACQ_EMISSION_CURRENT), 1e-6, 1.0, 6),
        xray_spot_size_um=_in_range(number(ACQ_SPOT_SIZE), 1.0, 10_000.0, 3),
        flood_gun_mode=text(acq, ACQ_FLOOD_GUN_MODE),
        ion_gun=ion_gun,
    )


def _read_bounded(path: str | os.PathLike) -> bytes:
    """The bytes of a file of at most MAX_FILE_BYTES, without asking for more than it holds."""
    size = os.path.getsize(path)
    if size > MAX_FILE_BYTES:
        raise VgdFormatError(f"{Path(path).name}: {size} bytes is over the {MAX_FILE_BYTES}-byte limit")
    with open(path, "rb") as fh:
        data = fh.read(size + 1)
    if len(data) > size:
        raise VgdFormatError(f"{Path(path).name}: the file grew while it was read")
    return data


def load_vgd_file(path: str | os.PathLike, name: str | None = None) -> VgdRegion:
    """Read a .vgd region file from disk; `name` is its original file name if `path` is opaque."""
    try:
        data = _read_bounded(path)
    except OSError as err:
        raise VgdFormatError(f"{name or path}: cannot be read ({err})") from err
    return parse_vgd(data, name or Path(path).name)


# ------------------------------------------------- metadata from the blocks
def _levels(block: dict[str, Any]) -> int:
    try:
        return min(MAX_LEVELS, max(1, int(block.get("num_levels") or 1)))
    except (TypeError, ValueError):
        return 1


def spectra_from_block(block: dict[str, Any]) -> list[dict[str, Any]]:
    """One per-spectrum summary per etch level, in the shape the Kratos ingestor uses."""
    etch_times = block.get("cumulative_etch_times_s")
    shared_keys = ("region", "technique", "pass_energy_eV", "dwell_time_s", "sweeps_completed",
                   "date_acquired", "abscissa_label", "abscissa_unit", "ordinate_label",
                   "ordinate_unit", "start_energy", "step_size", "num_points",
                   "binding_energy_range_eV", "chemical_symbol", "transition", "work_function",
                   "lens_mode", "photon_energy_eV", "source_file")
    spectra = []
    for level in range(_levels(block)):
        spectrum: dict[str, Any] = {"region": block.get("region"), "index": level + 1}
        spectrum.update({k: block[k] for k in shared_keys if block.get(k) is not None})
        if isinstance(etch_times, list) and level < len(etch_times):
            # the time etched before this level was measured. It is not called
            # etch_time_s, which on an event (here as in KratosXpsIngestor) is the
            # length of one etch cycle
            spectrum["etch_level"] = level
            spectrum["cumulative_etch_time_s"] = etch_times[level]
        spectra.append(spectrum)
    return spectra


def _spectra_summary(blocks: list[dict[str, Any]]) -> list[str]:
    """One line per region, pass energy and sweeps with the number of spectra, as Kratos writes it."""
    groups: dict[tuple[Any, Any, Any], int] = {}
    for block in blocks:
        pass_energy = block.get("pass_energy_eV")
        key = (block.get("region"), pass_energy if isinstance(pass_energy, (int, float)) else None,
               block.get("sweeps_completed"))
        groups[key] = groups.get(key, 0) + _levels(block)
    summary = []
    for (region, pass_energy, sweeps), count in groups.items():
        parts = [f"{count}x"]
        if pass_energy is not None:
            parts.append(f"pass energy {pass_energy:g} eV")
        if sweeps is not None:
            parts.append(f"sweeps {sweeps}")
        summary.append(f"{region} ({', '.join(parts)})")
    return summary


def _etch_profile(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """'depth_profile' and 'events' for blocks that share their etch cycles, else nothing.

    The region files of one depth profile share their etch cycles. Blocks whose etch
    times differ belong to different profiles, which have no common list of cycles:
    their times stay in the blocks and on each spectrum. A block with several levels
    and no etch times (the file recorded none) is one such difference.
    """
    profiles: set[tuple[float, ...] | None] = set()
    for block in blocks:
        times = block.get("cumulative_etch_times_s")
        if isinstance(times, list):
            profiles.add(tuple(float(v) for v in times if isinstance(v, (int, float))))
        elif _levels(block) > 1:
            profiles.add(None)
    common = profiles.pop() if len(profiles) == 1 else None
    etch_times = list(common) if common else []
    if len(etch_times) < 2:
        return {}
    ion_gun = next((b["ion_gun"] for b in blocks if isinstance(b.get("ion_gun"), dict)), {})
    events = []
    for cycle, (before, after) in enumerate(itertools.pairwise(etch_times), start=1):
        event = {
            "event_type": "Ion Gun Etch",
            "cycle": cycle,
            "etch_time_s": round(after - before, 3),
            "cumulative_etch_time_s": after,
            "beam_voltage_V": ion_gun.get("energy_eV"),
            "ion_species": ion_gun.get("species"),
            "ion_gun_mode": ion_gun.get("mode"),
        }
        events.append({k: v for k, v in event.items() if v is not None})
    profile = {
        "levels": len(etch_times),
        "cumulative_etch_times_s": etch_times,
        "total_etch_time_s": etch_times[-1],
        **({"ion_gun": ion_gun} if ion_gun else {}),
    }
    return {"depth_profile": profile, "events": events}


def _etch_profiles(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """The etch profile of the dataset, or one per sample when it holds several samples.

    The same etch recipe run on two samples leaves etch times that differ by
    milliseconds, so the blocks of two samples never share one list of cycles. With
    one sample the keys are 'depth_profile' and 'events'. With several they are
    'depth_profiles', keyed by sample name, and 'events' with the sample name on every
    event and the cycles counted per sample.
    """
    by_sample: dict[str, list[dict[str, Any]]] = {}
    for block in blocks:
        sample = block.get("sample_name")
        by_sample.setdefault(sample if isinstance(sample, str) else "", []).append(block)
    if len(by_sample) < 2:
        return _etch_profile(blocks)
    profiles: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    for sample in sorted(by_sample):
        found = _etch_profile(by_sample[sample])
        if found:
            name = sample or UNNAMED_SAMPLE
            profiles[name] = found["depth_profile"]
            events += [{**event, "sample_name": name} for event in found["events"]]
    return {"depth_profiles": profiles, "events": events} if profiles else {}


def derived_metadata(regions: dict[str, Any]) -> dict[str, Any]:
    """The top-level keys that summarise every region file of the dataset.

    `regions` is scientific_metadata['regions']: one block per region file, keyed by
    file name. It may hold blocks written by earlier ingestions of sibling files.
    """
    blocks = [regions[k] for k in sorted(regions) if isinstance(regions[k], dict)]
    spectra = [s for block in blocks for s in spectra_from_block(block)]
    derived: dict[str, Any] = {
        "total_spectra": len(spectra),
        "spectra_summary": _spectra_summary(blocks),
        "spectra": spectra,
    }
    # always written, so that a second region file replaces the name of the first on
    # the record: the file name for one region file, the list of names for several
    files = [b["source_file"] for b in blocks if b.get("source_file")]
    if files:
        derived["source_file"] = files[0] if len(files) == 1 else files
    dates = sorted(b["date_acquired"] for b in blocks if isinstance(b.get("date_acquired"), str))
    if dates:
        derived["date_acquired"] = dates[0]
    # the sample of the dataset, or the list of them when it holds several
    samples = _block_samples(regions)
    if len(samples) == 1:
        derived["sample_name"] = samples[0]
    elif samples:
        derived["sample_names"] = samples
    derived.update(_etch_profiles(blocks))
    return derived


def _block_samples(regions: Any) -> list[str]:
    """The sample names the blocks of `regions` record, sorted, each once."""
    if not isinstance(regions, dict):
        return []
    return sorted({block["sample_name"] for block in regions.values()
                   if isinstance(block, dict) and isinstance(block.get("sample_name"), str)
                   and block["sample_name"]})


def header_metadata(region: VgdRegion) -> dict[str, Any]:
    """Experiment-level fields, the same for every region file of one acquisition."""
    header = {
        "vendor": "Thermo Scientific",
        "acquisition_software": "Avantage",
        "software_version": region.software_version,
        "instrument_model": region.instrument_model,
        "experiment": region.experiment,
        "technique": "XPS",
        "anode_voltage_V": region.anode_voltage_V,
        "emission_current_A": region.emission_current_A,
        "xray_spot_size_um": region.xray_spot_size_um,
        "flood_gun_mode": region.flood_gun_mode,
        "photon_energy_eV": region.photon_energy_eV,
        "photon_energy_assumed": True if region.photon_energy_assumed else None,
    }
    return {k: v for k, v in header.items() if v is not None}


# ------------------------------------------------------------------- plots
def _figure_image(fig) -> Image.Image:
    buf = BytesIO()
    # the renderer draws a line in pieces of this many points: a noisy line of
    # MAX_PLOT_POINTS then takes about half the memory it takes in one piece
    with plt.rc_context({"agg.path.chunksize": 1000}):
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return Image.open(buf)


def envelope_indices(counts: np.ndarray, max_points: int = MAX_PLOT_POINTS) -> np.ndarray:
    """Indices of at most `max_points` points that keep the shape of a spectrum.

    All points when there are no more than that; else the spectrum is cut into
    stretches of equal length and the lowest and the highest point of each are kept,
    in order, so every peak and every dip is still drawn at its full height.
    """
    n_points = len(counts)
    if n_points <= max_points:
        return np.arange(n_points)
    width = -(-n_points // (max_points // 2))
    stretches = -(-n_points // width)
    padded = np.concatenate([counts, np.full(stretches * width - n_points, counts[-1])])
    blocks = padded.reshape(stretches, width)
    low, high = blocks.argmin(axis=1), blocks.argmax(axis=1)
    starts = np.arange(stretches) * width
    pairs = np.stack([starts + np.minimum(low, high), starts + np.maximum(low, high)], axis=1)
    return np.minimum(pairs.ravel(), n_points - 1)


def plot_region(region: VgdRegion, caption: str) -> Image.Image:
    """Counts against binding energy; the levels of a multi-level file in one plot.

    At most MAX_PLOT_LEVELS evenly spaced levels are drawn, the first and the last
    among them, and each with at most MAX_PLOT_POINTS points (envelope_indices), so
    the time and memory a plot takes do not grow with the size of the file.
    """
    fig, ax = plt.subplots()
    try:
        be = region.binding_energy()

        def line(level: int, **style: Any) -> None:
            counts = region.counts[level]
            keep = envelope_indices(counts)
            ax.plot(be[keep], counts[keep], **style)

        if region.num_levels > 1:
            # coloured by etch time where the file records it, else by level number
            timed = region.etch_times_s is not None
            scale = np.asarray(region.etch_times_s if timed else range(1, region.num_levels + 1),
                               dtype=float)
            norm = plt.Normalize(float(scale.min()), float(scale.max()))
            cmap = plt.get_cmap("viridis")
            drawn = np.unique(np.linspace(0, region.num_levels - 1,
                                          min(region.num_levels, MAX_PLOT_LEVELS)).round().astype(int))
            for level in drawn:
                line(level, color=cmap(norm(scale[level])), linewidth=0.7)
            mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            fig.colorbar(mappable, ax=ax, label="Etch time (s)" if timed else "Level")
            if len(drawn) < region.num_levels:
                ax.annotate(f"{len(drawn)} of {region.num_levels} levels drawn", (0.02, 0.97),
                            xycoords="axes fraction", va="top", fontsize=8)
        else:
            line(0, color="tab:blue", linewidth=0.8)
        ax.set_xlim(float(be.max()), float(be.min()))
        ax.set_xlabel("Binding Energy (eV)")
        ax.set_ylabel("Intensity (counts)")
        ax.set_title(caption)
        return _figure_image(fig)
    finally:
        plt.close(fig)


def plot_depth_map(region: VgdRegion, caption: str) -> Image.Image:
    """Counts as an image: binding energy across, level down."""
    fig, ax = plt.subplots()
    try:
        be = region.binding_energy()
        image = ax.imshow(region.counts, aspect="auto", cmap="viridis", interpolation="nearest",
                          extent=(float(be[0]), float(be[-1]), region.num_levels - 0.5, -0.5))
        ax.set_xlim(float(be.max()), float(be.min()))
        ticks = np.unique(np.linspace(0, region.num_levels - 1, min(region.num_levels, 8)).astype(int))
        ax.set_yticks(ticks)
        if region.etch_times_s is not None:
            ax.set_yticklabels([f"{region.etch_times_s[i]:.0f}" for i in ticks])
            ax.set_ylabel("Etch time (s)")
        else:
            ax.set_yticklabels([str(i + 1) for i in ticks])
            ax.set_ylabel("Level")
        ax.set_xlabel("Binding Energy (eV)")
        ax.set_title(caption)
        fig.colorbar(image, ax=ax, label="Intensity (counts)")
        return _figure_image(fig)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------- ingestor
def _record_metadata(dataset_obj: Any) -> dict[str, Any]:
    """The scientific metadata a dataset record holds, as the base class finds it."""
    held = dataset_obj.get("scientific_metadata") if isinstance(dataset_obj, dict) else None
    if isinstance(held, dict) and isinstance(held.get("scientific_metadata"), dict):
        held = held["scientific_metadata"]
    return held if isinstance(held, dict) else {}


class ThermoXpsIngestor(CrucibleDatasetIngestor):
    """Thermo Avantage .vgd region file: one energy region at every etch level.

    The metadata of a file lives under scientific_metadata['regions'][<file name>],
    which this ingestion owns, so the region files of one sample can share a dataset:
    each adds its own block, and the top-level summary (spectra, events,
    depth_profile, spectra_summary) is rebuilt from all the blocks. A dataset with a
    single region file is the simple case of the same thing. When the files of
    several samples share a dataset, each sample has its own entry under
    depth_profiles and its own etch events, and sample_names lists them in place of
    sample_name. A sample name that no region file records was entered on the
    record by a person and is kept.
    """
    description: ClassVar[str | None] = (
        "Thermo Scientific Avantage XPS region file (.vgd; K-Alpha, Nexsa, ESCALAB): "
        "acquisition settings, a per-spectrum summary for every etch level of a depth "
        "profile, and spectrum thumbnails. Camera snapshots saved as .vgd are not ingested."
    )
    file_extensions: ClassVar[tuple[str, ...]] = (".vgd",)

    def _key(self) -> str:
        """The name of the uploaded file, which is the key of its block under 'regions'."""
        return Path(self.match_name).name

    def _region(self) -> VgdRegion:
        region = getattr(self, "_parsed", None)
        if region is None:
            region = load_vgd_file(self.file_to_upload, self._key())
            self._parsed = region
        return region

    def is_file_supported(self) -> bool:
        if not self.match_name.lower().endswith(".vgd"):
            return False
        try:
            with open(self.file_to_upload, "rb") as fh:
                if fh.read(8) != CFB_MAGIC:
                    return False
            self._region()
        except VgdSnapshotError as err:
            logger.info(f"{self.match_name} is an Avantage camera snapshot, not a spectrum: {err}")
            return False
        except (VgdFormatError, OSError) as err:
            logger.info(f"{self.match_name} is not an Avantage region file: {err}")
            return False
        return True

    def parse_instrument(self) -> None:
        if THERMO_XPS_INSTRUMENT_MFID and not (
                self.instrument_mfid or self.instrument_id or self.instrument_name):
            self.instrument_name = THERMO_XPS_INSTRUMENT_NAME
            self.instrument_id = THERMO_XPS_INSTRUMENT_ID
            self.instrument_mfid = THERMO_XPS_INSTRUMENT_MFID
        super().parse_instrument()

    def parse_measurement(self) -> None:
        self.measurement = "XPS"

    def parse_data_type(self) -> None:
        self.data_type = "XPS Spectrum"

    def parse_file_timestamp(self) -> None:
        started = self._region().date_acquired
        if started is not None:
            self.timestamp = started.isoformat()
        else:
            CrucibleDatasetIngestor.parse_file_timestamp(self)

    def parse_keywords(self) -> None:
        region = self._region()
        self.keywords += ["Thermo Avantage"]
        if region.instrument_model:
            self.keywords += [region.instrument_model]
        if region.is_depth_profile:
            self.keywords += ["depth profile"]
        super().parse_keywords()

    def get_scientific_metadata(self) -> None:
        CrucibleDatasetIngestor.get_scientific_metadata(self)
        region = self._region()
        regions = {self._key(): region.to_dict()}
        self.scientific_metadata.update(header_metadata(region))
        self.scientific_metadata.update(derived_metadata(regions))
        self.scientific_metadata["regions"] = regions

    def owned_metadata_paths(self):
        # a re-ingested region file replaces its own block; the blocks of sibling
        # region files that share the dataset are left alone
        return [("regions", self._key())]

    def to_ig_from_sql(self, dataset_obj, sql_import_attr):
        recorded = _record_metadata(dataset_obj)
        super().to_ig_from_sql(dataset_obj, sql_import_attr)
        # the record may hold blocks of sibling region files, and its own summary is
        # from before this file changed: rebuild the summary from the merged blocks
        regions = self.scientific_metadata.get("regions")
        if isinstance(regions, dict):
            held = [key for key in DERIVED_KEYS if key in self.scientific_metadata]
            derived = derived_metadata(regions)
            # a sample name that no region file, earlier or now, records was entered
            # by a person and stays; one the files wrote is rebuilt with the rest
            entered = recorded.get("sample_name")
            if isinstance(entered, str) and entered and entered not in (
                    set(_block_samples(recorded.get("regions"))) | set(_block_samples(regions))):
                held = [key for key in held if key != "sample_name"]
                derived.pop("sample_name", None)
            for key in held:
                del self.scientific_metadata[key]
            self.scientific_metadata.update(derived)
            # a derived key that no longer applies (the events of a profile whose region
            # files now disagree, say) is written empty, not left out: see CLEARED_VALUES
            for key in held:
                self.scientific_metadata.setdefault(key, CLEARED_VALUES.get(key))
            # the dataset starts when its first region file did, whichever of its
            # files was ingested last
            started = self.scientific_metadata.get("date_acquired")
            if isinstance(started, str) and started:
                self.timestamp = started

    def get_thumbnails(self) -> None:
        self.thumbnails = []
        region = self._region()
        # the caption is the file name without its extension: unique to the file, so
        # a re-ingested file replaces its thumbnails
        name = str(PurePosixPath(self._key()).with_suffix(""))
        plots = [(plot_region, name)]
        if region.num_levels >= 3:
            plots.append((plot_depth_map, f"{name} depth map"))
        for plot, caption in plots:
            try:
                self.add_thumbnail(plot(region, caption), caption, size=(500, 500), replace=True)
            except Exception as err:
                logger.error(f"Failed to generate XPS thumbnail for {caption!r}: {err}")
