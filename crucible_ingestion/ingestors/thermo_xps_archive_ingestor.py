"""Zip archive of a Thermo Scientific Avantage XPS sample or experiment folder.

Avantage saves an experiment as a folder tree with one .vgd region file per energy
region (see thermo_xps_ingestor). ThermoXpsArchiveIngestor takes a .zip of such a
folder and makes one dataset of every region file in it, with the metadata
ThermoXpsIngestor writes for region files that share a dataset.

Every region file has a block under scientific_metadata['regions']. Its key is the
path of the member from its sample folder down, 'film-7/Depth Profile/C1s Scan.VGD',
whichever folder was zipped: the experiment, the x-ray setting, the sample or the
contents of the sample folder. The sample folder is the folder named like the
sample the file records; failing that, the folder above 'Depth Profile'. Two
folders of an archive that name the same sample are told apart as 'film-7' and
'film-7 (2)'. The archive owns the whole of 'regions': ingesting it again replaces
every block, so a region file taken out of the archive leaves the dataset.

Members are read in memory and never extracted. A member that is not a region file
is left out and listed under 'skipped_files' with a reason: camera snapshots,
damaged or encrypted members, members compressed with anything but deflate (zipfile
puts no limit on what one read of a bzip2 or LZMA member returns), and members
whose name is over MAX_NAME_CHARS, has '..' in it or holds control characters.

The work is bounded before it is done. The end record of the archive is read first
and an archive that declares more than MAX_ARCHIVE_ENTRIES entries or a directory
over MAX_ARCHIVE_DIRECTORY_BYTES is refused without loading the directory. No more
than MAX_ARCHIVE_VGD_FILES members are looked at, each of at most MAX_FILE_BYTES,
and no more than MAX_ARCHIVE_BYTES are decompressed in total. The archive is given
up as soon as MAX_UNREADABLE_RUN members in a row cannot be read.
"""
from __future__ import annotations

import logging
import lzma
import os
import re
import struct
import unicodedata
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar

from .crucible_ingestor import CrucibleDatasetIngestor
from .thermo_xps_ingestor import (
    MAX_FILE_BYTES,
    PROFILE_FOLDERS,
    ThermoXpsIngestor,
    VgdFormatError,
    VgdRegion,
    VgdSnapshotError,
    derived_metadata,
    header_metadata,
    parse_vgd,
    plot_depth_map,
    plot_region,
)

logger = logging.getLogger(__name__)

# A zipped experiment of nine samples has about 110 entries.
MAX_ARCHIVE_ENTRIES = 5_000
# The directory of an archive holds 46 bytes and the name for every entry.
MAX_ARCHIVE_DIRECTORY_BYTES = 2 * 1024 * 1024
MAX_ARCHIVE_VGD_FILES = 500
# Decompressed bytes read from one archive, over all its members.
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
# Every spectrum adds an entry to the metadata.
MAX_ARCHIVE_SPECTRA = 5_000
# Members in a row that cannot be read before the archive is given up.
MAX_UNREADABLE_RUN = 25
# A member path in an archive of an Avantage folder is about 100 characters.
MAX_NAME_CHARS = 512
MAX_SKIPPED_LISTED = 100
MAX_THUMBNAILS = 25
MAX_CAPTION_CHARS = 120
MAX_PLOT_TITLE_CHARS = 60

_END_RECORD = struct.Struct("<4s4H2LH")
_END_RECORD_64 = struct.Struct("<4sQ2H2L4Q")
_END_LOCATOR_64 = struct.Struct("<4sLQL")
_DRIVE_RE = re.compile(r"^[A-Za-z]:$")
# What reading one member can raise: damage to the member or its compressed data,
# encryption (RuntimeError) and compression methods zipfile does not have.
_MEMBER_ERRORS = (VgdFormatError, zipfile.BadZipFile, zlib.error, lzma.LZMAError, OSError,
                  EOFError, RuntimeError, NotImplementedError, ValueError, struct.error)


def _shorten(text: str, limit: int) -> str:
    """The text, with its middle left out when it is over the limit."""
    if len(text) <= limit:
        return text
    head = (limit - 3) // 2
    return f"{text[:head]}...{text[len(text) - (limit - 3 - head):]}"


def _has_control(text: str) -> bool:
    return any(unicodedata.category(char) == "Cc" for char in text)


def _printable(text: str, limit: int = MAX_CAPTION_CHARS) -> str:
    """A name or message that is safe to write into metadata: no control characters, shortened."""
    head = text[: 4 * limit]
    return _shorten("".join("?" if unicodedata.category(char) == "Cc" else char for char in head), limit)


def unique_name(name: str, taken: set[str]) -> str:
    candidate, n = name, 2
    while candidate in taken:
        candidate, n = f"{name} ({n})", n + 1
    return candidate


def _declared_directory(fh) -> tuple[int, int]:
    """(entries, bytes) of the central directory as the end records of the archive declare them.

    zipfile loads the whole directory when it opens an archive, so its size is looked
    at first. Every end record zipfile could go by is read (the one at the very end,
    the last one before a comment, and the zip64 record) and the largest values count.
    """
    size = fh.seek(0, os.SEEK_END)
    tail_len = min(size, _END_RECORD.size + 0xFFFF + _END_LOCATOR_64.size + _END_RECORD_64.size)
    fh.seek(size - tail_len)
    tail = fh.read(tail_len)
    found = {tail.rfind(b"PK\x05\x06"), len(tail) - _END_RECORD.size}
    entries = directory = -1
    for at in found:
        if at < 0 or tail[at:at + 4] != b"PK\x05\x06" or at + _END_RECORD.size > len(tail):
            continue
        record = _END_RECORD.unpack_from(tail, at)
        entries, directory = max(entries, record[4]), max(directory, record[5])
        locator_at = at - _END_LOCATOR_64.size
        if locator_at < 0 or tail[locator_at:locator_at + 4] != b"PK\x06\x07":
            continue
        _, _, offset_64, _ = _END_LOCATOR_64.unpack_from(tail, locator_at)
        # the zip64 record sits right before its locator, or where the locator says
        candidates = [tail[max(0, locator_at - _END_RECORD_64.size):locator_at]]
        if offset_64 + _END_RECORD_64.size <= size:
            fh.seek(offset_64)
            candidates.append(fh.read(_END_RECORD_64.size))
        for raw in candidates:
            if len(raw) == _END_RECORD_64.size and raw[:4] == b"PK\x06\x06":
                record_64 = _END_RECORD_64.unpack(raw)
                entries, directory = max(entries, record_64[7]), max(directory, record_64[8])
    if entries < 0:
        raise VgdFormatError("not a zip archive")
    return entries, directory


def _member_parts(name: str) -> tuple[str, ...]:
    """The folder and file names of a member: no drive, no root and no '.' steps."""
    parts = [part for part in re.split(r"[/\\]", name) if part not in ("", ".")]
    if parts and _DRIVE_RE.match(parts[0]):
        parts = parts[1:]
    return tuple(parts)


def _sample_folder(parts: tuple[str, ...], recorded: str | None) -> tuple[int, str | None]:
    """(number of leading folders above the key, sample label) of a member.

    The key of a member starts at its sample folder. That is the folder named like the
    sample the file records. A file that records no sample, or one that no folder is
    named after, belongs to the folder above its 'Depth Profile' folder; the label is
    then the recorded sample if there is one, else the name of that folder.
    """
    folders = parts[:-1]
    if recorded:
        for at in range(len(folders) - 1, -1, -1):
            if folders[at].casefold() == recorded.casefold():
                return at + 1, folders[at]
    above = len(folders)
    while above and folders[above - 1].casefold() in PROFILE_FOLDERS:
        above -= 1
    if recorded:
        return above, recorded
    return above, (folders[above - 1] if above else None)


class _Skipped:
    """The members left out of an archive, with the reason, for 'skipped_files'."""

    def __init__(self) -> None:
        self.listed: list[dict[str, str]] = []
        self.more = 0

    def add(self, name: str, reason: str) -> None:
        if len(self.listed) < MAX_SKIPPED_LISTED:
            self.listed.append({"file": _printable(name), "reason": _printable(reason, 200)})
        else:
            self.more += 1

    def as_list(self) -> list[dict[str, str]]:
        if not self.more:
            return self.listed
        return [*self.listed, {"file": f"{self.more} more", "reason": "not listed"}]


def _vgd_members(infos: list[zipfile.ZipInfo], skipped: _Skipped) -> list[tuple[tuple[str, ...], zipfile.ZipInfo]]:
    """The .vgd members of an archive with a usable name, sorted by path."""
    members: dict[tuple[str, ...], zipfile.ZipInfo] = {}
    count = 0
    for info in infos:
        name = info.filename
        if info.is_dir() or not name.lower().endswith(".vgd"):
            continue
        parts = _member_parts(name) if len(name) <= MAX_NAME_CHARS else ()
        if parts and ("__MACOSX" in parts or parts[-1].startswith(".")):
            continue  # what macOS adds beside every file of an archive
        count += 1
        if count > MAX_ARCHIVE_VGD_FILES:
            raise VgdFormatError(f"archive has over {MAX_ARCHIVE_VGD_FILES} .vgd files")
        if len(name) > MAX_NAME_CHARS:
            skipped.add(name, f"name over {MAX_NAME_CHARS} characters")
        elif not parts:
            continue
        elif ".." in parts:
            skipped.add(name, "name with '..' in it")
        elif _has_control(name):
            skipped.add(name, "name with control characters")
        elif parts in members:
            skipped.add(name, "duplicate member name")
        else:
            members[parts] = info
    if not count:
        raise VgdFormatError("archive without .vgd files")
    return sorted(members.items())


def _read_members(zf: zipfile.ZipFile) -> tuple[list[tuple[tuple[str, ...], VgdRegion]], _Skipped]:
    infos = zf.infolist()
    if len(infos) > MAX_ARCHIVE_ENTRIES:
        raise VgdFormatError(f"archive has {len(infos)} entries, over the limit of {MAX_ARCHIVE_ENTRIES}")
    skipped = _Skipped()
    found: list[tuple[tuple[str, ...], VgdRegion]] = []
    budget = MAX_ARCHIVE_BYTES
    spectra = unreadable_run = 0
    for parts, info in _vgd_members(infos, skipped):
        name = "/".join(parts)
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            skipped.add(name, "compressed with a method other than deflate")
            continue
        if info.file_size > min(MAX_FILE_BYTES, budget):
            skipped.add(name, "over the size limit")
            continue
        # a read returns no more than the size the directory declares
        budget -= info.file_size
        try:
            with zf.open(info) as fh:
                data = fh.read(info.file_size + 1)
            region = parse_vgd(data, parts[-1])
        except VgdSnapshotError:
            skipped.add(name, "camera snapshot or map, not a spectrum")
            continue
        except _MEMBER_ERRORS as err:
            skipped.add(name, f"not readable: {err}")
            unreadable_run += 1
            if unreadable_run >= MAX_UNREADABLE_RUN:
                raise VgdFormatError(f"{unreadable_run} .vgd members in a row are not readable") from err
            continue
        unreadable_run = 0
        if spectra + region.num_levels > MAX_ARCHIVE_SPECTRA:
            skipped.add(name, "over the limit of spectra per archive")
            continue
        spectra += region.num_levels
        found.append((parts, region))
    return found, skipped


def read_vgd_archive(path: str | os.PathLike) -> tuple[list[tuple[str, VgdRegion]], list[dict[str, str]]]:
    """Every region file of a zipped Avantage folder, and the .vgd members left out.

    Returns ((metadata key, region) pairs, skipped members with a reason). The key is
    the member path from its sample folder down. The sample name and the source file
    of every region are set to the label of its sample folder and to its key.
    """
    try:
        with open(path, "rb") as fh:
            entries, directory = _declared_directory(fh)
            if entries > MAX_ARCHIVE_ENTRIES:
                raise VgdFormatError(f"archive declares {entries} entries, over the limit of {MAX_ARCHIVE_ENTRIES}")
            if directory > MAX_ARCHIVE_DIRECTORY_BYTES:
                raise VgdFormatError(
                    f"archive declares a directory of {directory} bytes, over the limit of "
                    f"{MAX_ARCHIVE_DIRECTORY_BYTES}")
            with zipfile.ZipFile(fh) as zf:
                found, skipped = _read_members(zf)
    except VgdFormatError:
        raise
    except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, ValueError, struct.error) as err:
        # a directory that is damaged, names that are not the UTF-8 they are flagged
        # as, or a version of the format zipfile does not read
        raise VgdFormatError(f"not a readable zip archive ({err})") from err

    # a label for every sample folder; two folders with the same label are numbered
    split = {parts: _sample_folder(parts, region.sample_name) for parts, region in found}
    labels: dict[tuple[str, ...], str | None] = {}
    taken: set[str] = set()
    for parts in sorted(split):
        above, label = split[parts]
        if parts[:above] not in labels:
            labels[parts[:above]] = unique_name(label, taken) if label else None
            taken.add(labels[parts[:above]] or "")
    regions: list[tuple[str, VgdRegion]] = []
    keys: set[str] = set()
    for parts, region in found:
        above, _ = split[parts]
        label = labels[parts[:above]]
        key = "/".join(([label] if label else []) + list(parts[above:]))
        if key in keys:
            skipped.add("/".join(parts), "duplicate member name")
            continue
        keys.add(key)
        region.sample_name = label
        region.source_file = key
        regions.append((key, region))
    return regions, skipped.as_list()


def archive_header(regions: list[VgdRegion]) -> dict[str, Any]:
    """Experiment-level fields of an archive: the first value any of its region files has.

    The sample names are not among them: derived_metadata() writes them from the
    blocks, as for region files that share a dataset.
    """
    header: dict[str, Any] = {}
    for region in regions:
        for key, value in header_metadata(region).items():
            header.setdefault(key, value)
    return header


class ThermoXpsArchiveIngestor(ThermoXpsIngestor):
    """A .zip of an Avantage sample or experiment folder: every region file, one dataset.

    The same metadata as ThermoXpsIngestor with one block per region file, so a depth
    profile uploaded as an archive reads like its region files added to one dataset.
    The archive owns all of scientific_metadata['regions']. Camera snapshots and
    members that cannot be read are listed under 'skipped_files'.
    """
    description: ClassVar[str | None] = (
        "Zip archive of a Thermo Scientific Avantage XPS sample or experiment folder: "
        "every .vgd region file in it (all regions and etch levels of a depth profile) "
        "as one dataset, with thumbnails spread over its samples."
    )
    file_extensions: ClassVar[tuple[str, ...]] = (".zip",)

    def _archive(self) -> tuple[list[tuple[str, VgdRegion]], list[dict[str, str]]]:
        """(metadata key, region) for every region file of the archive, and the members left out."""
        parsed = getattr(self, "_parsed_archive", None)
        if parsed is None:
            parsed = read_vgd_archive(self.file_to_upload)
            self._parsed_archive = parsed
        return parsed

    def is_file_supported(self) -> bool:
        if not self.match_name.lower().endswith(".zip"):
            return False
        try:
            regions, _ = self._archive()
        except VgdFormatError as err:
            logger.info(f"{self.match_name} is not an Avantage archive: {err}")
            return False
        except Exception as err:
            # this class is asked about every .zip before the other zip ingestors
            # are: whatever a hostile archive raises, the answer is no
            logger.warning(f"{self.match_name} could not be read as an Avantage archive: {err!r}")
            return False
        return bool(regions)

    def parse_file_timestamp(self) -> None:
        times = [region.date_acquired for _, region in self._archive()[0] if region.date_acquired is not None]
        if times:
            self.timestamp = min(times).isoformat()
        else:
            CrucibleDatasetIngestor.parse_file_timestamp(self)

    def parse_keywords(self) -> None:
        regions = [region for _, region in self._archive()[0]]
        self.keywords += ["Thermo Avantage"]
        self.keywords += sorted({r.instrument_model for r in regions if r.instrument_model})
        if any(r.is_depth_profile for r in regions):
            self.keywords += ["depth profile"]
        CrucibleDatasetIngestor.parse_keywords(self)

    def get_scientific_metadata(self) -> None:
        CrucibleDatasetIngestor.get_scientific_metadata(self)
        parsed, skipped = self._archive()
        regions = {key: region.to_dict() for key, region in parsed}
        self.scientific_metadata.update(archive_header([region for _, region in parsed]))
        self.scientific_metadata.update(derived_metadata(regions))
        self.scientific_metadata["regions"] = regions
        self.scientific_metadata["source_file"] = Path(self.match_name).name
        if skipped:
            self.scientific_metadata["skipped_files"] = skipped

    def owned_metadata_paths(self):
        # every block comes from this archive: one that the archive no longer has is
        # dropped from the record, and its spectra from the summary
        return [("regions",)]

    def to_ig_from_sql(self, dataset_obj, sql_import_attr):
        super().to_ig_from_sql(dataset_obj, sql_import_attr)
        self.scientific_metadata["source_file"] = Path(self.match_name).name
        # the list of this ingestion, also when it is empty and the record holds one
        skipped = self._archive()[1]
        if skipped or "skipped_files" in self.scientific_metadata:
            self.scientific_metadata["skipped_files"] = skipped

    def get_thumbnails(self) -> None:
        self.thumbnails = []
        by_sample: dict[str, list[tuple[str, VgdRegion]]] = {}
        for key, region in self._archive()[0]:
            by_sample.setdefault(region.sample_name or "", []).append((key, region))
        # per sample its region plots, then its depth maps; one from every sample in
        # turn, so that no sample is left without a thumbnail while another has many
        queues = []
        for sample in sorted(by_sample):
            files = by_sample[sample]
            queue = [(plot_region, key, region, "") for key, region in files]
            queue += [(plot_depth_map, key, region, " depth map") for key, region in files
                      if region.num_levels >= 3]
            queues.append(queue)
        turns = max((len(queue) for queue in queues), default=0)
        plots = [queue[turn] for turn in range(turns) for queue in queues if turn < len(queue)]
        if len(plots) > MAX_THUMBNAILS:
            logger.info(f"{self.match_name}: {MAX_THUMBNAILS} of {len(plots)} thumbnails are made")
        captions: set[str] = set()
        for plot, key, region, suffix in plots[:MAX_THUMBNAILS]:
            # sample and file name without the folders between them; unique in the
            # archive, so an archive ingested again replaces its thumbnails
            parts = key.split("/")
            name = "/".join(([parts[0]] if len(parts) > 1 else []) + [PurePosixPath(parts[-1]).stem])
            caption = unique_name(_shorten(name, MAX_CAPTION_CHARS - 20) + suffix, captions)
            captions.add(caption)
            try:
                image = plot(region, _shorten(caption, MAX_PLOT_TITLE_CHARS))
                self.add_thumbnail(image, caption, size=(500, 500), replace=True)
            except Exception as err:
                logger.error(f"Failed to generate XPS thumbnail for {caption!r}: {err}")
