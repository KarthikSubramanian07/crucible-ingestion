"""Rigaku SmartLab (B30 XRD-120) native .ras diffraction scans.

A .ras file holds one or more scans, each a ``*RAS_HEADER_START`` block of
``*KEY "value"`` lines followed by a ``*RAS_INT_START`` block of
``angle counts attenuation-factor`` rows. Hardware names are stored as
``Japanese|English`` pairs in Shift-JIS; only the English half is kept.

The parent dataset (the uploaded .ras) gets curated header metadata and a
thumbnail per scan. Each scan also becomes a child dataset holding a plain
two-column text file of 2theta (deg) against intensity (cps), linked to the
same samples as the parent.
"""
from __future__ import annotations

import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from crucible.models import Dataset  # noqa: E402
from PIL import Image  # noqa: E402

from ..client import get_client  # noqa: E402
from ..utils import build_b64_thumbnail  # noqa: E402
from .crucible_ingestor import TMP_DIR, CrucibleDatasetIngestor  # noqa: E402

logger = logging.getLogger(__name__)

XRD120_INSTRUMENT_MFID = "06h38vfn59v4s5xnr67ay6hadg"
XRD120_INSTRUMENT_ID = "b30_xrd120"
XRD120_INSTRUMENT_NAME = "B30 XRD-120"

# The instrument PC writes local wall-clock times without an offset.
INSTRUMENT_TZ = ZoneInfo("America/Los_Angeles")
RAS_TIME_FORMATS = ("%m/%d/%y %H:%M:%S", "%m/%d/%Y %H:%M:%S")

TXT_HEADER = "2theta_deg\tintensity_cps"
MAX_THUMBNAILS = 10

_KEY_VALUE_RE = re.compile(r'^\*(\S+)\s+"(.*)"\s*$')
_AXIS_NAME_RE = re.compile(r"^MEAS_COND_AXIS_NAME-(\d+)$")


class RasFormatError(ValueError):
    pass


def _english(key: str, value: str) -> str:
    """Hardware names are 'Japanese|English'; keep the English half."""
    if key.startswith("HW_") and value.count("|") == 1:
        _, english = value.split("|")
        return english.strip()
    return value.strip()


def _float(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _number_or_text(value: str) -> Any:
    num = _float(value)
    return num if num is not None else (value or None)


def parse_ras_time(raw: str | None) -> datetime | None:
    raw = (raw or "").strip()
    for fmt in RAS_TIME_FORMATS:
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=INSTRUMENT_TZ)
        except ValueError:
            pass
    return None


def decode_ras(data: bytes) -> str:
    if b"\x00" in data:
        raise RasFormatError("binary content in .ras file")
    for encoding in ("cp932", "utf-8"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return data.decode("cp932", errors="replace")


@dataclass
class RasScan:
    index: int
    header: dict[str, str]
    angle: np.ndarray
    counts: np.ndarray
    attenuation: np.ndarray
    intensity: np.ndarray = field(init=False)
    intensity_unit: str = field(init=False)
    counting_time_s: float | None = field(init=False)

    def __post_init__(self) -> None:
        corrected = self.counts * self.attenuation
        unit_y = self.header.get("MEAS_SCAN_UNIT_Y", "counts").strip().lower()
        self.counting_time_s = self._counting_time_s()
        if unit_y == "cps":
            self.intensity, self.intensity_unit = corrected, "cps"
        elif self.counting_time_s:
            self.intensity, self.intensity_unit = corrected / self.counting_time_s, "cps"
        else:
            logger.warning(f"scan {self.index}: unknown counting time; intensity kept in counts")
            self.intensity, self.intensity_unit = corrected, "counts"

    def _counting_time_s(self) -> float | None:
        """Seconds counted per data point.

        Continuous scans report a speed in deg/min (time per point is step / speed);
        step scans report the dwell time per point directly.
        """
        speed = _float(self.header.get("MEAS_SCAN_SPEED"))
        step = _float(self.header.get("MEAS_SCAN_STEP"))
        unit = self.header.get("MEAS_SCAN_SPEED_UNIT", "").strip().lower().replace(" ", "")
        if not speed or speed <= 0:
            return None
        if unit in ("deg/min", "°/min"):
            return abs(step) / speed * 60.0 if step else None
        if unit in ("deg/sec", "deg/s", "°/s"):
            return abs(step) / speed if step else None
        if unit in ("sec", "s", "sec/step", "s/step", "sec."):
            return speed
        return None

    @property
    def axis(self) -> str | None:
        return self.header.get("MEAS_SCAN_AXIS_X") or None

    def axis_positions(self) -> dict[str, Any]:
        positions = {}
        for key, name in self.header.items():
            match = _AXIS_NAME_RE.match(key)
            if not match or not name:
                continue
            raw = self.header.get(f"MEAS_COND_AXIS_POSITION-{match.group(1)}", "")
            if raw not in ("", "-"):
                positions[name] = _number_or_text(raw)
        return positions

    def to_dict(self) -> dict[str, Any]:
        h = self.header
        start = parse_ras_time(h.get("MEAS_SCAN_START_TIME"))
        end = parse_ras_time(h.get("MEAS_SCAN_END_TIME"))
        data = {
            "index": self.index,
            "title": h.get("DISP_NOTE") or None,
            "scan_axis": self.axis,
            "scan_mode": h.get("MEAS_SCAN_MODE") or None,
            "start_deg": _float(h.get("MEAS_SCAN_START")),
            "stop_deg": _float(h.get("MEAS_SCAN_STOP")),
            "step_deg": _float(h.get("MEAS_SCAN_STEP")),
            "speed": _float(h.get("MEAS_SCAN_SPEED")),
            "speed_unit": h.get("MEAS_SCAN_SPEED_UNIT") or None,
            "counting_time_s": self.counting_time_s,
            "num_points": int(self.angle.size),
            "angle_range_deg": [float(self.angle[0]), float(self.angle[-1])],
            "intensity_unit": self.intensity_unit,
            "max_intensity": float(np.max(self.intensity)),
            "start_time": start.isoformat() if start else None,
            "end_time": end.isoformat() if end else None,
            "attenuated_points": int(np.count_nonzero(self.attenuation != 1.0)),
            "axis_positions": self.axis_positions(),
        }
        return {k: v for k, v in data.items() if v not in (None, "", {})}

    def to_txt(self) -> str:
        rows = (f"{a:.4f}\t{i:.6g}" for a, i in zip(self.angle, self.intensity))
        header = TXT_HEADER if self.intensity_unit == "cps" else "2theta_deg\tintensity_counts"
        return header + "\n" + "\n".join(rows) + "\n"


def _parse_header(lines: list[str]) -> dict[str, str]:
    header: dict[str, str] = {}
    for line in lines:
        match = _KEY_VALUE_RE.match(line.strip())
        if match:
            key, value = match.groups()
            header[key] = _english(key, value)
    return header


def _parse_rows(lines: list[str], index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    angle, counts, atten = [], [], []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        try:
            values = [float(p) for p in parts]
        except ValueError as err:
            raise RasFormatError(f"scan {index}: bad data row {line!r}") from err
        if len(values) < 2:
            raise RasFormatError(f"scan {index}: data row needs at least 2 columns: {line!r}")
        angle.append(values[0])
        counts.append(values[1])
        atten.append(values[2] if len(values) > 2 else 1.0)
    if len(angle) < 2:
        raise RasFormatError(f"scan {index}: fewer than 2 data points")
    arrays = (np.asarray(angle), np.asarray(counts), np.asarray(atten))
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise RasFormatError(f"scan {index}: non-finite data")
    return arrays


def parse_ras(text: str) -> list[RasScan]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "*RAS_DATA_START":
        raise RasFormatError("missing *RAS_DATA_START")

    scans: list[RasScan] = []
    section: str | None = None
    header_lines: list[str] = []
    data_lines: list[str] = []
    header: dict[str, str] | None = None

    for raw in lines[1:]:
        line = raw.strip()
        if line == "*RAS_HEADER_START":
            if section is not None:
                raise RasFormatError("header started inside another block")
            section, header_lines = "header", []
        elif line == "*RAS_HEADER_END":
            if section != "header":
                raise RasFormatError("unmatched *RAS_HEADER_END")
            header, section = _parse_header(header_lines), None
        elif line == "*RAS_INT_START":
            if section is not None or header is None:
                raise RasFormatError("data block without a preceding header")
            section, data_lines = "data", []
        elif line == "*RAS_INT_END":
            if section != "data" or header is None:
                raise RasFormatError("unmatched *RAS_INT_END")
            index = len(scans)
            angle, counts, atten = _parse_rows(data_lines, index)
            scans.append(RasScan(index=index, header=header, angle=angle,
                                 counts=counts, attenuation=atten))
            header, section = None, None
        elif line == "*RAS_DATA_END":
            break
        elif section == "header":
            header_lines.append(line)
        elif section == "data":
            data_lines.append(line)

    if section is not None:
        raise RasFormatError(f"unterminated {section} block")
    if not scans:
        raise RasFormatError("no scans found")
    return scans


def load_ras_file(path: str | Path) -> list[RasScan]:
    return parse_ras(decode_ras(Path(path).read_bytes()))


def extract_header(scans: list[RasScan], source_file: str) -> dict[str, Any]:
    """Dataset-level metadata, taken from the first scan's header."""
    h = scans[0].header
    start = parse_ras_time(h.get("MEAS_SCAN_START_TIME"))
    optics = (h.get("MEAS_COND_OPT_NAME") or "").lstrip("@").strip() or None
    data = {
        "source_file": source_file,
        "sample_name": h.get("FILE_SAMPLE") or None,
        "comment": h.get("FILE_COMMENT") or None,
        "memo": h.get("FILE_MEMO") or None,
        "operator": h.get("FILE_OPERATOR") or None,
        "goniometer": h.get("HW_GONIOMETER_NAME") or None,
        "date_acquired": start.isoformat() if start else None,
        "total_scans": len(scans),
        "scan_axes": sorted({s.axis for s in scans if s.axis}),
        "xray_target": h.get("HW_XG_TARGET_NAME") or None,
        "xray_tube": h.get("HW_XG_NAME") or None,
        "xray_focus": h.get("HW_XG_FOCUS") or None,
        "xray_wave_type": h.get("MEAS_COND_XG_WAVE_TYPE") or None,
        "wavelength_ka1_A": _float(h.get("HW_XG_WAVE_LENGTH_ALPHA1")),
        "wavelength_ka2_A": _float(h.get("HW_XG_WAVE_LENGTH_ALPHA2")),
        "wavelength_kb_A": _float(h.get("HW_XG_WAVE_LENGTH_BETA")),
        "tube_voltage_kV": _float(h.get("MEAS_COND_XG_VOLTAGE")),
        "tube_current_mA": _float(h.get("MEAS_COND_XG_CURRENT")),
        "optics": optics,
        "optics_attribute": h.get("MEAS_COND_OPT_ATTR") or None,
        "detector": h.get("HW_COUNTER_SELECT_NAME") or None,
        "sample_holder": h.get("HW_SAMPLE_HOLDER_NAME") or None,
        "attachment": h.get("HW_ATTACHMENT_NAME") or None,
    }
    return {k: v for k, v in data.items() if v not in (None, "", [])}


def plot_scan(scan: RasScan, caption: str) -> Image.Image:
    fig, ax = plt.subplots()
    try:
        ax.plot(scan.angle, scan.intensity, color="tab:blue", linewidth=0.8)
        ax.set_xlabel("2θ (°)" if (scan.axis or "").find("2-Theta") >= 0 else f"{scan.axis or 'Angle'} (°)")
        ax.set_ylabel(f"Intensity ({scan.intensity_unit})")
        ax.set_title(caption)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        return Image.open(buf)
    finally:
        plt.close(fig)


class RigakuSmartLab120Ingestor(CrucibleDatasetIngestor):
    description: ClassVar[str | None] = (
        "Rigaku SmartLab (B30 XRD-120) .ras scans; adds a 2theta/cps text child dataset per scan"
    )
    file_extensions: ClassVar[tuple[str, ...]] = (".ras",)

    def _scans(self) -> list[RasScan]:
        scans = getattr(self, "ras_scans", None)
        if scans is None:
            scans = load_ras_file(self.file_to_upload)
            self.ras_scans = scans
        return scans

    @property
    def _stem(self) -> str:
        return Path(self.match_name).stem

    def is_file_supported(self) -> bool:
        if not self.match_name.lower().endswith(".ras"):
            return False
        try:
            self.ras_scans = load_ras_file(self.file_to_upload)
        except (RasFormatError, ValueError, OSError) as err:
            logger.info(f"{self.match_name} is not a valid Rigaku .ras file: {err}")
            return False
        return True

    def parse_dataset_name(self) -> None:
        if not self.dataset_name:
            self.dataset_name = f"{self._stem} XRD"

    def parse_instrument(self) -> None:
        if not (self.instrument_mfid or self.instrument_id or self.instrument_name):
            self.instrument_name = XRD120_INSTRUMENT_NAME
            self.instrument_id = XRD120_INSTRUMENT_ID
            self.instrument_mfid = XRD120_INSTRUMENT_MFID
        super().parse_instrument()

    def parse_measurement(self) -> None:
        self.measurement = "XRD"

    def parse_data_type(self) -> None:
        self.data_type = "XRD Pattern"

    def parse_file_timestamp(self) -> None:
        if self.timestamp:
            return
        start = parse_ras_time(self._scans()[0].header.get("MEAS_SCAN_START_TIME"))
        if start is not None:
            self.timestamp = start.isoformat()
        else:
            CrucibleDatasetIngestor.parse_file_timestamp(self)

    def get_scientific_metadata(self) -> None:
        CrucibleDatasetIngestor.get_scientific_metadata(self)
        scans = self._scans()
        self.scientific_metadata.update(extract_header(scans, Path(self.match_name).name))
        self.scientific_metadata["scans"] = [s.to_dict() for s in scans]

    def _caption(self, scan: RasScan) -> str:
        caption = f"{self._stem} ({scan.axis})" if scan.axis else self._stem
        if len(self._scans()) > 1:
            caption += f" scan {scan.index + 1}"
        return caption

    def get_thumbnails(self) -> None:
        self.thumbnails = []
        for scan in self._scans()[:MAX_THUMBNAILS]:
            caption = self._caption(scan)
            try:
                self.add_thumbnail(plot_scan(scan, caption), caption, size=(500, 500))
            except Exception as err:
                logger.error(f"Failed to generate XRD thumbnail for {caption!r}: {err}")

    def _linked_sample_ids(self) -> list[str]:
        """Samples the uploader linked to this dataset before requesting ingestion."""
        try:
            samples = get_client().samples.list(dataset_mfid=self.unique_id) or []
        except Exception as err:
            logger.warning(f"Could not list samples linked to {self.unique_id}: {err}")
            return []
        ids = []
        for sample in samples:
            sid = sample.get("unique_id") if isinstance(sample, dict) else getattr(sample, "unique_id", None)
            if sid and sid not in ids:
                ids.append(sid)
        return ids

    def child_dataset_name(self, scan: RasScan) -> str:
        name = f"{self._stem} 2theta-cps"
        if len(self._scans()) > 1:
            name += f" scan {scan.index + 1}"
        return name

    def _write_txt(self, scan: RasScan) -> str:
        os.makedirs(TMP_DIR, exist_ok=True)
        out_dir = tempfile.mkdtemp(dir=TMP_DIR, prefix="xrd120_")
        suffix = f"_scan{scan.index + 1}" if len(self._scans()) > 1 else ""
        unit = "cps" if scan.intensity_unit == "cps" else "counts"
        path = os.path.join(out_dir, f"{self._stem}{suffix}_2theta_{unit}.txt")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(scan.to_txt())
        return path

    def parse_children(self) -> None:
        self.children = []
        sample_ids = self._linked_sample_ids()
        for scan in self._scans():
            txt_path = self._write_txt(scan)
            child_ds = Dataset(
                dataset_name=self.child_dataset_name(scan),
                measurement=self.measurement,
                data_type="XRD Pattern (2theta vs intensity)",
                data_format="txt",
                project_id=self.project_id,
                owner_orcid=self.owner_orcid,
                instrument_id=self.instrument_id,
                timestamp=self.timestamp,
            ).model_dump()
            child_md = {
                "source_file": Path(self.match_name).name,
                "parent_dataset_mfid": self.unique_id,
                "scan_index": scan.index,
                "scan_axis": scan.axis,
                "columns": TXT_HEADER.split("\t") if scan.intensity_unit == "cps"
                else ["2theta_deg", "intensity_counts"],
                "intensity_unit": scan.intensity_unit,
                "counting_time_s": scan.counting_time_s,
                "num_points": int(scan.angle.size),
            }
            entry = {
                "dataset": child_ds,
                "scientific_metadata": {k: v for k, v in child_md.items() if v is not None},
                "parent_id": self.unique_id,
                "sample_links": list(sample_ids),
                "files_to_upload": [txt_path],
            }
            caption = self._caption(scan)
            try:
                thumb = build_b64_thumbnail(plot_scan(scan, caption), (500, 500))
                entry["thumbnails"] = [{"thumbnail": thumb, "caption": caption}]
            except Exception as err:
                logger.error(f"Failed to generate child thumbnail for {caption!r}: {err}")
            self.children.append(entry)
