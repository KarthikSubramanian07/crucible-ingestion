"""RigakuSmartLab120Ingestor (B30 XRD-120 Rigaku SmartLab .ras scans), fully offline.

The real-instrument tests skip unless gs://crucible-ingestion-test-data/B30_XRD120 is
synced into tests/data/B30_XRD120.

    uv run pytest tests/test_rigaku_smartlab120_ingestor.py
"""
from __future__ import annotations

import base64
import json
import shutil
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from crucible.models import Dataset
from PIL import Image

from crucible_ingestion.client import set_client
from crucible_ingestion.data_ingestion import parse, push_packet
from crucible_ingestion.ingestors.crucible_ingestor import cleanup_tmp_files
from crucible_ingestion.ingestors.registry import find_supported_ingestor
from crucible_ingestion.ingestors.rigaku_smartlab120_ingestor import (
    XRD120_INSTRUMENT_ID,
    XRD120_INSTRUMENT_MFID,
    XRD120_INSTRUMENT_NAME,
    RasFormatError,
    RigakuSmartLab120Ingestor,
    load_ras_file,
    parse_ras,
)

XRD_DATA = Path(__file__).parent / "data" / "B30_XRD120"
SI_REFERENCE = XRD_DATA / "Si_reference.ras"
SI_REFERENCE_ASC = XRD_DATA / "Si_reference_Theta_2-Theta.asc"
requires_xrd = pytest.mark.skipif(not SI_REFERENCE.exists(), reason="B30_XRD120 fixtures not synced")

TEST_DSID = "0tj5ftr59szcd0000g7f5yd9xr"
SAMPLE_ID = "0tsamp1e00000000000000000a"


class FakeDatasets:
    def __init__(self, existing=None):
        self.existing = existing

    def get(self, dsid, include_metadata=True):
        return self.existing

    def list_files(self, dsid):
        return []


class FakeSamples:
    def __init__(self, linked):
        self.linked = linked
        self.calls = []

    def list(self, dataset_mfid=None, **kwargs):
        self.calls.append(dataset_mfid)
        return self.linked


@pytest.fixture
def offline_client():
    samples = FakeSamples([{"unique_id": SAMPLE_ID, "sample_name": "Si_ref"}])
    set_client(SimpleNamespace(datasets=FakeDatasets(), samples=samples))
    yield samples
    set_client(None)
    cleanup_tmp_files()


def header(**overrides):
    fields = {
        "FILE_SAMPLE": "Synthetic",
        "FILE_OPERATOR": "Administrator",
        "FILE_COMMENT": " ",
        "HW_GONIOMETER_NAME": "SmartLab|SmartLab",
        "HW_COUNTER_SELECT_NAME": "SC-70|SC-70",
        "HW_SAMPLE_HOLDER_NAME": "標準Zステージ|Standard Z stage",
        "HW_XG_TARGET_NAME": "Cu",
        "HW_XG_WAVE_LENGTH_ALPHA1": "1.540593",
        "MEAS_COND_XG_VOLTAGE": "40.0000000000",
        "MEAS_COND_XG_CURRENT": "30.0000000000",
        "MEAS_COND_OPT_NAME": "@BB focusing",
        "MEAS_COND_AXIS_NAME-0": "Z",
        "MEAS_COND_AXIS_POSITION-0": "-0.0200000000",
        "MEAS_COND_AXIS_NAME-1": "Incident slit",
        "MEAS_COND_AXIS_POSITION-1": "2/3deg",
        "MEAS_COND_AXIS_NAME-2": "",
        "MEAS_COND_AXIS_POSITION-2": "1.0",
        "MEAS_SCAN_AXIS_X": "Theta/2-Theta",
        "MEAS_SCAN_MODE": "CONTINUOUS",
        "MEAS_SCAN_START": "20.0000000000",
        "MEAS_SCAN_STOP": "20.0600000000",
        "MEAS_SCAN_STEP": "0.0200000000",
        "MEAS_SCAN_SPEED": "10.0",
        "MEAS_SCAN_SPEED_UNIT": "deg/min",
        "MEAS_SCAN_START_TIME": "11/10/26 19:43:04",
        "MEAS_SCAN_END_TIME": "11/10/26 19:47:19",
        "MEAS_SCAN_UNIT_Y": "counts",
    }
    fields.update(overrides)
    return "\n".join(f'*{k} "{v}"' for k, v in fields.items())


def scan_block(rows, **overrides):
    data = "\n".join(" ".join(f"{v:.4f}" for v in row) for row in rows)
    return (f"*RAS_HEADER_START\n{header(**overrides)}\n*RAS_HEADER_END\n"
            f"*RAS_INT_START\n{data}\n*RAS_INT_END\n")


ROWS = [(20.00, 6, 1), (20.02, 12, 1), (20.04, 3, 2), (20.06, 24, 1)]


def ras_text(*blocks):
    return "*RAS_DATA_START\n" + "".join(blocks) + "*RAS_DATA_END\n"


def write_ras(tmp_path, text, name="f3a9c1e0"):
    path = tmp_path / name
    path.write_bytes(text.replace("\n", "\r\n").encode("cp932"))
    return str(path)


def opaque_copy(src, tmp_path):
    dst = tmp_path / "f3a9c1e0"
    shutil.copy(src, dst)
    return str(dst)


# --- format handling ---------------------------------------------------------

def test_rejects_other_extensions(tmp_path):
    path = write_ras(tmp_path, ras_text(scan_block(ROWS)))
    assert not RigakuSmartLab120Ingestor(file_to_upload=path, file_name="s.asc", unique_id="x").is_file_supported()


@pytest.mark.parametrize("text, message", [
    ("*TYPE = Raw\n", "missing \\*RAS_DATA_START"),
    ("*RAS_DATA_START\n*RAS_DATA_END\n", "no scans found"),
    ("*RAS_DATA_START\n*RAS_INT_START\n1 2 1\n*RAS_INT_END\n", "data block without a preceding header"),
    (ras_text(scan_block(ROWS[:1])), "fewer than 2 data points"),
    ("*RAS_DATA_START\n*RAS_HEADER_START\n*X \"1\"\n", "unterminated header block"),
    (ras_text(scan_block(ROWS)).replace("20.0200 12.0000", "20.0200 abc"), "bad data row"),
])
def test_rejects_malformed_files(tmp_path, text, message):
    path = write_ras(tmp_path, text)
    assert not RigakuSmartLab120Ingestor(file_to_upload=path, file_name="bad.ras", unique_id="x").is_file_supported()
    with pytest.raises(RasFormatError, match=message):
        load_ras_file(path)


def test_rejects_binary_content(tmp_path):
    path = tmp_path / "f3a9c1e0"
    path.write_bytes(b"*RAS_DATA_START\x00\x00")
    with pytest.raises(RasFormatError, match="binary"):
        load_ras_file(path)


def test_parses_scan_and_computes_cps():
    (scan,) = parse_ras(ras_text(scan_block(ROWS)))
    # 0.02 deg at 10 deg/min -> 0.12 s per point; attenuation factor multiplies counts
    assert scan.counting_time_s == pytest.approx(0.12)
    assert scan.intensity_unit == "cps"
    np.testing.assert_allclose(scan.intensity, [50, 100, 50, 200])
    assert scan.header["HW_SAMPLE_HOLDER_NAME"] == "Standard Z stage"

    d = scan.to_dict()
    assert d["scan_axis"] == "Theta/2-Theta"
    assert d["num_points"] == 4
    assert d["angle_range_deg"] == [20.0, 20.06]
    assert d["attenuated_points"] == 1
    assert d["start_time"] == "2026-11-10T19:43:04-08:00"
    assert d["end_time"] == "2026-11-10T19:47:19-08:00"
    assert d["axis_positions"] == {"Z": -0.02, "Incident slit": "2/3deg"}


def test_step_scan_uses_dwell_time():
    (scan,) = parse_ras(ras_text(scan_block(ROWS, MEAS_SCAN_MODE="STEP", MEAS_SCAN_SPEED="2.0",
                                            MEAS_SCAN_SPEED_UNIT="sec")))
    assert scan.counting_time_s == 2.0
    np.testing.assert_allclose(scan.intensity, [3, 6, 3, 12])


def test_cps_files_are_not_rescaled():
    (scan,) = parse_ras(ras_text(scan_block(ROWS, MEAS_SCAN_UNIT_Y="cps")))
    np.testing.assert_allclose(scan.intensity, [6, 12, 6, 24])


def test_unknown_speed_unit_keeps_counts():
    (scan,) = parse_ras(ras_text(scan_block(ROWS, MEAS_SCAN_SPEED_UNIT="furlongs")))
    assert scan.intensity_unit == "counts"
    assert scan.to_txt().splitlines()[0] == "2theta_deg\tintensity_counts"


def test_summer_times_use_daylight_offset():
    (scan,) = parse_ras(ras_text(scan_block(ROWS, MEAS_SCAN_START_TIME="08/09/17 13:25:01")))
    assert scan.to_dict()["start_time"] == "2017-08-09T13:25:01-07:00"


def test_txt_has_header_and_two_columns():
    (scan,) = parse_ras(ras_text(scan_block(ROWS)))
    lines = scan.to_txt().splitlines()
    assert lines[0] == "2theta_deg\tintensity_cps"
    assert lines[1:] == ["20.0000\t50", "20.0200\t100", "20.0400\t50", "20.0600\t200"]


# --- full parse --------------------------------------------------------------

def test_parse_builds_parent_and_child(tmp_path, offline_client):
    path = write_ras(tmp_path, ras_text(scan_block(ROWS)))
    ig, name = find_supported_ingestor(path, TEST_DSID, file_name="synthetic.ras")
    assert name == "RigakuSmartLab120Ingestor"

    packet = parse(path, TEST_DSID, "RigakuSmartLab120Ingestor", cleanup=False, file_name="synthetic.ras")
    df = packet.dataset_fields
    assert df["measurement"] == "XRD"
    assert df["data_type"] == "XRD Pattern"
    assert df["dataset_name"] == "synthetic XRD"
    assert df["data_format"] == "ras"
    assert df["timestamp"] == "2026-11-10T19:43:04-08:00"
    assert df["instrument_name"] == XRD120_INSTRUMENT_NAME
    assert df["instrument_id"] == XRD120_INSTRUMENT_ID
    assert df["instrument_mfid"] == XRD120_INSTRUMENT_MFID
    Dataset.model_validate(df)

    md = packet.scientific_metadata
    assert md["source_file"] == "synthetic.ras"
    assert md["sample_name"] == "Synthetic"
    assert md["goniometer"] == "SmartLab"
    assert md["tube_voltage_kV"] == 40.0
    assert md["optics"] == "BB focusing"
    assert md["total_scans"] == 1
    assert "comment" not in md  # blank " " is dropped
    json.dumps(md, allow_nan=False)

    (child,) = packet.children
    assert child["parent_id"] == TEST_DSID
    assert child["sample_links"] == [SAMPLE_ID]
    assert offline_client.calls == [TEST_DSID]
    assert child["dataset"]["dataset_name"] == "synthetic 2theta-cps"
    assert child["dataset"]["data_format"] == "txt"
    assert child["scientific_metadata"]["intensity_unit"] == "cps"
    (txt,) = child["files_to_upload"]
    assert Path(txt).name == "synthetic_2theta_cps.txt"
    assert Path(txt).read_text().splitlines()[:2] == ["2theta_deg\tintensity_cps", "20.0000\t50"]
    assert len(child["thumbnails"]) == 1


def test_child_txt_is_not_claimed_by_another_ingestor(tmp_path, offline_client):
    path = write_ras(tmp_path, ras_text(scan_block(ROWS)))
    packet = parse(path, TEST_DSID, "RigakuSmartLab120Ingestor", cleanup=False, file_name="synthetic.ras")
    (txt,) = packet.children[0]["files_to_upload"]
    ig, name = find_supported_ingestor(txt, "0tj5ftr59szcd0000g7f5yd9xs", file_name=Path(txt).name)
    assert ig is None and name is None


def test_multiple_scans_get_one_child_each(tmp_path, offline_client):
    second = scan_block(ROWS, MEAS_SCAN_AXIS_X="2-Theta/Omega")
    path = write_ras(tmp_path, ras_text(scan_block(ROWS), second))
    packet = parse(path, TEST_DSID, "RigakuSmartLab120Ingestor", cleanup=False, file_name="multi.ras")
    assert packet.scientific_metadata["total_scans"] == 2
    assert packet.scientific_metadata["scan_axes"] == ["2-Theta/Omega", "Theta/2-Theta"]
    names = [c["dataset"]["dataset_name"] for c in packet.children]
    assert names == ["multi 2theta-cps scan 1", "multi 2theta-cps scan 2"]
    files = [Path(c["files_to_upload"][0]).name for c in packet.children]
    assert files == ["multi_scan1_2theta_cps.txt", "multi_scan2_2theta_cps.txt"]


def test_no_linked_sample_still_creates_child(tmp_path):
    set_client(SimpleNamespace(datasets=FakeDatasets(), samples=FakeSamples([])))
    try:
        path = write_ras(tmp_path, ras_text(scan_block(ROWS)))
        packet = parse(path, TEST_DSID, "RigakuSmartLab120Ingestor", cleanup=False, file_name="s.ras")
        assert packet.children[0]["sample_links"] == []
    finally:
        set_client(None)
        cleanup_tmp_files()


def test_uploader_fields_win_over_parsed_ones(tmp_path, offline_client):
    existing = {k: None for k in ('dataset_name', 'public', 'owner_orcid', 'project_id',
                                  'measurement', 'session_name', 'instrument_name', 'instrument_id',
                                  'instrument_mfid', 'data_type', 'timestamp', 'data_format', 'size',
                                  'unique_id', 'ingestion_class', 'ingestion_githash')}
    existing.update(dataset_name="20261110_194304_XRD_on_Si_ref",
                    timestamp="2026-11-10T19:43:04-08:00",
                    scientific_metadata={"uploader": "b30_xrd120"})
    set_client(SimpleNamespace(datasets=FakeDatasets(existing), samples=offline_client))
    path = write_ras(tmp_path, ras_text(scan_block(ROWS)))
    packet = parse(path, TEST_DSID, "RigakuSmartLab120Ingestor", cleanup=False, file_name="s.ras")
    assert packet.dataset_fields["dataset_name"] == "20261110_194304_XRD_on_Si_ref"
    assert packet.scientific_metadata["uploader"] == "b30_xrd120"
    assert packet.scientific_metadata["source_file"] == "s.ras"


class Recorder:
    def __init__(self):
        self.calls = []

    def __getattr__(self, resource):
        recorder = self

        class Resource:
            def __getattr__(self, method):
                def call(*args, **kwargs):
                    recorder.calls.append((f"{resource}.{method}", args, kwargs))
                    if method == "update":
                        return {"unique_id": args[0], "instrument_mfid": XRD120_INSTRUMENT_MFID}
                    if method == "create":
                        return {"dataset_mfid": "0tchild00000000000000000000"}
                    if method == "list_children":
                        return []
                    return {}
                return call
        return Resource()


def test_push_creates_linked_child_with_txt(tmp_path, offline_client):
    path = write_ras(tmp_path, ras_text(scan_block(ROWS)))
    packet = parse(path, TEST_DSID, "RigakuSmartLab120Ingestor", cleanup=False, file_name="s.ras")
    recorder = Recorder()
    set_client(recorder)
    push_packet(packet)
    names = [c[0] for c in recorder.calls]
    create = next(c for c in recorder.calls if c[0] == "datasets.create")
    assert Path(create[2]["files"][0]).name == "s_2theta_cps.txt"
    assert ("datasets.link", (TEST_DSID, "0tchild00000000000000000000"), {}) in recorder.calls
    assert ("datasets.link_sample", ("0tchild00000000000000000000", SAMPLE_ID), {}) in recorder.calls
    assert names.count("datasets.add_thumbnail") == 2  # parent + child


# --- real instrument files ---------------------------------------------------

@requires_xrd
def test_real_si_reference(tmp_path, offline_client):
    path = opaque_copy(SI_REFERENCE, tmp_path)
    packet = parse(path, TEST_DSID, "RigakuSmartLab120Ingestor", cleanup=False, file_name="Si_reference.ras")
    df = packet.dataset_fields
    assert df["timestamp"] == "2026-11-10T19:43:04-08:00"

    md = packet.scientific_metadata
    assert md["sample_name"] == "Si_ref"
    assert md["goniometer"] == "SmartLab"
    assert md["detector"] == "SC-70"
    assert md["sample_holder"] == "Standard Z stage"
    assert md["xray_tube"] == "3kW Sealed tube(ID:1200)"
    assert md["wavelength_ka1_A"] == 1.540593
    assert md["tube_voltage_kV"] == 40.0 and md["tube_current_mA"] == 30.0
    assert md["optics"] == "BB focusing"
    (scan,) = md["scans"]
    assert scan["num_points"] == 2001
    assert scan["angle_range_deg"] == [20.0, 60.0]
    assert scan["counting_time_s"] == pytest.approx(0.12)
    assert scan["axis_positions"]["Filter"] == "Cu_K-beta"
    assert scan["axis_positions"]["Receiving slit # 2"] == "0.300mm"
    json.dumps(md, allow_nan=False)

    (tn,) = packet.thumbnails
    img = Image.open(BytesIO(base64.b64decode(tn["thumbnail"])))
    assert img.format == "PNG" and max(img.size) == 500

    (child,) = packet.children
    lines = Path(child["files_to_upload"][0]).read_text().splitlines()
    assert lines[0] == "2theta_deg\tintensity_cps"
    assert len(lines) == 2002


@requires_xrd
@pytest.mark.skipif(not SI_REFERENCE_ASC.exists(), reason="matching .asc export not synced")
def test_real_counts_match_rigaku_export():
    """The .asc export's counts, divided by the counting time, equal our cps column."""
    (scan,) = load_ras_file(SI_REFERENCE)
    text = SI_REFERENCE_ASC.read_text(encoding="latin-1").replace("\r", "")
    body = text.split("\n*COUNT\t")[1].split("\n", 1)[1].split("*END")[0]
    counts = np.array([float(v) for v in body.replace(",", " ").split()])
    np.testing.assert_allclose(scan.intensity, counts / 0.12)


@requires_xrd
def test_all_real_files_parse(tmp_path, offline_client):
    files = sorted(XRD_DATA.glob("*.ras"))
    assert files
    for src in files:
        scans = load_ras_file(src)
        assert all(s.intensity_unit == "cps" for s in scans), src.name
        assert all(s.angle.size == len(s.intensity) > 100 for s in scans), src.name
