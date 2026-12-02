"""SRI PeakSimple GC ingestors (.CON, .LOG, .ASC), fully offline.

The fixtures are trimmed, synthetic copies of the B30 GC-EC formats: a UTF-8 BOM,
"\\r\\r\\n" (logs) or CRLF line endings, tab-separated logs without a header row, and
"<KEY>=value" control files and chromatogram headers.

    uv run pytest tests/test_gc_ingestors.py
"""
import json
from types import SimpleNamespace

import pytest

from crucible_ingestion.client import set_client
from crucible_ingestion.data_ingestion import parse
from crucible_ingestion.ingestors.gc_chromatogram_ingestor import GCChromatogramIngestor
from crucible_ingestion.ingestors.gc_control_file_ingestor import (GCControlFileIngestor,
                                                                  parse_control_file)
from crucible_ingestion.ingestors.registry import find_supported_ingestor
from crucible_ingestion.ingestors.sri_gc import parse_field_list, resolve_columns

DSID = "0tj5ftr59szcd0000g7f5yd9xr"
BOM = "\ufeff"
CON_PATH = r"C:\Users\someone\GC\set_control.CON"


def control_file(use_channel_1=True, log_1="set_FID.LOG", log_2="set_TCD.LOG",
                 override_04=""):
    lines = [
        "<TYPE>=CONTROL",
        "<TITLE>=PeakSimple",
        "<EMAIL USERNAME>=someone",
        "<EMAIL PASSWORD>=secret",
        f"<PRINT USE CHANNEL 1>={int(use_channel_1)}",
        "<CHANNEL 1 ACTIVE>=1",
        "<CHANNEL 1 INSTRUMENT>=FID-CH1",
        "<CHANNEL 1 RATE>=5Hz",
        "<CHANNEL 1 FILE>=run_FID07.CHR",
        f"<CHANNEL 1 POSTRUN LOG FILENAME>={log_1}",
        "<CHANNEL 1 POSTRUN FTP PASSWORD>=secret",
        "<CHANNEL 1 EVENT A DESCRIPTION>=StopFlow",
        "<CHANNEL 1 EVENT B DESCRIPTION>=",
        "<CHANNEL 1 PRINT FIELDS>=F37,0,61,2,4,3,6,9",
        f"<CHANNEL 1 PRINT FIELD 04 OVERRIDE>={override_04}",
        "<CHANNEL 2 ACTIVE>=1",
        "<CHANNEL 2 INSTRUMENT>=TCD-CH2",
        f"<CHANNEL 2 POSTRUN LOG FILENAME>={log_2}",
        "<CHANNEL 2 PRINT FIELDS>=F1,2,4,12,6,8,9",
        "<CHANNEL 3 ACTIVE>=0",
        "<CHANNEL 3 INSTRUMENT>=TCD-CH2",
        "<CHANNEL 3 POSTRUN LOG FILENAME>=old.LOG",
        "<CHANNEL 3 PRINT FIELDS>=F99,0,2",
    ]
    return BOM + "\r\n".join(lines) + "\r\n"


def peak(name, datalogger, retention, area, height, external):
    return [f'"{name}"', f"{datalogger:.3f}", f"{retention:.3f}", f"{area:.4f}",
            f"{height:.3f}", f"{external:.4f}", '""']


def log_line(run, date, time, peaks, control=CON_PATH):
    fields = [run, date, time] + ([f'"{control}"'] if control is not None else [])
    for p in peaks:
        fields += peak(*p)
    return "\t".join(fields)


def results_log(detector, control=CON_PATH):
    rows = [
        log_line(f"set_{detector}01.CHR", "9/24/2026", "10:00:00",
                 [("CO", 0.86, 0.0, 0.0, 0.0, 0.0), ("CH4", 0.86, 1.55, 16.829, 4.623, 243.31)],
                 control),
        log_line(f"set_{detector}02.CHR", "9/24/2026", "10:08:30",
                 [("CH4", 0.87, 1.56, 17.5, 4.7, 250.0)], control),
    ]
    return BOM + "".join(row + "\r\r\n" for row in rows)


def chromatogram(description="FID-CH1", points=50):
    header = [
        "<TYPE>=CHROM", "<LAB NAME>=SRI Instruments", "<METHOD>=Syringe Injection",
        f"<DESCRIPTION>={description}", "<COLUMN>=RESTEK 15METER MXT-1",
        "<CARRIER>=HELIUM AT 5 PSI", r"<TEMPERATURE>=C:\GC\temp.tem", "<SAMPLE>=RUN1",
        "<DATE>= 1- 6-2026", "<TIME>=13:58:20", "<RATE>=5Hz", f"<SIZE>={points}",
        r"<CONTROL FILENAME>=C:\GC\set_control.CON",
    ]
    trace = [f"{(i - 25) ** 2},{(i - 25) ** 2 - 3}" for i in range(points)]
    ipoints = ["IPOINT=7,0,-42,-42,0,0.000000,0.000000,0,0,0",
               "IPOINT=2,25,0,0,20,1.500000,0.000000,0,30,20"]
    return BOM + "\r\n".join(header + trace + ipoints) + "\r\n"


class FakeDatasets:
    def __init__(self, scientific_metadata=None):
        self.scientific_metadata = scientific_metadata

    def get(self, dsid, include_metadata=True):
        if self.scientific_metadata is None:
            return None
        record = {k: None for k in ("dataset_name", "public", "owner_orcid", "project_id",
                                    "measurement", "session_name", "instrument_name",
                                    "data_type", "timestamp", "data_format", "size",
                                    "unique_id", "ingestion_class", "ingestion_githash")}
        record["unique_id"] = dsid
        record["scientific_metadata"] = json.loads(json.dumps(self.scientific_metadata))
        return record

    def list_files(self, dsid):
        return []


@pytest.fixture
def client():
    def install(scientific_metadata=None):
        set_client(SimpleNamespace(datasets=FakeDatasets(scientific_metadata)))
    yield install
    set_client(None)


def opaque(tmp_path, text, name="f3a9c1e0"):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return str(path)


def ingested_control(tmp_path, **kwargs):
    """The metadata GCControlFileIngestor stores for a control file, as a dataset holds it."""
    set_client(SimpleNamespace(datasets=FakeDatasets()))
    try:
        packet = parse(opaque(tmp_path, control_file(**kwargs), "con"), DSID,
                       "GCControlFileIngestor", file_name="set_control.CON")
    finally:
        set_client(None)
    return packet.scientific_metadata


# control file

def test_field_list_parsing():
    assert parse_field_list("F37,0,61,2") == [37, 0, 61, 2]
    assert parse_field_list("F") == []
    assert parse_field_list("") == []


def test_control_file_channels_use_channel_1_fields_when_flagged():
    con = parse_control_file(control_file().splitlines())
    assert con["print_use_channel_1"] is True
    columns = con["channels"]["1"]["log_columns"]
    assert columns == {"print_fields": [37, 0, 61, 2, 4, 3, 6, 9],
                       "header": ["Control file"],
                       "peak": ["Component", "Datalogger", "Retention", "Area", "Height",
                                "External", "Units"]}
    # channel 2 has its own list, but prints channel 1's because of the flag
    assert con["channels"]["2"]["log_columns"] == columns


def test_control_file_channels_use_their_own_fields_without_the_flag():
    con = parse_control_file(control_file(use_channel_1=False).splitlines())
    assert con["channels"]["2"]["log_columns"]["peak"] == [
        "Number", "Retention", "Area", "Type", "External", "Internal", "Units"]
    assert con["channels"]["3"]["log_columns"]["peak"] == ["Unknown (99)", "Component", "Retention"]


def test_print_field_override_renames_a_column():
    con = parse_control_file(control_file(override_04="Area (uV s)").splitlines())
    assert "Area (uV s)" in con["channels"]["1"]["log_columns"]["peak"]


def test_control_file_keeps_settings_but_no_credentials():
    con = parse_control_file(control_file().splitlines())
    assert con["settings"] == {"TITLE": "PeakSimple", "PRINT USE CHANNEL 1": "1"}
    channel = con["channels"]["1"]
    assert channel["POSTRUN LOG FILENAME"] == "set_FID.LOG"
    assert channel["FILE"] == "run_FID07.CHR"
    assert channel["event_descriptions"] == {"A": "StopFlow"}
    assert "secret" not in json.dumps(con)
    assert "someone" not in json.dumps(con)


def test_control_file_ingestion(tmp_path, client):
    client()
    path = opaque(tmp_path, control_file())
    assert find_supported_ingestor(path, DSID, file_name="set_control.CON")[1] == "GCControlFileIngestor"
    packet = parse(path, DSID, "GCControlFileIngestor", file_name="set_control.CON")
    assert list(packet.scientific_metadata["gc_control_files"]) == ["set_control.CON"]
    assert packet.dataset_fields["measurement"] == "Gas Chromatography"


def test_rejects_con_files_from_other_software(tmp_path):
    path = opaque(tmp_path, "[section]\r\nkey=value\r\n")
    assert not GCControlFileIngestor(file_to_upload=path, file_name="x.CON", unique_id="x").is_file_supported()


# results log

def test_log_without_control_file_keeps_the_summary(tmp_path, client):
    client()
    packet = parse(opaque(tmp_path, results_log("FID")), DSID, "GCLogIngestor", file_name="set_FID.LOG")
    block = packet.scientific_metadata["FID"]
    assert sorted(block) == ["carrier_gas", "first_injection_timestamp", "injection_count",
                             "injection_volume_uL", "last_injection_timestamp", "log_file",
                             "product_gas_flow_rate_sccm"]
    assert block["injection_count"] == 2
    assert block["first_injection_timestamp"] == "2026-09-24T10:00:00"


def test_log_names_its_columns_from_the_ingested_control_file(tmp_path, client):
    client(ingested_control(tmp_path))
    packet = parse(opaque(tmp_path, results_log("FID")), DSID, "GCLogIngestor", file_name="set_FID.LOG")
    block = packet.scientific_metadata["FID"]

    assert block["control_file"] == "set_control.CON"
    assert block["control_file_channel"] == 1
    assert block["columns"]["header"] == ["Control file"]
    assert block["header_values"] == {"Control file": [CON_PATH]}
    assert block["injections"] == {"run": ["set_FID01.CHR", "set_FID02.CHR"],
                                   "timestamp": ["2026-09-24T10:00:00", "2026-09-24T10:08:30"]}
    # arrays line up with the injections; a compound missing from an injection is None
    assert block["compounds"]["CO"]["Area"] == [0.0, None]
    assert block["compounds"]["CH4"]["Area"] == [16.829, 17.5]
    assert block["compounds"]["CH4"]["Retention"] == [1.55, 1.56]
    # the all-empty Units column is dropped
    assert "Units" not in block["compounds"]["CH4"]
    # the summary is still there
    assert block["injection_count"] == 2
    json.dumps(packet.scientific_metadata, allow_nan=False)


def test_tcd_log_uses_channel_1_layout_when_flagged(tmp_path, client):
    client(ingested_control(tmp_path))
    packet = parse(opaque(tmp_path, results_log("TCD")), DSID, "GCLogIngestor", file_name="set_TCD.LOG")
    block = packet.scientific_metadata["TCD"]
    assert block["control_file_channel"] == 2
    assert block["compounds"]["CH4"]["Height"] == [4.623, 4.7]


def test_log_matches_control_file_by_its_control_file_column(tmp_path, client):
    # the control file does not name this log, but the rows name the control file
    client(ingested_control(tmp_path, log_1="other.LOG", log_2="other2.LOG"))
    packet = parse(opaque(tmp_path, results_log("TCD")), DSID, "GCLogIngestor", file_name="renamed.LOG")
    block = packet.scientific_metadata["TCD"]
    assert block["control_file"] == "set_control.CON"
    # matched by INSTRUMENT, preferring the active channel 2 over inactive channel 3
    assert block["control_file_channel"] == 2


def test_older_log_format_falls_back_to_the_summary(tmp_path, client):
    # logs written before the control-file column existed do not fit the layout
    client(ingested_control(tmp_path))
    packet = parse(opaque(tmp_path, results_log("FID", control=None)), DSID, "GCLogIngestor",
                   file_name="set_FID.LOG")
    block = packet.scientific_metadata["FID"]
    assert "compounds" not in block
    assert block["injection_count"] == 2


def test_non_mfid_dataset_skips_the_control_file_lookup(tmp_path):
    # no client is installed, so any lookup would fail
    packet = parse(opaque(tmp_path, results_log("FID")), "xxx", "GCLogIngestor", file_name="set_FID.LOG")
    assert "compounds" not in packet.scientific_metadata["FID"]


# chromatogram

def test_chromatogram_ingestion(tmp_path, client):
    client()
    path = opaque(tmp_path, chromatogram())
    assert find_supported_ingestor(path, DSID, file_name="set_FID01.ASC")[1] == "GCChromatogramIngestor"
    packet = parse(path, DSID, "GCChromatogramIngestor", file_name="set_FID01.ASC")
    entry = packet.scientific_metadata["gc_chromatograms"]["set_FID01.ASC"]

    assert entry["header"]["DESCRIPTION"] == "FID-CH1"
    assert entry["header"]["CARRIER"] == "HELIUM AT 5 PSI"
    assert entry["n_points"] == 50
    assert entry["sample_rate_hz"] == 5.0
    assert entry["duration_min"] == pytest.approx(50 / 5 / 60)
    assert entry["integration_point_count"] == 2
    assert entry["acquired"] == "2026-01-06T13:58:20"
    assert entry["detector"] == "FID"
    assert packet.dataset_fields["timestamp"] == "2026-01-06T13:58:20"
    assert len(packet.thumbnails) == 1
    assert packet.thumbnails[0]["caption"] == "set_FID01 (FID-CH1)"


def test_rejects_asc_files_from_other_software(tmp_path):
    path = opaque(tmp_path, "x,y\r\n1,2\r\n3,4\r\n")
    assert not GCChromatogramIngestor(file_to_upload=path, file_name="data.asc", unique_id="x").is_file_supported()


def test_columns_resolve_unknown_indices():
    channels = {1: {"PRINT FIELDS": "F0,64"}}
    assert resolve_columns(channels, 1, use_channel_1=False)["peak"] == ["Component", "Unknown (64)"]


# re-ingesting a replaced file

def grown_log(detector, runs):
    rows = [log_line(f"set_{detector}{i:02d}.CHR", "9/24/2026", f"10:{i:02d}:00",
                     [("CH4", 0.86, 1.55, 10.0 + i, 4.0, 200.0)])
            for i in range(1, runs + 1)]
    return BOM + "".join(row + "\r\r\n" for row in rows)


def test_reingesting_a_grown_log_replaces_its_own_block(tmp_path, client):
    control = ingested_control(tmp_path)
    set_client(SimpleNamespace(datasets=FakeDatasets()))
    first = parse(opaque(tmp_path, grown_log("FID", 2), "v1"), DSID, "GCLogIngestor",
                  file_name="set_FID.LOG").scientific_metadata
    set_client(None)
    first.update(control)

    # what the dataset holds after the first ingestion, plus uploader and hand-entered values
    stored = json.loads(json.dumps(first))
    stored["FID"]["carrier_gas"] = "Ar"
    stored["TCD"] = {"log_file": "set_TCD.LOG", "injection_count": 5}
    stored["log_preview"] = {"FID": {"injection_count": 2}}
    stored["gc_set"] = {"name": "set"}
    client(stored)

    packet = parse(opaque(tmp_path, grown_log("FID", 3), "v2"), DSID, "GCLogIngestor",
                   file_name="set_FID.LOG")
    md = packet.scientific_metadata
    assert md["FID"]["injection_count"] == 3
    assert md["FID"]["last_injection_timestamp"] == "2026-09-24T10:03:00"
    assert md["FID"]["injections"]["run"] == ["set_FID01.CHR", "set_FID02.CHR", "set_FID03.CHR"]
    assert md["FID"]["compounds"]["CH4"]["Area"] == [11.0, 12.0, 13.0]
    # a value entered by hand where the parse only has a placeholder is kept
    assert md["FID"]["carrier_gas"] == "Ar"
    # everything this log does not own is untouched
    assert md["TCD"] == {"log_file": "set_TCD.LOG", "injection_count": 5}
    assert md["log_preview"] == {"FID": {"injection_count": 2}}
    assert md["gc_set"] == {"name": "set"}
    assert md["gc_control_files"] == control["gc_control_files"]


def test_reingesting_a_replaced_chromatogram_replaces_only_its_entry(tmp_path, client):
    client({"gc_chromatograms": {
        "set_FID01.ASC": {"n_points": 10, "header": {"SAMPLE": "old"}},
        "set_FID02.ASC": {"n_points": 99},
    }})
    packet = parse(opaque(tmp_path, chromatogram(points=60)), DSID, "GCChromatogramIngestor",
                   file_name="set_FID01.ASC")
    entries = packet.scientific_metadata["gc_chromatograms"]
    assert entries["set_FID01.ASC"]["n_points"] == 60
    assert entries["set_FID01.ASC"]["header"]["SAMPLE"] == "RUN1"
    assert entries["set_FID02.ASC"] == {"n_points": 99}


def test_reingesting_a_replaced_control_file_replaces_its_entry(tmp_path, client):
    client({"gc_control_files": {"set_control.CON": {"print_use_channel_1": False,
                                                     "channels": {"9": {"ACTIVE": "1"}}},
                                 "other.CON": {"channels": {}}}})
    packet = parse(opaque(tmp_path, control_file()), DSID, "GCControlFileIngestor",
                   file_name="set_control.CON")
    controls = packet.scientific_metadata["gc_control_files"]
    assert controls["set_control.CON"]["print_use_channel_1"] is True
    assert "9" not in controls["set_control.CON"]["channels"]
    assert controls["other.CON"] == {"channels": {}}


# peak area thumbnail

def test_log_with_control_file_gets_a_peak_area_thumbnail(tmp_path, client):
    client(ingested_control(tmp_path))
    packet = parse(opaque(tmp_path, results_log("FID")), DSID, "GCLogIngestor", file_name="set_FID.LOG")
    assert [t["caption"] for t in packet.thumbnails] == ["set_FID: FID peak area vs time"]
    assert packet.thumbnails[0]["replace"] is True


def test_log_without_control_file_gets_no_thumbnail(tmp_path, client):
    client()
    packet = parse(opaque(tmp_path, results_log("FID")), DSID, "GCLogIngestor", file_name="set_FID.LOG")
    assert packet.thumbnails == []


def push_thumbnails(thumbnails, existing):
    from unittest.mock import MagicMock
    from crucible_ingestion.data_ingestion import push_packet
    from crucible_ingestion.packet import IngestionPacket
    mock = MagicMock()
    mock.datasets.update.return_value = {"unique_id": DSID}
    mock.datasets.get_thumbnails.return_value = existing
    set_client(mock)
    try:
        push_packet(IngestionPacket(unique_id=DSID, ingestion_class="GCLogIngestor",
                                    dataset_fields={}, scientific_metadata={},
                                    thumbnails=thumbnails))
    finally:
        set_client(None)
    return mock.datasets


def test_replaceable_thumbnail_updates_the_existing_one():
    datasets = push_thumbnails(
        [{"thumbnail": "dGVzdA==", "caption": "set_FID: FID peak area vs time", "replace": True}],
        [{"id": 7, "thumbnail_name": "set_FID: FID peak area vs time"},
         {"id": 8, "thumbnail_name": "other"}])
    datasets.update_thumbnail.assert_called_once_with(DSID, 7, image="dGVzdA==")
    datasets.add_thumbnail.assert_not_called()


def test_replaceable_thumbnail_is_added_when_none_exists():
    datasets = push_thumbnails(
        [{"thumbnail": "dGVzdA==", "caption": "set_FID: FID peak area vs time", "replace": True}],
        [{"id": 8, "thumbnail_name": "other"}])
    datasets.add_thumbnail.assert_called_once_with(DSID, "dGVzdA==", "set_FID: FID peak area vs time")
    datasets.update_thumbnail.assert_not_called()


def test_ordinary_thumbnails_are_still_added_without_a_lookup():
    datasets = push_thumbnails([{"thumbnail": "dGVzdA==", "caption": "spectrum"}],
                               [{"id": 7, "thumbnail_name": "spectrum"}])
    datasets.add_thumbnail.assert_called_once_with(DSID, "dGVzdA==", "spectrum")
    datasets.get_thumbnails.assert_not_called()
    datasets.update_thumbnail.assert_not_called()
