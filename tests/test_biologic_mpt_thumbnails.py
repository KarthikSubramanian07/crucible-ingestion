"""BiologicMptIngestor thumbnails by technique, fully offline, with synthetic EC-Lab files."""
import math
from types import SimpleNamespace

import pytest

from crucible_ingestion.client import set_client
from crucible_ingestion.data_ingestion import parse


def mpt(technique, columns, rows):
    header = [
        "EC-Lab ASCII FILE",
        "Nb header lines : {n}",
        "",
        technique,
        "",
        "Run on channel : 1 (SN 1234)",
        "Acquisition started on : 11/18/2026 10:00:00.000",
    ]
    n = len(header) + 1  # the column line is the last header line
    header[1] = header[1].format(n=n)
    body = ["\t".join(columns)] + ["\t".join(f"{v:.6E}" for v in row) for row in rows]
    return ("\r\n".join(header + body) + "\r\n").encode("latin-1")


@pytest.fixture
def offline():
    set_client(SimpleNamespace(datasets=SimpleNamespace(get=lambda *a, **k: None,
                                                        list_files=lambda *a: [])))
    yield
    set_client(None)


def ingest(tmp_path, data, name="run_01_CA.mpt"):
    path = tmp_path / "f3a9c1e0"
    path.write_bytes(data)
    return parse(str(path), "xxx", "BiologicMptIngestor", file_name=name)


def captions(packet):
    return [t["caption"] for t in packet.thumbnails]


def test_chronoamperometry_plots_current_and_potential_vs_time(tmp_path, offline):
    rows = [(t * 60.0, 2.0 + t / 100, 1.0 + t / 50) for t in range(200)]
    packet = ingest(tmp_path, mpt("Chronoamperometry / Chronocoulometry",
                                  ["mode", "time/s", "Ewe/V", "I/mA"],
                                  [(2, t, e, i) for t, e, i in rows]))
    assert captions(packet) == ["run_01_CA: current vs time", "run_01_CA: potential vs time"]
    assert all(t["replace"] for t in packet.thumbnails)


def test_averaged_column_names_are_recognised(tmp_path, offline):
    rows = [(float(t), 1.0, 0.5) for t in range(50)]
    packet = ingest(tmp_path, mpt("Chronopotentiometry", ["time/s", "<Ewe>/V", "<I>/mA"], rows),
                    name="cp.mpt")
    assert captions(packet) == ["cp: current vs time", "cp: potential vs time"]


def test_cyclic_voltammetry_plots_current_vs_potential(tmp_path, offline):
    rows = []
    for cycle in (1, 2, 3):
        for k in range(40):
            e = -0.5 + k / 40
            rows.append((cycle * 100.0 + k, e, math.sin(e * 3) * cycle, float(cycle)))
    packet = ingest(tmp_path, mpt("Cyclic Voltammetry", ["time/s", "Ewe/V", "I/mA", "cycle number"], rows),
                    name="cv.mpt")
    assert captions(packet) == ["cv: current vs potential"]


def test_impedance_plots_nyquist(tmp_path, offline):
    rows = [(float(k), 10.0 + k, 5.0 * math.sin(k / 10), 0.1, 0.0) for k in range(60)]
    packet = ingest(tmp_path, mpt("Potentio Electrochemical Impedance Spectroscopy",
                                  ["time/s", "Re(Z)/Ohm", "-Im(Z)/Ohm", "Ewe/V", "I/mA"], rows),
                    name="peis.mpt")
    assert captions(packet) == ["peis: Nyquist"]


def test_other_technique_falls_back_to_what_exists(tmp_path, offline):
    rows = [(float(t), 0.3) for t in range(30)]
    packet = ingest(tmp_path, mpt("Open Circuit Voltage", ["time/s", "Ewe/V"], rows), name="ocv.mpt")
    assert captions(packet) == ["ocv: potential vs time"]


def test_no_plottable_columns_gives_no_thumbnail_and_no_failure(tmp_path, offline):
    rows = [(1.0, 2.0)] * 5
    packet = ingest(tmp_path, mpt("Cyclic Voltammetry", ["mode", "Ns"], rows), name="empty.mpt")
    assert packet.thumbnails == []
    assert packet.scientific_metadata["technique"] == "Cyclic Voltammetry"
