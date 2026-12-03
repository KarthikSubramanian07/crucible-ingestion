import logging
import re
import statistics
from datetime import datetime as dt
from io import BytesIO
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt

from .crucible_ingestor import CrucibleDatasetIngestor

logger = logging.getLogger(__name__)

ENCODING = 'latin-1'

TIME_COLUMN = 'time/s'
CURRENT_COLUMN = 'I/mA'
POTENTIAL_COLUMN = 'Ewe/V'
# EC-Lab writes averaged values as '<I>/mA' and '<Ewe>/V' in some techniques
CURRENT_COLUMNS = (CURRENT_COLUMN, '<I>/mA')
POTENTIAL_COLUMNS = (POTENTIAL_COLUMN, '<Ewe>/V')
CYCLE_COLUMN = 'cycle number'
RE_Z_COLUMN = 'Re(Z)/Ohm'
MINUS_IM_Z_COLUMN = '-Im(Z)/Ohm'
TRACE_COLUMNS = {TIME_COLUMN, CYCLE_COLUMN, RE_Z_COLUMN, MINUS_IM_Z_COLUMN,
                 *CURRENT_COLUMNS, *POTENTIAL_COLUMNS}

TIMESTAMP_FORMATS = ('%m/%d/%Y %H:%M:%S.%f', '%m/%d/%Y %H:%M:%S')


def _blank_to_none(value):
    return value if value else None


def _leading_float(value):
    """Pull the number off a value written with its unit, e.g. '4.000 cm²'."""
    if not value:
        return None
    match = re.match(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', value.strip())
    return float(match.group()) if match else None


def _to_isoformat(value):
    for fmt in TIMESTAMP_FORMATS:
        try:
            return dt.strptime(value.strip(), fmt).isoformat()
        except (ValueError, AttributeError):
            continue
    return None


class BiologicMptIngestor(CrucibleDatasetIngestor):
    """Bio-Logic EC-Lab ASCII export.

    The header is three different shapes at once: 'key : value' lines, a
    fixed-width technique settings table, and bare statement lines. 
    """

    def is_file_supported(self):
        if not self.match_name.lower().endswith('.mpt'):
            return False
        try:
            with open(self.file_to_upload, encoding=ENCODING) as f:
                first_line = f.readline().strip()
        except OSError:
            return False
        
        return first_line == 'EC-Lab ASCII FILE'

    def _read_file(self):
        with open(self.file_to_upload, encoding=ENCODING) as f:
            lines = f.read().splitlines()

        match = re.search(r'(\d+)', lines[1])
        if not match:
            raise ValueError(f'{self.file_to_upload} has no header line count on line 2')
        header_length = int(match.group(1))
        return lines[:header_length - 1], lines[header_length - 1], lines[header_length:]

    def _parse_header(self, header_lines):
        fields, settings, notes = {}, {}, []
        for line in header_lines[2:]:
            stripped = line.strip()
            if not stripped:
                continue
            # ' : ' separates a key from its value. A bare ':' does not, because
            # settings rows carry colons inside the key, as in 'ti (h:m:s)'.
            if ' : ' in stripped or stripped.endswith(' :'):
                key, _, value = stripped.partition(':')
                fields[key.strip()] = _blank_to_none(value.strip())
                continue
            parts = [part.strip() for part in re.split(r'\s{2,}', stripped) if part.strip()]
            if len(parts) == 1:
                notes.append(stripped)
            elif len(parts) == 2:
                settings[parts[0]] = parts[1]
            else:
                settings[parts[0]] = parts[1:]
        return fields, settings, notes

    def _read_trace(self, column_line, data_lines):
        """Read the measured columns. Used for point counts and the thumbnail
        only; the values themselves are not written to scientific_metadata."""
        columns = [name.strip() for name in column_line.split('\t') if name.strip()]
        wanted = TRACE_COLUMNS
        trace = {name: [] for name in columns if name in wanted}
        for line in data_lines:
            if not line.strip():
                continue
            values = line.split('\t')
            for name, value in zip(columns, values):
                if name in trace:
                    try:
                        trace[name].append(float(value))
                    except ValueError:
                        trace[name].append(None)
        return columns, trace

    def get_scientific_metadata(self):
        header_lines, column_line, data_lines = self._read_file()
        fields, settings, notes = self._parse_header(header_lines)
        columns, trace = self._read_trace(column_line, data_lines)

        times = [t for t in trace.get(TIME_COLUMN, []) if t is not None]
        intervals = [b - a for a, b in zip(times, times[1:])]

        self.scientific_metadata = {
            'technique': next((line.strip() for line in header_lines[2:] if line.strip()), None),
            'device': fields.get('Device'),
            'channel': fields.get('Run on channel'),
            'software': next((n for n in notes if n.startswith('EC-Lab for windows')), None),
            'acquisition_started_on': _to_isoformat(fields.get('Acquisition started on')),
            'technique_started_on': _to_isoformat(fields.get('Technique started on')),
            'acquisition_started_on_raw': fields.get('Acquisition started on'),
            'saved_file': fields.get('File'),
            'saved_directory': fields.get('Directory'),
            'host': fields.get('Host'),

            'potential_control': fields.get('Potential control'),
            'electrode_connection': fields.get('Electrode connection'),
            'anode_material': fields.get('Anode material'),
            'cathode_material': fields.get('Cathode material'),
            'electrolyte': fields.get('Electrolyte'),
            'initial_state': fields.get('Initial state'),
            'comments': fields.get('Comments'),
            'electrode_surface_area_cm2': _leading_float(fields.get('Electrode surface area')),
            'ewe_control_range': fields.get('Ewe ctrl range'),
            'technique_settings': settings,
            'point_count': len(times),
            'duration_s': times[-1] if times else None,
            'sampling_interval_s': statistics.median(intervals) if intervals else None,

            # Present in the ISAAC CO2RR record but absent from this file. Ewe is
            # recorded against an unnamed reference, so converting it to V vs RHE
            # needs all three of the electrode fields below.
            'reference_electrode': None,
            'reference_electrode_potential_V_vs_SHE': None,
            #'electrolyte_pH': None,
            'ir_compensation_ohm': None,
            'cell_temperature_C': None,
        }

    def parse_measurement(self):
        self.measurement = self.scientific_metadata.get('technique')

    def parse_data_type(self):
        self.data_type = 'Electrochemistry Time Series'

    def parse_dataset_name(self):
        if self.dataset_name:
            return
        self.dataset_name = f'{Path(self.match_name).stem}'

    def parse_file_timestamp(self):
        if self.timestamp:
            return
        started = self.scientific_metadata.get('acquisition_started_on')
        if started:
            self.timestamp = started
        else:
            super().parse_file_timestamp()

    def get_thumbnails(self):
        """Plots chosen by technique, each named '<file stem>: <plot>' so they sort together.

        Chronoamperometry/potentiometry and other time series: current and potential
        against time. Cyclic and linear sweep voltammetry: current against potential,
        coloured by cycle. Impedance: a Nyquist plot. Missing columns mean fewer plots,
        never a failed ingestion. Re-ingesting the file replaces its plots.
        """
        self.thumbnails = []
        try:
            _, column_line, data_lines = self._read_file()
            _, trace = self._read_trace(column_line, data_lines)
        except Exception as err:
            logger.error(f'Failed to read EC trace for thumbnails: {err}')
            return

        def first(names):
            return next((trace[n] for n in names if trace.get(n)), None)

        times, cycles = trace.get(TIME_COLUMN), trace.get(CYCLE_COLUMN)
        currents, potentials = first(CURRENT_COLUMNS), first(POTENTIAL_COLUMNS)
        re_z, minus_im_z = trace.get(RE_Z_COLUMN), trace.get(MINUS_IM_Z_COLUMN)
        technique = self.scientific_metadata.get('technique') or 'unknown technique'
        kind = technique.lower()
        stem = Path(self.match_name).stem

        plots = []
        if any(k in kind for k in ('impedance', 'peis', 'geis')) and re_z and minus_im_z:
            plots.append(('Nyquist', lambda ax: self._nyquist(ax, re_z, minus_im_z)))
        elif ('voltammetry' in kind or 'sweep' in kind) and currents and potentials:
            plots.append(('current vs potential',
                          lambda ax: self._by_cycle(ax, potentials, currents, cycles)))
        else:
            if times and currents:
                plots.append(('current vs time',
                              lambda ax: self._vs_time(ax, times, currents, 'I (mA)', 'tab:blue')))
            if times and potentials:
                plots.append(('potential vs time',
                              lambda ax: self._vs_time(ax, times, potentials, 'Ewe (V)', 'tab:red')))

        for name, draw in plots:
            try:
                fig, ax = plt.subplots(figsize=(8, 4.5))
                draw(ax)
                ax.set_title(f'{stem}\n{technique}: {name}', fontsize='medium')
                buf = BytesIO()
                fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                plt.close(fig)
                buf.seek(0)
                self.add_thumbnail(Image.open(buf), f'{stem}: {name}', size=(500, 500), replace=True)
            except Exception as err:
                plt.close('all')
                logger.error(f'Failed to generate EC {name} thumbnail: {err}')

    @staticmethod
    def _points(xs, ys):
        pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
        return [x for x, _ in pairs], [y for _, y in pairs]

    def _vs_time(self, ax, times, values, label, color):
        x, y = self._points(times, values)
        span = x[-1] - x[0] if x else 0
        scale, unit = (3600, 'h') if span >= 2 * 3600 else (60, 'min') if span >= 120 else (1, 's')
        ax.plot([t / scale for t in x], y, color=color, linewidth=0.8)
        ax.set_xlabel(f'Time ({unit})')
        ax.set_ylabel(label)

    def _by_cycle(self, ax, potentials, currents, cycles):
        if cycles and any(c is not None for c in cycles):
            groups = {}
            for e, i, c in zip(potentials, currents, cycles):
                if e is not None and i is not None and c is not None:
                    groups.setdefault(int(c), ([], []))
                    groups[int(c)][0].append(e)
                    groups[int(c)][1].append(i)
            colors = plt.cm.viridis([k / max(len(groups) - 1, 1) for k in range(len(groups))])
            for color, (cycle, (e, i)) in zip(colors, sorted(groups.items())):
                ax.plot(e, i, color=color, linewidth=0.8, label=f'cycle {cycle}')
            if 1 < len(groups) <= 10:
                ax.legend(fontsize='small')
        else:
            e, i = self._points(potentials, currents)
            ax.plot(e, i, color='tab:blue', linewidth=0.8)
        ax.set_xlabel('Ewe (V)')
        ax.set_ylabel('I (mA)')

    def _nyquist(self, ax, re_z, minus_im_z):
        x, y = self._points(re_z, minus_im_z)
        ax.plot(x, y, marker='.', markersize=3, linewidth=0.6, color='tab:blue')
        ax.set_xlabel('Re(Z) (Ohm)')
        ax.set_ylabel('-Im(Z) (Ohm)')
        ax.set_aspect('equal', adjustable='datalim')
