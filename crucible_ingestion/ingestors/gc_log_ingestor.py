import logging
import statistics
from collections import defaultdict
from datetime import datetime as dt
from io import BytesIO
from pathlib import Path

import requests
from crucible.utils.identifiers import is_mfid
from PIL import Image
import matplotlib.pyplot as plt

from ..client import get_client
from .crucible_ingestor import CrucibleDatasetIngestor
from .sri_gc import parse_value, read_lines, split_log_row, windows_basename

logger = logging.getLogger(__name__)


class GCLogIngestor(CrucibleDatasetIngestor):
    """Tab-delimited gas chromatography results log, one line per injection.

    The log is append-only across runs, so a single file can span days and more
    than one experiment. Which compounds appear varies line to line, because the
    peak table only lists components the software matched in that injection.

    The log has no header row: its columns are set by the PeakSimple control file
    (.CON). When a control file has already been ingested into the same dataset
    (GCControlFileIngestor), each detector block also gets the named columns and
    per-compound peak arrays. Without one, only the injection summary is stored.
    """
    description = ('SRI PeakSimple gas chromatography results log (.LOG), one line per '
                   'injection; peak tables are named from a control file in the same dataset.')
    file_extensions = ('.log',)

    def is_file_supported(self):
        if not self.match_name.lower().endswith('.log'):
            return False
        try:
            with open(self.file_to_upload, encoding='utf-8', errors='replace') as f:
                lines = [line for line in f.read().splitlines() if line.strip()]
        except OSError:
            return False

        # GC files should have min X cols; tab separated
        return bool(lines) and len(lines[0].split('\t')) > 3


    def _read_rows(self):
        """Return the injections in the log, skipping lines that do not fit."""
        lines = read_lines(self.file_to_upload)
        rows = [row for row in (self._parse_row(line) for line in lines) if row]
        skipped = len(lines) - len(rows)
        if skipped and rows:
            logger.warning(f'{self.file_to_upload}: skipped {skipped} unparseable '
                           f'lines of {len(lines)}')
        return rows

    def _parse_row(self, line):
        split = split_log_row(line)
        if split is None:
            return None
        run, detector, date, time, fields = split
        try:
            timestamp = dt.strptime(f'{date} {time}', '%m/%d/%Y %H:%M:%S')
        except ValueError:
            return None
        return {'run': run, 'detector': detector, 'timestamp': timestamp, 'fields': fields}


    def get_scientific_metadata(self):
        # One block per detector: the FID and TCD logs of a run are pushed to the
        # same dataset, and unprefixed keys would overwrite each other.
        rows = self._read_rows()
        by_detector = defaultdict(list)
        for row in rows:
            by_detector[row['detector']].append(row)

        self.scientific_metadata = {'technique': 'gas chromatography'}
        for detector, detector_rows in sorted(by_detector.items()):
            timestamps = [row['timestamp'] for row in detector_rows]
            block = {
                'log_file': Path(self.match_name).name,
                'injection_count': len(timestamps),
                'first_injection_timestamp': timestamps[0].isoformat(),
                'last_injection_timestamp': timestamps[-1].isoformat(),

                # Present in the ISAAC CO2RR record but absent from this file.
                'injection_volume_uL': None,
                'carrier_gas': None,
                'product_gas_flow_rate_sccm': None,
            }
            block.update(self._peak_tables(detector, detector_rows))
            self.scientific_metadata[detector] = block
        self._parsed_detectors = sorted(by_detector)

    def _existing_control_files(self):
        """Control files GCControlFileIngestor already stored on this dataset, by file name."""
        if not hasattr(self, '_control_files'):
            self._control_files = {}
            if self.unique_id and is_mfid(self.unique_id):
                try:
                    ds = get_client().datasets.get(self.unique_id, include_metadata=True)
                except requests.exceptions.HTTPError as err:
                    if err.response is None or err.response.status_code != 404:
                        raise
                    ds = None
                scimd = (ds or {}).get('scientific_metadata') or {}
                if isinstance(scimd, dict) and 'scientific_metadata' in scimd:
                    scimd = scimd['scientific_metadata'] or {}
                controls = scimd.get('gc_control_files') if isinstance(scimd, dict) else None
                if isinstance(controls, dict):
                    self._control_files = controls
        return self._control_files

    def _select_layout(self, detector, control_ref):
        """(control file name, channel, columns) for this log, or None.

        Prefers the channel whose POSTRUN LOG FILENAME names this log; otherwise the
        control file named in the rows (or the only one) and its channel for this
        detector.
        """
        controls = self._existing_control_files()
        log_name = Path(self.match_name).name.lower()
        for name, control in sorted(controls.items()):
            for channel, settings in sorted((control.get('channels') or {}).items()):
                if (settings.get('POSTRUN LOG FILENAME') or '').strip().lower() == log_name:
                    return name, channel, settings.get('log_columns')

        matching = [name for name in controls if control_ref and name.lower() == control_ref.lower()]
        if not matching and len(controls) == 1:
            matching = list(controls)
        if not matching:
            return None
        name = matching[0]
        channels = controls[name].get('channels') or {}
        # inactive channels can carry a stale INSTRUMENT label, so try active ones first
        by_activity = sorted(channels.items(), key=lambda item: (item[1].get('ACTIVE') != '1', int(item[0])))
        for channel, settings in by_activity:
            if detector in (settings.get('INSTRUMENT') or '').upper():
                return name, channel, settings.get('log_columns')
        if controls[name].get('print_use_channel_1') and '1' in channels:
            return name, '1', channels['1'].get('log_columns')
        return None

    @staticmethod
    def _control_ref(rows):
        """Control file named in the rows' first fields, if the log records one."""
        for row in rows[:5]:
            for field in row['fields'][:3]:
                name = windows_basename(field)
                if name.lower().endswith('.con'):
                    return name
        return None

    def _peak_tables(self, detector, rows):
        """Named columns and per-compound peak arrays, or {} without a usable control file."""
        layout = self._select_layout(detector, self._control_ref(rows))
        if layout is None or not layout[2]:
            return {}
        name, channel, columns = layout
        header, peak = columns.get('header') or [], columns.get('peak') or []
        if not peak:
            return {}

        fitting = [row for row in rows
                   if len(row['fields']) >= len(header)
                   and (len(row['fields']) - len(header)) % len(peak) == 0]
        if len(fitting) * 2 < len(rows):
            logger.warning(f'{self.match_name}: only {len(fitting)} of {len(rows)} {detector} '
                           f'injections fit the columns of {name} channel {channel}; '
                           f'storing the summary only')
            return {}
        if len(fitting) < len(rows):
            logger.warning(f'{self.match_name}: {len(rows) - len(fitting)} {detector} injections '
                           f'do not fit the columns of {name} channel {channel}; skipped')

        key_column = 'Component' if 'Component' in peak else None
        value_columns = [c for c in peak if c != key_column]
        header_values = {column: set() for column in header}
        compounds = {}
        for i, row in enumerate(fitting):
            fields = row['fields']
            for column, raw in zip(header, fields[:len(header)]):
                value = parse_value(raw)
                if value is not None:
                    header_values[column].add(value)
            groups = fields[len(header):]
            seen = defaultdict(int)
            for k in range(0, len(groups), len(peak)):
                values = dict(zip(peak, (parse_value(v) for v in groups[k:k + len(peak)])))
                compound = str(values.get(key_column) or f'peak {k // len(peak) + 1}')
                seen[compound] += 1
                if seen[compound] > 1:
                    compound = f'{compound} ({seen[compound]})'
                arrays = compounds.setdefault(
                    compound, {column: [None] * len(fitting) for column in value_columns})
                for column in value_columns:
                    arrays[column][i] = values.get(column)

        # an all-empty column (such as Units when none are set) carries nothing
        for arrays in compounds.values():
            for column in [c for c, values in arrays.items() if all(v is None for v in values)]:
                del arrays[column]

        return {
            'control_file': name,
            'control_file_channel': int(channel),
            'columns': {'header': header, 'peak': peak},
            'header_values': {column: sorted(values, key=str)
                              for column, values in header_values.items() if values},
            'injections': {
                'run': [row['run'] for row in fitting],
                'timestamp': [row['timestamp'].isoformat() for row in fitting],
            },
            'compounds': compounds,
        }


    def _detectors(self):
        return [key for key in self.scientific_metadata if key != 'technique']

    def owned_metadata_paths(self):
        # a re-ingested (grown) log replaces its own detector blocks; the other
        # detector's block, from the sibling log, is left alone
        return [(detector,) for detector in self._parsed_detectors]

    def parse_measurement(self):
        self.measurement = 'Gas Chromatography'

    def parse_data_type(self):
        self.data_type = 'GC Peak Table'

    def parse_dataset_name(self):
        if self.dataset_name:
            return
        self.dataset_name = f'{Path(self.match_name).stem}'

    def parse_file_timestamp(self):
        if self.timestamp:
            return
        self.timestamp = min(self.scientific_metadata[detector]['first_injection_timestamp']
                             for detector in self._detectors())

    def parse_keywords(self):
        self.keywords += self._detectors()
        super().parse_keywords()

    def get_thumbnails(self):
        """One plot per detector: each compound's peak area against time since the first injection.

        Needs the named peak arrays, so a log without a usable control file gets no thumbnail.
        The caption is unique to the log and detector, so re-ingesting a grown log updates
        its plot instead of adding another.
        """
        self.thumbnails = []
        for detector in self._parsed_detectors:
            block = self.scientific_metadata.get(detector) or {}
            compounds = block.get('compounds') or {}
            series = {name: arrays['Area'] for name, arrays in compounds.items()
                      if any(v is not None for v in arrays.get('Area') or [])}
            if not series:
                continue
            try:
                times = [dt.fromisoformat(t) for t in block['injections']['timestamp']]
                elapsed_s = [(t - times[0]).total_seconds() for t in times]
                in_hours = elapsed_s[-1] >= 2 * 3600
                x = [e / 3600 if in_hours else e / 60 for e in elapsed_s]

                fig, ax = plt.subplots(figsize=(8, 4.5))
                for name, areas in series.items():
                    # None (compound absent from an injection) becomes a gap, not a zero
                    y = [float('nan') if v is None else v for v in areas]
                    ax.plot(x, y, marker='.', markersize=4, linewidth=0.8, label=name)
                ax.set_xlabel(f"Time since first injection ({'h' if in_hours else 'min'})")
                ax.set_ylabel('Peak area')
                ax.legend(fontsize='small', ncol=2 if len(series) > 6 else 1)
                caption = f'{Path(self.match_name).stem}: {detector} peak area vs time'
                ax.set_title(caption)
                buf = BytesIO()
                fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                plt.close(fig)
                buf.seek(0)
                self.add_thumbnail(Image.open(buf), caption, size=(500, 500), replace=True)
            except Exception as err:
                logger.error(f'Failed to generate GC {detector} peak area thumbnail: {err}')
