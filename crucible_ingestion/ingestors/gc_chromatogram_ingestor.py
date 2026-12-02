import logging
import re
from datetime import datetime as dt
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from .crucible_ingestor import CrucibleDatasetIngestor
from .sri_gc import RUN_NAME, parse_keyed_lines, read_lines

logger = logging.getLogger(__name__)

TRACE_LINE = re.compile(r'^\s*-?\d+(\.\d+)?(\s*,\s*-?\d+(\.\d+)?)*\s*$')


def parse_chromatogram(lines):
    """Header settings, the trace's first column, and the integration-point count."""
    header, rest = parse_keyed_lines(lines)
    signal, integration_points, other = [], 0, 0
    for line in rest:
        if line.startswith('IPOINT='):
            integration_points += 1
        elif TRACE_LINE.match(line):
            signal.append(float(line.split(',')[0]))
        else:
            other += 1
    if other:
        logger.warning(f'skipped {other} chromatogram lines that are neither trace nor IPOINT')
    return header, signal, integration_points


def parse_rate_hz(rate):
    match = re.match(r'^\s*([\d.]+)\s*Hz\s*$', rate or '', re.IGNORECASE)
    return float(match.group(1)) if match else None


def parse_acquired(date, time):
    """PeakSimple writes dates as ' 1- 6-2026' (month-day-year, space padded)."""
    parts = re.findall(r'\d+', date or '')
    if len(parts) != 3:
        return None
    try:
        return dt.strptime(f"{'/'.join(parts)} {(time or '').strip()}", '%m/%d/%Y %H:%M:%S')
    except ValueError:
        return None


class GCChromatogramIngestor(CrucibleDatasetIngestor):
    """SRI PeakSimple chromatogram export (.ASC): header metadata and a trace thumbnail.

    Each .ASC is one injection (named after its run, <run>.CHR -> <run>.ASC), so the
    metadata is keyed by file name and several chromatograms can share one dataset.
    """
    description = ('SRI PeakSimple gas chromatogram export (.ASC): run header metadata and '
                   'a thumbnail of the detector trace.')
    file_extensions = ('.asc',)

    def is_file_supported(self):
        # .asc is used by many instruments, so require PeakSimple's chromatogram header
        if not self.match_name.lower().endswith('.asc'):
            return False
        try:
            header, signal, _ = parse_chromatogram(read_lines(self.file_to_upload))
        except OSError:
            return False
        if header.get('TYPE', '').upper() != 'CHROM' or not signal:
            return False
        self._parsed = header, signal
        return True

    def _chromatogram(self):
        if not hasattr(self, '_parsed'):
            header, signal, _ = parse_chromatogram(read_lines(self.file_to_upload))
            self._parsed = header, signal
        return self._parsed

    def get_scientific_metadata(self):
        header, signal, integration_points = parse_chromatogram(read_lines(self.file_to_upload))
        self._parsed = header, signal
        rate = parse_rate_hz(header.get('RATE'))
        acquired = parse_acquired(header.get('DATE'), header.get('TIME'))
        run = RUN_NAME.search(f'{Path(self.match_name).stem}.CHR')
        entry = {
            'header': header,
            'n_points': len(signal),
            'sample_rate_hz': rate,
            'duration_min': len(signal) / rate / 60 if rate else None,
            'integration_point_count': integration_points,
            'acquired': acquired.isoformat() if acquired else None,
            'detector': run.group(1).upper() if run else None,
        }
        self.scientific_metadata = {
            'technique': 'gas chromatography',
            'gc_chromatograms': {Path(self.match_name).name: entry},
        }

    def owned_metadata_paths(self):
        return [('gc_chromatograms', Path(self.match_name).name)]

    def parse_measurement(self):
        self.measurement = 'Gas Chromatography'

    def parse_data_type(self):
        self.data_type = 'GC Chromatogram'

    def parse_file_timestamp(self):
        if self.timestamp:
            return
        header, _ = self._chromatogram()
        acquired = parse_acquired(header.get('DATE'), header.get('TIME'))
        if acquired:
            self.timestamp = acquired.isoformat()
        else:
            super().parse_file_timestamp()

    def get_thumbnails(self):
        self.thumbnails = []
        try:
            header, signal = self._chromatogram()
            rate = parse_rate_hz(header.get('RATE'))
            x = [i / rate / 60 for i in range(len(signal))] if rate else list(range(len(signal)))
            name = Path(self.match_name).stem
            description = header.get('DESCRIPTION')
            title = f'{name} ({description})' if description else name

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(x, signal, color='tab:blue', linewidth=0.8)
            ax.set_xlabel('Retention time (min)' if rate else 'Sample index')
            ax.set_ylabel('Detector signal')
            ax.set_title(title)
            buf = BytesIO()
            fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            buf.seek(0)
            self.add_thumbnail(Image.open(buf), title, size=(500, 500), replace=True)
        except Exception as err:
            logger.error(f'Failed to generate GC chromatogram thumbnail: {err}')
