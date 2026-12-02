import logging
from pathlib import Path

from .crucible_ingestor import CrucibleDatasetIngestor
from .sri_gc import (CHANNEL_SETTINGS, GLOBAL_SETTINGS, channel_settings, parse_keyed_lines,
                     read_lines, resolve_columns)

logger = logging.getLogger(__name__)


def parse_control_file(lines):
    """Summarize a PeakSimple control file: kept settings and each channel's log columns."""
    settings, _ = parse_keyed_lines(lines)
    use_channel_1 = settings.get('PRINT USE CHANNEL 1', '0').strip() == '1'
    by_channel = channel_settings(settings)
    channels = {}
    for number, values in sorted(by_channel.items()):
        channel = {key: values[key] for key in CHANNEL_SETTINGS if key in values}
        events = {key[len('EVENT '):-len(' DESCRIPTION')]: value
                  for key, value in values.items()
                  if key.startswith('EVENT ') and key.endswith(' DESCRIPTION') and value}
        if events:
            channel['event_descriptions'] = events
        channel['log_columns'] = resolve_columns(by_channel, number, use_channel_1)
        channels[str(number)] = channel
    return {
        'settings': {key: settings[key] for key in GLOBAL_SETTINGS if key in settings},
        'print_use_channel_1': use_channel_1,
        'channels': channels,
    }


class GCControlFileIngestor(CrucibleDatasetIngestor):
    """SRI PeakSimple control file (.CON).

    Stored per control file, so the results logs ingested into the same dataset can
    name their columns from it (see GCLogIngestor).
    """
    description = ('SRI PeakSimple gas chromatography control file: acquisition settings '
                   'and the column layout of each channel\'s results log.')
    file_extensions = ('.con',)

    def is_file_supported(self):
        if not self.match_name.lower().endswith('.con'):
            return False
        try:
            settings, _ = parse_keyed_lines(read_lines(self.file_to_upload))
        except OSError:
            return False
        return settings.get('TYPE', '').upper() == 'CONTROL' or any(
            key.startswith('CHANNEL ') and key.endswith(' PRINT FIELDS') for key in settings)

    def get_scientific_metadata(self):
        self.scientific_metadata = {
            'technique': 'gas chromatography',
            'gc_control_files': {
                Path(self.match_name).name: parse_control_file(read_lines(self.file_to_upload)),
            },
        }

    def owned_metadata_paths(self):
        return [('gc_control_files', Path(self.match_name).name)]

    def parse_measurement(self):
        self.measurement = 'Gas Chromatography'

    def parse_data_type(self):
        self.data_type = 'GC Peak Table'
