"""Shared parsing for SRI PeakSimple gas chromatography files.

PeakSimple writes three related text formats:

- the control file (.CON): "<KEY>=value" settings, including which fields each
  channel prints to its results log
- the results log (.LOG): one tab-separated line per injection, with no header row
- the chromatogram export (.ASC): "<KEY>=value" header followed by the trace

All three may start with a UTF-8 BOM and use CRLF, or "\r\r\n", line endings.
"""
import ntpath
import re

# PeakSimple print-field index -> (column name, printed once per row rather than once per
# compound). From SRI_GC_Column_Headers.csv in crucible-tem-upload-ui (07ddada).
SRI_PRINT_FIELDS = {
    0: ('Component', False),
    1: ('Number', False),
    2: ('Retention', False),
    3: ('Height', False),
    4: ('Area', False),
    5: ('Area %', False),
    6: ('External', False),
    7: ('Norm area %', False),
    8: ('Internal', False),
    9: ('Units', False),
    10: ('Internal w/o', False),
    11: ('Area(uVs)', False),
    12: ('Type', False),
    13: ('Shift', False),
    14: ('RSD', False),
    15: ('Total Plates', False),
    16: ('Cap factor', False),
    17: ('Asym 5%', False),
    18: ('Asym 10%', False),
    19: ('Width', False),
    20: ('Width 50%', False),
    21: ('Temperature', False),
    22: ('Resolution', False),
    23: ('Lab name', True),
    24: ('Client', True),
    25: ('Client ID', True),
    26: ('Collection date', True),
    27: ('Holding time', True),
    28: ('Analysis date', True),
    29: ('Method', True),
    30: ('Lab ID', True),
    31: ('Description', True),
    32: ('Column', True),
    33: ('Carrier', True),
    34: ('Temperature program', True),
    35: ('Events', True),
    36: ('Components', True),
    37: ('Control file', True),
    38: ('Data file', True),
    39: ('Sample', True),
    40: ('Operator', True),
    41: ('Comments', True),
    42: ('QC batch', True),
    43: ('Alarm', False),
    44: ('High value', False),
    45: ('Trailing 5%', False),
    46: ('Trailing 10%', False),
    47: ('Calc1', False),
    48: ('Calc2', False),
    49: ('Calc3', False),
    50: ('Calc4', False),
    51: ('Calc5', False),
    52: ('Calc6', False),
    53: ('Calc7', False),
    54: ('Calc8', False),
    55: ('Centroid', False),
    56: ('Channel', False),
    57: ('Matching signature', True),
    58: ('Matching score', True),
    59: ('TextCalc1', False),
    60: ('TextCalc2', False),
    61: ('Datalogger', False),
    62: ('Millivolts', False),
    63: ('DataloggerHiRange', False),
}

KEYED_LINE = re.compile(r'^<([^<>]+)>=(.*)$')
CHANNEL_KEY = re.compile(r'^CHANNEL (\d+) (.+)$')
RUN_NAME = re.compile(r'([A-Za-z]+)(\d+)\.CHR$', re.IGNORECASE)

# Settings worth keeping from a control file. Everything else is display, printing,
# email or FTP configuration (the latter two include credential fields).
GLOBAL_SETTINGS = ('TITLE', 'DATA FILE PATH', 'PRINT CHANNEL', 'PRINT USE CHANNEL 1')
CHANNEL_SETTINGS = ('ACTIVE', 'INSTRUMENT', 'RATE', 'TIME', 'FILE', 'POSTRUN LOG FILENAME',
                    'POSTRUN ADD RESULTS LOG', 'TEMP FILE', 'EVENT FILE', 'COMP FILE',
                    'ISOTEMP', 'LAB NAME', 'METHOD', 'COLUMN', 'CARRIER', 'SAMPLE',
                    'OPERATOR', 'CONDITIONS', 'PEAK SENS', 'BASE SENS', 'AREA REJECT')


def read_lines(path):
    """Non-blank lines of a PeakSimple text file, BOM and stray CRs removed."""
    with open(path, 'rb') as f:
        text = f.read().decode('utf-8-sig', errors='replace')
    return [line.rstrip('\r') for line in text.splitlines() if line.strip()]


def parse_keyed_lines(lines):
    """Split "<KEY>=value" lines from the rest. Returns (settings, other_lines)."""
    settings, other = {}, []
    for line in lines:
        match = KEYED_LINE.match(line)
        if match:
            settings[match.group(1).strip()] = match.group(2).strip()
        else:
            other.append(line)
    return settings, other


def windows_basename(path):
    """File name from a Windows or POSIX path, as PeakSimple records full paths."""
    return ntpath.basename(path.strip().strip('"'))


def parse_field_list(value):
    """'F37,0,61,2' -> [37, 0, 61, 2]; 'F' or '' -> []."""
    value = (value or '').strip()
    if value[:1].upper() == 'F':
        value = value[1:]
    return [int(part) for part in value.split(',') if part.strip().lstrip('-').isdigit()]


def channel_settings(settings):
    """Group 'CHANNEL n KEY' settings as {n: {KEY: value}}."""
    channels = {}
    for key, value in settings.items():
        match = CHANNEL_KEY.match(key)
        if match:
            channels.setdefault(int(match.group(1)), {})[match.group(2)] = value
    return channels


def resolve_columns(channels, channel, use_channel_1):
    """Column names a channel's results log uses, split into header and per-compound.

    With <PRINT USE CHANNEL 1>=1, every channel prints channel 1's field list (and its
    field-name overrides); otherwise each channel uses its own.
    """
    source = channels.get(1 if use_channel_1 else channel, {})
    fields = parse_field_list(source.get('PRINT FIELDS'))
    header, peak = [], []
    for index in fields:
        name, is_header = SRI_PRINT_FIELDS.get(index, (f'Unknown ({index})', False))
        override = source.get(f'PRINT FIELD {index:02d} OVERRIDE', '').strip()
        (header if is_header else peak).append(override or name)
    return {'print_fields': fields, 'header': header, 'peak': peak}


def parse_value(raw):
    """A log or header value as float, string, or None for empty."""
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if value == '':
        return None
    try:
        return float(value)
    except ValueError:
        return value


def split_log_row(line):
    """(run, detector, date, time, remaining fields), or None for a line that is no injection."""
    fields = line.lstrip('\ufeff').split('\t')
    if len(fields) < 3:
        return None
    run = fields[0].strip()
    match = RUN_NAME.search(run)
    if not match:
        return None
    return run, match.group(1).upper(), fields[1].strip(), fields[2].strip(), fields[3:]
