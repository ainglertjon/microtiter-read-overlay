"""Panel definitions, read from the JSON files in panels/ (see panels/README.md).

A mistake in a panel file could put an MIC on the wrong well, so every file is
checked when the app starts and a bad one stops it with a message naming the file.
"""
import json
import os
import re

PANEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'panels')
ROWS = 'ABCDEFGH'
COLS = 12
FAMILIES = ('Acinetobacter', 'Enterobacterales', 'Pseudomonas', 'Staph', 'Other')
SHARED = ('drugs.json', 'qc_ranges.json')       # not panels
_WELL = re.compile(r'^([A-Z][A-Z0-9-]*) (<=)?(\d+(?:\.\d+)?)$')
_KEYS = {'name', 'file_names', 'worksheet_names', 'family', 'mic_decreases', 'several_isolates',
         'plate', 'breakpoints', 'notes'}


class PanelError(ValueError):
    """A panel file that can't be used; the message says which file and why."""


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _names(v):
    return isinstance(v, list) and v and all(isinstance(n, str) and n.strip() for n in v)


def _whole(rule):
    """8.0 -> 8: breakpoints are matched against the text of the well labels."""
    return {k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in rule.items()}


def _check_series(plate, down, fail):
    """Concentrations must fall in the stated direction within each run of wells."""
    grid = {(r, c): plate[r][c] for r in range(8) for c in range(COLS)}
    step = (1, 0) if down else (0, 1)
    for (r, c), text in grid.items():
        a, b = _WELL.match(text), _WELL.match(grid.get((r + step[0], c + step[1]), ''))
        if a and b and a[1] == b[1] and float(b[3]) >= float(a[3]):
            fail(f"{a[1]} doesn't decrease from {ROWS[r]}{c + 1} ({text}) to "
                 f"{ROWS[r + step[0]]}{c + step[1] + 1} ({b[0]})")


def _check_breakpoints(bps, wells, fail):
    if not isinstance(bps, dict):
        fail('"breakpoints" must list drugs')
    for drug, rules in bps.items():
        if drug not in wells:
            fail(f'breakpoint for {drug}, which is not on the plate')
        for rule in rules if isinstance(rules, list) else [rules]:
            if not isinstance(rule, dict) or not {'upper', 'lower'} <= set(rule) <= {'upper', 'lower', 'organisms'}:
                fail(f'{drug} breakpoint needs "upper" and "lower" (null for none), and optionally "organisms"')
            up, lo = rule['upper'], rule['lower']
            if any(v is not None and not _number(v) for v in (up, lo)):
                fail(f'{drug} breakpoints must be numbers or null')
            if up is not None and lo is not None and lo >= up:
                fail(f'{drug} "lower" ({lo}) must be below "upper" ({up})')
            # The lines are drawn on a well's edge, so a value between two wells would
            # draw nothing. Beyond the end of the series is fine: the line goes on the edge.
            exact = [v for v, at_most in wells[drug] if not at_most]
            values = [v for v, _ in wells[drug]]
            if up is not None and up not in exact and up <= max(values):
                fail(f'{drug} "upper" ({up}) is not a concentration on the plate')
            if lo is not None and lo not in values and lo >= min(values):
                fail(f'{drug} "lower" ({lo}) is not a concentration on the plate')
            if 'organisms' in rule and not _names(rule['organisms']):
                fail(f'{drug} "organisms" must be a list of names')


def parse_panel(data, source, known_drugs=None):
    """Check one panel file's contents and return the panel as the app uses it."""
    def fail(why):
        raise PanelError(f'{source}: {why}')

    if not isinstance(data, dict):
        fail('must hold one panel in { }')
    if set(data) - _KEYS:
        fail(f'unknown setting "{sorted(set(data) - _KEYS)[0]}"')
    for key in ('name', 'family', 'mic_decreases', 'plate'):
        if key not in data:
            fail(f'"{key}" is missing')
    if not isinstance(data['name'], str) or not data['name'].strip():
        fail('"name" must be text')
    if data['family'] not in FAMILIES:
        fail(f'"family" must be one of: {", ".join(FAMILIES)}')
    if data['mic_decreases'] not in ('left to right', 'top to bottom'):
        fail('"mic_decreases" must be "left to right" or "top to bottom"')
    for key in ('file_names', 'worksheet_names'):
        if key in data and not _names(data[key]):
            fail(f'"{key}" must be a list of names')
    if not isinstance(data.get('several_isolates', False), bool):
        fail('"several_isolates" must be true or false')
    if not isinstance(data['plate'], dict) or sorted(data['plate']) != list(ROWS):
        fail('"plate" must have rows A to H')
    plate = []
    for row in ROWS:
        wells = data['plate'][row]
        if not isinstance(wells, list) or len(wells) != COLS:
            fail(f'row {row} must have {COLS} wells, has {len(wells) if isinstance(wells, list) else 0}')
        for i, w in enumerate(wells):
            if w not in ('', 'GC', 'NC') and not (isinstance(w, str) and _WELL.match(w)):
                fail(f'well {row}{i + 1} is "{w}"; use "DRUG 8", "DRUG <=0.5", "GC", "NC" or ""')
        plate.append(wells)
    flat = [w for r in plate for w in r]
    for control in ('GC', 'NC'):
        if flat.count(control) != 1:
            fail(f'needs exactly one {control} well, has {flat.count(control)}')
    drugs = {}
    for m in filter(None, map(_WELL.match, flat)):
        drugs.setdefault(m[1], []).append((float(m[3]), bool(m[2])))
        if m[3] != f'{float(m[3]):g}':
            fail(f'write "{m[0]}" as "{m[1]} {m[2] or ""}{float(m[3]):g}"')
    if not drugs:
        fail('no drug wells')
    unknown = set(drugs) - set(known_drugs) if known_drugs is not None else ()
    if unknown:
        fail(f'{sorted(unknown)[0]} is not in drugs.json')
    down = data['mic_decreases'] == 'top to bottom'
    _check_series(plate, down, fail)
    _check_breakpoints(data.get('breakpoints', {}), drugs, fail)
    if data.get('several_isolates') and (down or len(drugs) != 1):
        fail('"several_isolates" needs one drug, with one isolate per row, read left to right')
    return {
        'source': source,
        'name': data['name'],
        'file_names': data.get('file_names', [data['name']]),
        'worksheet_names': data.get('worksheet_names', [data['name']]),
        'family': data['family'],
        'down': down,
        'several_isolates': data.get('several_isolates', False),
        # column -> label per row; the leading space is part of how labels are drawn
        'labels': {c: [f' {plate[r][c]}' if plate[r][c] else '' for r in range(8)] for c in range(COLS)},
        'breakpoints': {d: [_whole(r) for r in v] if isinstance(v, list) else _whole(v)
                        for d, v in data.get('breakpoints', {}).items()},
    }


def _read(path):
    def no_repeats(pairs):
        seen = set()
        for k, _ in pairs:
            if k in seen:
                raise PanelError(f'{os.path.basename(path)}: "{k}" appears twice')
            seen.add(k)
        return dict(pairs)
    try:
        with open(path, encoding='utf-8-sig') as f:
            return json.load(f, object_pairs_hook=no_repeats)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        where = f' (line {e.lineno})' if isinstance(e, json.JSONDecodeError) else ''
        raise PanelError(f'{os.path.basename(path)}: not valid JSON{where}: {getattr(e, "msg", e)}') from None
    except OSError as e:
        raise PanelError(f'{os.path.basename(path)}: {e.strerror}') from None


def load_drugs(folder=PANEL_DIR):
    """({code: full name}, {worksheet spelling: code}) from drugs.json."""
    data = _read(os.path.join(folder, 'drugs.json'))
    names, spellings = {}, {}
    for code, d in data.items():
        if not isinstance(d, dict) or not isinstance(d.get('name'), str) or not isinstance(d.get('worksheet', []), list):
            raise PanelError(f'drugs.json: {code} needs a "name" and, optionally, a "worksheet" list')
        names[code] = d['name']
        for s in d.get('worksheet', []):
            key = re.sub(r'[^a-z]', '', str(s).lower())
            if spellings.get(key, code) != code:
                raise PanelError(f'drugs.json: "{s}" is listed for both {spellings[key]} and {code}')
            spellings[key] = code
    return names, spellings


def load_qc_ranges(folder=PANEL_DIR, known_drugs=None):
    """{drug: {strain: (low, high)}} from qc_ranges.json."""
    out = {}
    for drug, strains in _read(os.path.join(folder, 'qc_ranges.json')).items():
        if known_drugs is not None and drug not in known_drugs:
            raise PanelError(f'qc_ranges.json: {drug} is not in drugs.json')
        out[drug] = {}
        for strain, r in strains.items() if isinstance(strains, dict) else [('?', None)]:
            if not (isinstance(r, list) and len(r) == 2 and all(map(_number, r)) and r[0] <= r[1]):
                raise PanelError(f'qc_ranges.json: {drug}, {strain} must be [low, high]')
            out[drug][strain] = tuple(r)
    return out


def load_panels(folder=PANEL_DIR, known_drugs=None):
    panels, owner = [], {}
    try:
        files = sorted(os.listdir(folder))
    except OSError as e:
        raise PanelError(f'{folder}: {e.strerror}') from None
    for f in files:
        if not f.lower().endswith('.json') or f in SHARED:
            continue
        p = parse_panel(_read(os.path.join(folder, f)), f, known_drugs)
        for n in p['file_names'] + [p['name']]:
            if owner.setdefault(n.lower(), f) != f:
                raise PanelError(f'{f}: the name "{n}" is already used by {owner[n.lower()]}')
        panels.append(p)
    if not panels:
        raise PanelError(f'no panel files in {folder}')
    for p in panels:
        for n in p['worksheet_names']:
            # photos are named with the worksheet's panel name, so it must lead back here
            if find_panel(n, panels) is not p:
                raise PanelError(f'{p["source"]}: worksheet name "{n}" must contain one of its "file_names"'
                                 ' (and no longer name from another panel)')
    return panels


def find_panel(file_name, panels):
    """The panel named in an image file name. The longest name wins, so
    'My Panel_v2' can have its own file beside 'My Panel'."""
    hits = [(len(n), p) for p in panels for n in p['file_names'] if n in (file_name or '')]
    return max(hits, key=lambda h: h[0])[1] if hits else None
