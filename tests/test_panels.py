"""Panel files: a mistake in one must stop the app, and a new one must need no code."""
import copy
import json
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib  # noqa: E402

matplotlib.use = lambda *a, **k: None      # add_smart_grid asks for a desktop window
import add_smart_grid as A  # noqa: E402
import panels as P  # noqa: E402

NEW = {
    'name': 'Demo Strep Panel', 'family': 'Other', 'mic_decreases': 'left to right',
    'plate': {r: [''] * 12 for r in 'ABCDEFGH'},
    'breakpoints': {'LEV': {'upper': 8, 'lower': 2}},
}
NEW['plate']['B'] = ['LEV 16', 'LEV 8', 'LEV 4', 'LEV 2', 'LEV <=1'] + [''] * 7
NEW['plate']['H'] = [''] * 10 + ['GC', 'NC']


def changed(**kw):
    d = copy.deepcopy(NEW)
    for well, text in kw.pop('wells', {}).items():
        d['plate'][well[0]][int(well[1:]) - 1] = text
    d.update(kw)
    return d


def bp(**rule):
    return {'LEV': rule}


def test_the_new_panel_is_valid():
    assert P.parse_panel(NEW, 'new.json', {'LEV'})['labels'][0][1] == ' LEV 16'


@pytest.mark.parametrize('data, message', [
    (changed(wells={'B3': 'LEV 32'}), "LEV doesn't decrease from B2"),
    (changed(wells={'B3': 'LEV 8'}), "LEV doesn't decrease from B2"),
    (changed(mic_decreases='down'), 'mic_decreases'),
    (changed(wells={'B3': 'LEV'}), 'well B3 is "LEV"'),
    (changed(wells={'B3': 'LEV 4.0'}), 'as "LEV 4"'),
    (changed(wells={'B3': 'LVX 4'}), 'LVX is not in drugs.json'),
    (changed(wells={'A1': 'GC'}), 'exactly one GC well, has 2'),
    (changed(wells={'H12': ''}), 'exactly one NC well, has 0'),
    (changed(plate={'A': []}), 'rows A to H'),
    (changed(plate=dict(NEW['plate'], C=[''] * 11)), 'row C must have 12 wells, has 11'),
    (changed(family='Strep'), '"family" must be one of'),
    (changed(breakpoint={}), 'unknown setting "breakpoint"'),
    (changed(breakpoints={'VAN': {'upper': 8, 'lower': 2}}), 'VAN, which is not on the plate'),
    (changed(breakpoints=bp(upper=2, lower=8)), 'must be below "upper"'),
    (changed(breakpoints=bp(upper=6, lower=2)), '"upper" (6) is not a concentration'),
    (changed(breakpoints=bp(upper=8, lower=3)), '"lower" (3) is not a concentration'),
    (changed(breakpoints=bp(upper='8', lower=2)), 'must be numbers or null'),
    (changed(breakpoints=bp(upper=8)), 'needs "upper" and "lower"'),
    (changed(breakpoints=bp(upper=8, lower=2, organism='x')), 'optionally "organisms"'),
    (changed(several_isolates=True, wells={'C1': 'VAN 4'}), 'needs one drug'),
])
def test_mistakes_are_refused_with_the_file_name(data, message):
    with pytest.raises(P.PanelError) as e:
        P.parse_panel(data, 'new.json', {'LEV', 'VAN'})
    assert str(e.value).startswith('new.json: ') and message in str(e.value)


def test_breakpoints_beyond_the_plate_are_allowed_and_8_0_means_8():
    p = P.parse_panel(changed(breakpoints=bp(upper=32.0, lower=0.5)), 'new.json')
    assert repr(p['breakpoints']['LEV']['upper']) == '32'


@pytest.fixture
def folder(tmp_path):
    shutil.copytree(P.PANEL_DIR, tmp_path / 'panels')
    return tmp_path / 'panels'


def test_two_files_cannot_claim_one_name(folder):
    (folder / 'mine.json').write_text(json.dumps(changed(name='ACIN Panel')))
    with pytest.raises(P.PanelError, match='already used by acin_panel.json'):
        P.load_panels(folder)


def test_worksheet_name_must_lead_to_its_own_layout(folder):
    (folder / 'mine.json').write_text(json.dumps(changed(worksheet_names=['PSEU Panel_v9'])))
    with pytest.raises(P.PanelError, match='mine.json: worksheet name'):
        P.load_panels(folder)


def test_broken_json_and_repeated_rows_are_reported(folder):
    (folder / 'mine.json').write_text('{\n"name": "x",\n}')
    with pytest.raises(P.PanelError, match=r'mine.json: not valid JSON \(line'):
        P.load_panels(folder)
    (folder / 'mine.json').write_text('{"name": "x", "name": "y"}')
    with pytest.raises(P.PanelError, match='"name" appears twice'):
        P.load_panels(folder)


def test_longest_name_wins(folder):
    (folder / 'mine.json').write_text(json.dumps(changed(name='ACIN Panel_v3')))
    ps = P.load_panels(folder)
    assert P.find_panel('Run001 Pos001 Panel ACIN Panel_v3 Isolate 1.jpg', ps)['name'] == 'ACIN Panel_v3'
    assert P.find_panel('Run001 Pos001 Panel ACIN Panel_v2 Isolate 1.jpg', ps)['name'] == 'ACIN Panel'


def test_new_panel_works_from_its_file_alone(folder, tmp_path, monkeypatch):
    (folder / 'mine.json').write_text(json.dumps(NEW))
    monkeypatch.setattr(A, 'PANELS', P.load_panels(folder, A.DRUGS))
    results = tmp_path / 'r.csv'
    results.write_text('ISOLATENO,SPECID,ORGANISM,PANELNAME,RUNNUMBER,RUNPOSITION,TESTGRP,TESTCODE,TESTRSLT\n'
                       '7,S-7,Any,Demo Strep Panel,1,1,MIC,LEV,4\n')
    photo = 'Run001 Pos001 Panel Demo Strep Panel Isolate 7.jpg'
    mic, gt, labels, _ = A.load_mic_data(str(results), photo)
    assert mic == {(1, 2)} and not gt
    assert A.panel_family(photo) == 'Other'
    plain, drawn = (A.draw_grid_and_labels(
        A.Image.new('RGB', (840, 620)), [80 + 60 * i for i in range(8)], [90 + 60 * i for i in range(12)],
        60, 60, 0, 0, name, (0, 0, 255), 2, 12) for name in ('Run001 Pos001 Isolate 7.jpg', photo))
    colours = lambda im: {c for _, c in im.getcolors(1 << 20)}
    assert {(255, 0, 0), (255, 255, 0)} <= colours(drawn) - colours(plain)     # both breakpoint lines


def test_several_isolates_each_get_their_own_row():
    labels = next(p for p in A.PANELS if p['name'] == 'ACIN Supp Panel')['labels']
    assert sorted({r for col in labels.values() for r, t in enumerate(col) if 'MEM' in t}) == [0, 2, 4]
