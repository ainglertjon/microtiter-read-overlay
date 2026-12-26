"""A drug's result must never be filed under the neighbouring drug.

On a scan, the ruling line between two drug names can be too faint to detect. The two
labels then arrive as one tall cell beside two dilution cells and two result cells.
Boxes below follow page 10 of demo/Run 10.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import worksheet_reader as W  # noqa: E402


def cell(x, y, w, h, *words):
    return {'box': (x, y, w, h), 'text': ' '.join(t for t, _ in words), 'words': list(words), 'ink': 0.1}


def word(text, y):
    return text, (400, y, 200, 33)


CIP, SUL = word('Ciprofloxacin', 1419), word('Sulbactam_Durlobactam', 1485)
DIL = [cell(834, 1407, 203, 65, word('0.03 to 8', 1420)), cell(834, 1475, 203, 64, word('0.25 to 32', 1488))]
RES = [cell(1042, 1410, 149, 63, word('>8', 1420)), cell(1041, 1478, 149, 63, word('2', 1490))]
MODEL = {'label_right': 1035, 'header_y': 100, 'page': 0, 'drug_x': (202, 830), 'dil_x': (834, 1037),
         'groups': [{'run': 10, 'pos': 99, 'result': (1042, 200, 149, 63), 'dns': None, 'x0': 1040, 'x1': 1730}]}


def parse(cells):
    """({drug: result text}, [issues]) for one table on one page."""
    r = W.WorksheetReader(10, use_api=False, log=lambda *a: None)
    blk, issues = {'results': {}}, []
    r._block = lambda *a: blk
    r._question = lambda p, sheet, panel, g, item, text, issue, ctx=None: issues.append(issue)
    r._read_result = lambda p, sheet, g, row, rng, code, panel, text: (
        min((c for c in row if c in RES or c['box'][0] in (1041, 1042)), key=lambda c: c['box'][1])['text'], rng)
    r._parse_table({'cells': cells, 'page': 0}, {}, MODEL, 'ACIN Panel', {})
    return blk['results'], issues


def test_separate_rows():
    got, issues = parse([cell(202, 1400, 626, 66, CIP), cell(202, 1468, 626, 66, SUL)] + DIL + RES)
    assert got == {'CIP': ('>8', (0.03, 8)), 'SUL-DUR': ('2', (0.25, 32))} and not issues


def test_merged_labels_are_split_back_into_their_rows():
    got, issues = parse([cell(202, 1400, 626, 136, CIP, SUL)] + DIL + RES)
    assert got == {'CIP': ('>8', (0.03, 8)), 'SUL-DUR': ('2', (0.25, 32))} and not issues


def test_rows_that_cannot_be_split_are_held():
    dil = cell(834, 1407, 203, 132, word('0.03 to 8', 1420), word('0.25 to 32', 1488))
    got, issues = parse([cell(202, 1400, 626, 136, CIP, SUL), dil] + RES)
    assert got == {} and any('two table rows' in i for i in issues)


def test_held_when_only_one_of_the_two_names_is_readable():
    dil = cell(834, 1407, 203, 132, word('0.03 to 8', 1420))
    got, issues = parse([cell(202, 1400, 626, 136, SUL), dil] + RES)
    assert got == {} and any('two table rows' in i for i in issues)


@pytest.mark.parametrize('name', sorted(set(W.DRUGS.values())) + sorted(W.WS_DRUG_NAMES)
                         + [d.replace('-', ' ') for d in W.DRUGS.values()])
def test_one_drug_is_never_taken_for_two(name):
    assert len(W.drug_names_in(name)) <= 1
