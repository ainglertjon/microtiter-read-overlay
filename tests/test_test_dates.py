"""The test date printed in a worksheet's group header must reach the MIC CSV."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import worksheet_reader as W  # noqa: E402


@pytest.mark.parametrize('text, want', [
    ('Run 135 - 16 - 10/21/2026', (135, 16, '10/21/2026')),
    ('Run 10 Pos 16 - 10/21/2026', (10, 16, '10/21/2026')),
    ('Run 10 Pos. 16 10/21/2026', (10, 16, '10/21/2026')),
    ('Run 10 Pos i - 1/2/2026', (10, 1, '1/2/2026')),
    ('135 - 16 - 10/21/2026', (135, 16, '10/21/2026')),
    ('Run 10 Pos 16', (10, 16, '')),
    ('Run 135 - 10/21/2026', None),         # the month is not a position
    ('Run 135 10/21/2026', None),
])
def test_header_parts(text, want):
    m = W.WorksheetReader._GROUP_HDR_RE.search(text)
    assert (W.WorksheetReader._hdr_parts(m) if m else None) == want


@pytest.mark.parametrize('text, want', [('09/06/2026', '9/6/2026'), ('19/21/2026', ''), ('2/30/2026', ''), ('', '')])
def test_impossible_dates_are_left_blank(text, want):
    assert W._export_date(text) == want


def cell(x, y, w, h, text):
    return {'box': (x, y, w, h), 'text': text, 'words': [], 'ink': 0.1}


def dates(*headers):
    cells = [cell(100, 799, 300, 97, 'Drug'), cell(400, 799, 200, 97, 'Dilutions')]
    for i, text in enumerate(headers):
        x = 600 + 600 * i
        cells.append(cell(x, 700, 600, 97, text))
        cells += [cell(x + 150 * k, 799, 145, 97, t) for k, t in enumerate(('Result', 'CLSI', 'EUCAST', 'Do Not Send'))]
    p = {'page': 8, 'cells': cells, 'size': (2550, 3300)}
    return [g['date'] for g in W.WorksheetReader(135, use_api=False)._column_model(p)['groups']]


def test_a_misread_date_comes_from_the_same_run_on_either_side():
    good, bad = 'Run 135 - 16 - 10/21/2026', 'Run 135 - 17 - 1O/21/2026'
    assert dates(good, bad) == dates(bad, good) == ['10/21/2026'] * 2
    assert dates(bad, 'Run 135 - 18 - 19/21/2026') == ['', '']


def test_a_date_is_never_taken_from_another_run():
    assert dates('Run 134 - 16 - 10/20/2026', 'Run 135 - 17') == ['10/20/2026', '']
