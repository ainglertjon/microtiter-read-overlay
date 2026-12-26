"""A worksheet page that can't be read must be listed for review, never skipped silently."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import worksheet_reader as W  # noqa: E402


def page(cells=(), header='Susceptibility Testing - Isolate No: 680', kind='isolate', no=8, words=()):
    return {'pdf': 'run.pdf', 'page': no, 'kind': kind, 'ident': '680' if kind else None, 'header': header,
            'size': (3300, 2550), 'cells': list(cells), 'all_words': list(words)}


def cell(x, y, w, h, text=''):
    return {'box': (x, y, w, h), 'text': text, 'words': [(text, (x + 5, y + 5, w - 10, h - 10))], 'ink': 0.1}


def read(monkeypatch, *pages):
    monkeypatch.setattr(W.WorksheetReader, '_read_pdf', lambda self, pdf: list(pages))
    monkeypatch.setattr(W, 'order_pdfs', lambda paths: list(paths))
    return W.WorksheetReader(10, use_api=False, log=lambda *a: None).read(['run.pdf'])


def test_page_without_recognised_columns_is_listed(monkeypatch):
    qs = read(monkeypatch, page([cell(200, 300, 300, 60, 'Isolate')])).questions
    assert [(q['page'], q['sheet'], q['item']) for q in qs] == [(9, 'Isolate 680', 'whole page')]


def test_page_with_columns_but_no_drug_rows_is_listed(monkeypatch):
    header = [cell(1069, 700, 664, 97, 'Run 10 Pos 34'), cell(200, 799, 600, 97, 'Drug'),
              cell(860, 799, 200, 97, 'Dilutions'), cell(1069, 799, 143, 97, 'Result'), cell(1218, 799, 111, 97, 'CLSI'),
              cell(1335, 799, 190, 97, 'EUCAST'), cell(1530, 799, 200, 97, 'Do Not Send')]
    qs = read(monkeypatch, page(header)).questions
    assert [q['issue'].split(';')[0] for q in qs] == ['no drug rows recognised']


def test_worksheet_with_an_unreadable_title_is_listed_but_other_documents_are_not(monkeypatch):
    qs = read(monkeypatch, page(kind=None, header='Suscoptibility Testing - Isolatc Nu: 6B0'),
              page(kind=None, header='Chain of custody', no=9)).questions
    assert [(q['page'], q['issue'].split(';')[0]) for q in qs] == [(9, 'worksheet title not recognised')]


def test_unread_pages_can_be_written_and_are_not_offered_as_cells_to_settle(monkeypatch, tmp_path):
    r = read(monkeypatch, page())
    r.write(str(tmp_path))
    assert r.resolvable() == []
    review = next(f for f in tmp_path.iterdir() if 'Review' in f.name).read_text(encoding='utf-8')
    assert 'whole page' in review and 'nothing was read from this page' in review


def test_misread_run_log_title():
    assert W.classify_header('+o Susseptibility Testing: Run - 10 DEMO-01') == ('runsheet', '10')


@pytest.mark.parametrize('text, want', [('Run 10 Pos i', (10, 1)), ('Run 10 Pos 34', (10, 34)),
                                        ('Run 135 - 16 - 10/21/2026', (135, 16)), ('Run 10 - 16', (10, 16)),
                                        ('Run 10 Pos in', None), ('Run 10 |', None), ('Run 10 - l', None)])
def test_position_header(text, want):
    m = W.WorksheetReader._GROUP_HDR_RE.search(text)
    assert (W.WorksheetReader._hdr_parts(m)[:2] if m else None) == want


def test_comment_above_the_header_does_not_hide_it():
    words = [('Isolate', (1330, 520, 90, 25)), ('Comments', (1395, 522, 90, 25))] + [
        (t, (x, 735, w, 20)) for t, x, w in (('Run', 1306, 53), ('10', 1369, 31), ('Pos', 1410, 50), ('34', 1470, 30))]
    p = page([cell(1069, 799, 143, 97, 'Resuit'), cell(1218, 799, 500, 97)], words=words)
    got = W.WorksheetReader(10, use_api=False)._groups_from_result_cells(p)
    assert [g['text'] for g in got] == ['Run 10 Pos 34']
