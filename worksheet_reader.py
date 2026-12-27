"""
Read lab "Susceptibility Testing" worksheet PDFs (scanned, image-only) and
write the MIC results as a CSV in the same columns as the lab's result export,
so the overlay tool can use it in place of (or alongside) the exported CSVs.

Pipeline per run:
  1. Find every worksheet PDF for the run; order oldest -> newest (date in the
     file name, e.g. "update 04nov2026"; undated files count as oldest).
  2. Each page is rendered and read locally with Tesseract: page type from
     the header, table cells from the ruling lines, one OCR pass per page with
     words assigned to cells. Hand marks (status ticks, Do Not Send boxes)
     are measured as ink, not OCR'd.
  3. Every result is checked against the row's printed dilution range (two-fold
     steps, "<=" only at the bottom, ">" only at the top). Small slips are
     fixed in code; a cell that still fails is re-read on its own; anything
     that still fails becomes a question.
  4. Questions go to the Claude API (cropped row image + specific question)
     when credentials are available; otherwise they are written to the review
     CSV and the value is left out of the MIC CSV.
  5. A result is kept only when that replicate's panel Status is ticked
     Approved and the drug's Do Not Send box is empty. For each run +
     position + panel, the newest file that contains it wins.

CLI:
  python worksheet_reader.py RUN_NUMBER PDF [PDF ...] --out-dir DIR [--no-api]
  python worksheet_reader.py RUN_NUMBER --find ROOT --out-dir DIR
"""
import argparse
import base64
import csv
import difflib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache

import cv2
import numpy as np

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None
try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None

DPI = 300
# Study code written to the STUDYID column of the output CSV (blank unless set).
STUDYID = os.environ.get("BMD_STUDYID", "")
API_MODEL = "claude-opus-5-5"

# Panel names as the lab's result export spells them, without the study-code
# prefix that exports and worksheets put in front ('<code> ACIN Panel');
# match_panel ignores that prefix. The overlay tool matches PANELNAME as a
# substring of the image file name, which still holds with the prefix there.
KNOWN_PANELS = [
    "ENT Panel 1_v2", "Ent Panel 2_v3", "ENT Supp", "STA_v2", "ENT Panel 2_v4", "PSEU Panel",
    "Ent_1_Phase_2", "ACIN Panel_v2", "STA_24hr", "ACIN Panel", "ACIN Supp Panel",
    "Entero Panel 1", "Entero Panel 2",
]

# TESTCODE -> drug description (from the result export's TESTDESC).
DRUGS = {
    "AMK": "Amikacin", "AMP-SUB": "Ampicillin-sulbactam",
    "AMX-CLA": "Amoxicillin-clavulanic acid", "C-T": "Ceftolozane-tazobactam",
    "CAZ": "Ceftazidime", "CAZ-AVI": "Ceftazidime-avibactam", "CFZ": "Cefazolin",
    "CIP": "Ciprofloxacin", "CPT": "Ceftaroline", "CRO": "Ceftriaxone",
    "DAP": "Daptomycin", "DOX": "Doxycycline", "ETP": "Ertapenem", "FEP": "Cefepime",
    "FOX": "Cefoxitin", "LEV": "Levofloxacin", "LZD": "Linezolid", "MEM": "Meropenem",
    "MIN": "Minocycline", "NIT": "Nitrofurantoin", "OXA": "Oxacillin",
    "PIP-TAZ": "Piperacillin-tazobactam", "SUL-DUR": "Sulbactam-durlobactam",
    "TMP-SMX": "Trimethoprim-sulfamethoxazole", "VAN": "Vancomycin",
}
# Worksheet spellings (lower case, letters only) -> TESTCODE. Used for exact
# hits and as the targets for fuzzy matching of OCR slips ('TrimSuifa').
WS_DRUG_NAMES = {
    "ciprofloxacin": "CIP", "ampsulb": "AMP-SUB", "piptazo": "PIP-TAZ", "minocycline": "MIN",
    "meropenem": "MEM", "ceftoltazo": "C-T", "cefoxitin": "FOX", "ceftazavi": "CAZ-AVI",
    "amikacin": "AMK", "trimsulfa": "TMP-SMX", "ertapenem": "ETP", "amoxclav": "AMX-CLA",
    "cefepime": "FEP", "levofloxacin": "LEV", "ceftriaxone": "CRO", "cefazolin": "CFZ",
    "nitrofurantoin": "NIT", "ceftazidime": "CAZ", "ceftaroline": "CPT", "daptomycin": "DAP",
    "doxycycline": "DOX", "linezolid": "LZD", "oxacillin": "OXA", "vancomycin": "VAN",
    "suldur": "SUL-DUR", "sulbactamdurlobactam": "SUL-DUR", "sxt": "TMP-SMX", "tmpsmx": "TMP-SMX",
}
DRUG_ALIASES = WS_DRUG_NAMES

SERIES = [0.002, 0.004, 0.008, 0.015, 0.03, 0.06, 0.12, 0.25, 0.5,
          1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
# Worksheets and exports print 0.125 as 0.12 and 0.0156 as 0.015.
_ALIAS_VALUES = {0.125: 0.12, 0.0156: 0.015, 0.016: 0.015, 0.0625: 0.06, 0.031: 0.03}

EXPORT_COLUMNS = ['STUDYID', 'ISOLATENO', 'SPECID', 'SUBNO', 'SUBJECT', 'ORGANISM',
                   'PANELNAME', 'RUNNUMBER', 'RUNPOSITION', 'TESTGRP', 'TESTCODE',
                   'TESTDESC', 'TESTDATE', 'TESTRSLT', 'TESTUNIT']
EXTRA_COLUMNS = ['WS_NOTE', 'WS_SOURCE', 'WS_READ_BY']


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _setup_tesseract():
    if pytesseract is None:
        raise RuntimeError("pytesseract is not installed (pip install pytesseract).")
    for p in (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
              r"C:\Program Files\Tesseract-OCR\tesseract.exe"):
        if os.path.isfile(p):
            pytesseract.pytesseract.tesseract_cmd = p
            return


def fmt_value(v):
    v = _ALIAS_VALUES.get(v, v)
    return f"{v:g}" if v < 1 else str(int(v)) if float(v).is_integer() else f"{v:g}"


def _snap(v):
    """Snap a number to the two-fold series, or None."""
    v = _ALIAS_VALUES.get(v, v)
    for s in SERIES:
        if abs(s - v) <= 1e-9 + 0.02 * s:
            return s
    return None


def parse_dilution_range(text):
    """'0.03 to 8' -> (0.03, 8.0); tolerant of OCR slips ('fo', ',')."""
    nums = re.findall(r'\d+(?:[.,]\d+)?', text or '')
    vals = [_snap(float(n.replace(',', '.'))) for n in nums]
    vals = [v for v in vals if v is not None]
    if len(vals) >= 2 and vals[0] < vals[-1]:
        return vals[0], vals[-1]
    return None


def normalize_result(text):
    """Clean OCR text of a result cell into 'X', '<=X' or '>X' (unvalidated)."""
    t = (text or '').strip().replace(' ', '')
    t = t.replace(',', '.').replace('\u2264', '<=').replace('=<', '<=')
    t = re.sub('^[<\u00ab\u2039]=?', '<=', t)
    t = re.sub('^[>\u00bb\u203a]', '>', t)
    head = re.match(r'^(<=|>)?', t).group(0)
    body = t[len(head):]
    body = body.translate(str.maketrans({'O': '0', 'o': '0', 'D': '0', 'l': '1', 'I': '1',
                                         '|': '1', 'i': '1', 'S': '5', 's': '5', 'B': '8',
                                         '§': '8', '$': '5'}))   # '§' and '$' on speckled scans
    body = body.strip('.:;_-')
    return head + body


def validate_result(value, rng):
    """Return the canonical result string if `value` is a legal result for a
    row with dilution range `rng` (low, high), else None."""
    m = re.fullmatch(r'(<=|>)?(\d+(?:\.\d+)?)', value or '')
    if not m:
        return None
    op, num = m.group(1) or '', _snap(float(m.group(2)))
    if num is None:
        return None
    if rng:
        low, high = rng
        if not op and num == low:
            op = '<='           # the bottom well can only be reported as "<=" (OCR dropped it)
        if op == '<=' and num != low:
            return None
        if op == '>' and num != high:
            return None
        if not op and not (low <= num <= high):
            return None
    return op + fmt_value(num)


def legal_results(rng):
    if not rng:
        return []
    lo, hi = rng
    return ([f"<={fmt_value(lo)}"] + [fmt_value(s) for s in SERIES if lo < s <= hi]
            + [f">{fmt_value(hi)}"])


def _edit1(a, b):
    """True if strings differ by exactly one insertion, deletion or substitution."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def repair_result(value, rng):
    """An illegal OCR result that is exactly one character away from exactly
    one legal result for the row ('>428' -> '>128', '<a4' -> '<=4').
    Returns the repaired value or None."""
    # Substitutions only: a dropped or extra character can turn one legal
    # value into another ('>128' -> '128', '18' -> '8'), so those are asked.
    v = value or ''
    cands = [c for c in legal_results(rng) if len(c) == len(v) and _edit1(v, c)]
    return cands[0] if len(cands) == 1 else None


def _steps(value):
    """Log2 dilution index of a result ('<=0.25' -> index of 0.25, '>128' ->
    one step above 128), for comparing replicates."""
    m = re.fullmatch(r'(<=|>)?(\d+(?:\.\d+)?)', value or '')
    if not m:
        return None
    s = _snap(float(m.group(2)))
    if s is None:
        return None
    return SERIES.index(s) + (1 if m.group(1) == '>' else 0)


def drug_code(name):
    """Worksheet drug label ('AmpSulb', 'CeftolTazo', 'Minocycline') -> TESTCODE."""
    raw = re.sub(r'[^A-Za-z]', '', name or '')
    if len(raw) < 3:            # 'AM' from a timestamp is not Amikacin
        return None
    if raw.lower() in DRUG_ALIASES:
        return DRUG_ALIASES[raw.lower()]
    parts = [p.lower() for p in re.findall(r'[A-Z][a-z]*|[a-z]+', raw)]
    hits = []
    for code, desc in DRUGS.items():
        dparts = [w.split()[0].lower() for w in desc.split('-')]
        if len(parts) == len(dparts) and all(d.startswith(p) for p, d in zip(parts, dparts)):
            hits.append(code)
        elif len(parts) > 1 and len(dparts) == 1 and dparts[0].startswith(''.join(parts)):
            hits.append(code)
    if len(hits) == 1:
        return hits[0]
    # OCR slips ('TrimSuifa', 'CoftazAvi', 'Clproffoxacin'): closest known
    # worksheet spelling, and only when it is clearly closer than the runner-up
    # (Ceftazidime vs CeftazAvi must not be confused).
    targets = dict(WS_DRUG_NAMES)
    targets.update({re.sub(r'[^a-z]', '', d.lower()): c for c, d in DRUGS.items()})
    scored = sorted(((difflib.SequenceMatcher(None, raw.lower(), t).ratio(), code)
                     for t, code in targets.items()), reverse=True)
    best_r, best_c = scored[0]
    runner = next((r for r, c in scored[1:] if c != best_c), 0.0)
    if best_r >= 0.75 and best_r - runner >= 0.08:
        return best_c
    return None


def drug_names_in(text):
    """TESTCODEs named by the separate words of a label cell. More than one means
    the cell covers several table rows ('Ciprofloxacin Sulbactam_Durlobactam')."""
    return {c for c in map(drug_code, (text or '').split()) if c}


def split_label_cell(lead, dil_cells):
    """One label cell per table row. When the ruling line between two drug names is
    too faint to detect, both land in one tall cell beside two dilution cells; each
    word then belongs to the dilution cell nearest its height."""
    if len(dil_cells) < 2:
        return [lead]
    x, _, w, _ = lead['box']
    words = [[] for _ in dil_cells]
    for text, box in lead['words']:
        i = min(range(len(dil_cells)), key=lambda k: abs(_cy(dil_cells[k]) - (box[1] + box[3] / 2)))
        words[i].append((text, box))
    return [{**lead, 'box': (x, d['box'][1], w, d['box'][3]), 'words': ws, 'text': ' '.join(t for t, _ in ws)}
            for d, ws in zip(dil_cells, words)]


_CONTROL_RE = re.compile(r'contr|ontro|negativ|egative', re.IGNORECASE)
_STOP_WORDS = ('date', 'name', 'review', 'release', 'event', 'project', 'datetime', 'results')


def is_control_label(text):
    return bool(_CONTROL_RE.search(text or ''))


def is_table_end(text):
    """Leading-cell text that marks the end of the susceptibility table
    (Identification Tests / Chain of Custody / sign-off tables)."""
    first = re.sub(r'[^a-z/]', '', (text or '').lower().split(' ')[0]) if text else ''
    if 'identification' in (text or '').lower() or 'custody' in (text or '').lower():
        return True
    # A dated row ('09/16/2026 10:10 AM') is the custody / storage log under the table.
    if re.match(r'\W*\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}', text or ''):
        return True
    # ...or its time of day when OCR garbles the date ('UWEOIZUZ0 11:59 AM').
    if re.search(r'\d{1,2}\s*[:.°/]?\s*\d{2}\s+[AP][MNVI1][A-Z]?\W*$', text or ''):
        return True
    return bool(first) and bool(difflib.get_close_matches(first.replace('/', ''), _STOP_WORDS, n=1, cutoff=0.7))


_DIGIT_FIX = str.maketrans({'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'T': '1', 'J': '1',
                            'Z': '2', 'S': '5', 'B': '8', 'G': '6'})


def normalize_specid(text):
    """Clean an OCR'd accession / patient ID: upper case, letters, digits and
    dashes only. Returns '' unless it looks like an ID (a dash, a digit, 6+ chars)."""
    s = (text or '').upper().replace('$', 'S').replace('\u00a7', 'S')
    s = re.sub(r'[^A-Z0-9-]', '', s).strip('-')
    return s if len(s) >= 6 and '-' in s and re.search(r'\d', s) else ''


def _qc_key(text):
    """'ATCC-BAA 1705' / 'ATCC BAA 1705' / 'NCTC-13304' -> 'ATCCBAA1705' / 'NCTC13304'."""
    return re.sub(r'[^A-Z0-9]', '', (text or '').upper())


_IMG_RE = re.compile(r'Run\s*0*(\d+)\s*_?\s*Pos\s*0*(\d+).*?Isolate\s+(.+?)\.(?:jpe?g|png|bmp|tiff?)$',
                     re.IGNORECASE)


def position_map_from_images(paths_or_folder, run_number):
    """{position: ('isolate', '585') or ('qc', 'NCTC13304')} from BMD image
    names such as 'Run135 Pos009 Panel ... Isolate 585.jpg' and
    'Run135 Pos006 Panel ... Isolate ATCC-BAA 1705.jpg'."""
    if isinstance(paths_or_folder, str):
        names = []
        for dirpath, _, files in os.walk(paths_or_folder):
            if 'processed' in os.path.basename(dirpath).lower():
                continue
            names += files
    else:
        names = [os.path.basename(p) for p in paths_or_folder]
    out = {}
    for n in names:
        m = _IMG_RE.search(n)
        if not m or int(m.group(1)) != run_number:
            continue
        iso = m.group(3).strip()
        out[int(m.group(2))] = ('isolate', iso) if iso.isdigit() else ('qc', _qc_key(iso))
    return out


# A leading study code on panel names ('ABC-01 ', 'AB01_', '12-XYZ-01 '), or the
# OCR noise a speckled scan turns it into ('22228—XYZ—01 '): the first token,
# when it contains a digit.
_PANEL_PREFIX_RE = re.compile(r'^\W*[^\s_]*\d[^\s_]*[\s_]+(?=\S)')


def strip_study_code(name):
    """'<code> ACIN Panel' / '<code>_STA_v2' -> 'ACIN Panel' / 'STA_v2'. Names
    that start with a word ('Ent Panel 2_v3') are returned unchanged."""
    return _PANEL_PREFIX_RE.sub('', re.sub(r'\s+', ' ', (name or '')).strip())


def match_panel(text):
    """Panel name read off a worksheet (with or without its study-code prefix,
    possibly with OCR slips) -> one of KNOWN_PANELS, or None."""
    t = re.sub(r'\s+', ' ', (text or '')).strip()
    cands = [t, strip_study_code(t)]
    for c in cands:
        if c in KNOWN_PANELS:
            return c
    low = t.lower()
    fam = next((f for f, pat in (('acin', r'ac[il1]n'), ('pseu', r'pseu'), ('sta', r'\bsta|_sta'),
                                 ('ent', r'\bent|entero|_ent')) if re.search(pat, low)), None)

    def same_family(name):          # a fuzzy match must not cross organism families
        return fam is None or fam in name.lower().replace('entero', 'ent')

    for c in cands:
        best = [b for b in difflib.get_close_matches(c, KNOWN_PANELS, n=3, cutoff=0.75) if same_family(b)]
        if best:
            return best[0]
    # Last resort for the ACIN family, whose names differ only by these words
    # (OCR may also reorder them: 'ACIN <code> Panel').
    if fam == 'acin' and re.search(r'pan|\d', low):
        if re.search(r'supp|bupp', low):
            return "ACIN Supp Panel"
        if re.search(r'v\s*2|_v', low):
            return "ACIN Panel_v2"
        return "ACIN Panel"
    return None


_MONTHS = {m: i for i, m in enumerate(
    ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], 1)}


def file_date(path):
    """Date written in a worksheet file name ('update 04nov2026', '16jul2026update',
    'upload 29jul2026', '05nov2026'), or None for undated (original) files."""
    name = os.path.basename(path).lower()
    m = re.search(r'(\d{1,2})\s*([a-z]{3})[a-z]*\s*(\d{4})', name)
    if m and m.group(2) in _MONTHS:
        try:
            return datetime(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
        except ValueError:
            return None
    return None


def order_pdfs(paths):
    """Oldest -> newest. Undated files first (by modified time), then dated ones."""
    def key(p):
        d = file_date(p)
        return (1, d, os.path.getmtime(p)) if d else (0, datetime.min, os.path.getmtime(p))
    return sorted(paths, key=key)


def find_worksheet_pdfs(root, run_number):
    """PDFs for one run under the 'Raw images' root (folders named 'Run #N').
    Copies of another run's file (e.g. a 'Run 73 ...' PDF inside the Run 74
    folder) are skipped."""
    out = []
    if not root or not os.path.isdir(root):
        return out
    for d in os.listdir(root):
        m = re.search(r'run\s*#?\s*(\d+)\s*$', d, re.IGNORECASE)
        if not m or int(m.group(1)) != run_number:
            continue
        for dirpath, _, files in os.walk(os.path.join(root, d)):
            for f in files:
                if not f.lower().endswith('.pdf'):
                    continue
                fm = re.search(r'run\s*(?:sheet\s*)?#?\s*(\d+)', f, re.IGNORECASE)
                if fm and int(fm.group(1)) != run_number:
                    continue
                out.append(os.path.join(dirpath, f))
    return order_pdfs(out)


def run_number_from_path(path):
    m = re.search(r'run\s*#?\s*0*(\d+)', os.path.basename(path.rstrip('\\/')), re.IGNORECASE)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Page reading (runs in worker processes)
# ---------------------------------------------------------------------------
def render_page(pdf_path, page_no, dpi=DPI):
    doc = fitz.open(pdf_path)
    pm = doc[page_no].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    img = np.frombuffer(pm.samples, np.uint8).reshape(pm.h, pm.w).copy()
    doc.close()
    return img


def _grid_mask(gray):
    bw = cv2.adaptiveThreshold(255 - gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY, 25, -10)
    H, W = bw.shape
    hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (W // 30, 1)))
    ver = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, H // 70)))
    # A table that continues onto the next page has no closing line under its
    # last row (and a continuation page may have none above its first), so
    # those cells would never close. Close them where the vertical rules end.
    n, lab, st, _ = cv2.connectedComponentsWithStats(ver, connectivity=8)
    st = st[1:] if n > 1 else np.zeros((0, 5), int)
    # table rules only: not the scanned page edge, not full-page-height lines
    tall = st[(st[:, 3] > H // 20) & (st[:, 3] < 0.9 * H)
              & (st[:, 0] > 0.03 * W) & (st[:, 0] + st[:, 2] < 0.97 * W)]
    def _close(group, yy):
        x0, x1 = int(group[:, 0].min()), int((group[:, 0] + group[:, 2]).max())
        band = hor[max(0, yy - 10):yy + 10, x0:x1]
        if band.size and (band.max(axis=0) > 0).mean() > 0.6:
            return              # a real ruling line is already there
        cv2.line(hor, (x0, yy), (x1, yy), 255, 3)

    if len(tall):
        bottoms, tops = tall[:, 1] + tall[:, 3], tall[:, 1]
        # Rules of the table end within a small skew margin of each other;
        # close just inside the shortest of them so none is left open, without
        # reaching up into the last row's text.
        low = tall[bottoms > bottoms.max() - 20]
        _close(low, int((low[:, 1] + low[:, 3]).min()) - 2)
        high = tall[tops < tops.min() + 20]
        _close(high, int(high[:, 1].max()) + 2)
    return hor | ver


@lru_cache(maxsize=6)
def render_cached(pdf_path, page_no):
    """Rendered page for the (sequential) assembly stage, which revisits the
    same page for status ticks, re-reads and API crops."""
    return render_page(pdf_path, page_no)


def glyph_1_or_4(gray, box):
    """'1' or '4' from the shape of the last digit in a result cell (OCR
    confuses them on these scans; a '1' is much narrower than a '4').
    Returns '1', '4' or None if unsure."""
    x, y, w, h = box
    crop = gray[y + 6:y + h - 6, x + 6:x + w - 6]
    if crop.size == 0:
        return None
    bw = (crop < 128).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    ch = crop.shape[0]
    tall = [s for s in st[1:] if 0.3 * ch < s[3] < 0.95 * ch and s[4] > 15]
    if not tall:
        return None
    s = max(tall, key=lambda s: s[0])          # rightmost tall glyph = the digit
    ratio = s[2] / float(s[3])
    if ratio < GLYPH_ONE_MAX:
        return '1'
    if ratio > GLYPH_FOUR_MIN:
        return '4'
    return None


DNS_INK_MIN = 0.075     # Do Not Send box counts as marked above this ink fraction
GLYPH_ONE_MAX = 0.50    # width/height of a printed or handwritten '1'
GLYPH_FOUR_MIN = 0.58   # width/height of a '4'


def detect_cells(gray, mask=None):
    """Table cells as (x, y, w, h), found from the ruling lines."""
    H, W = gray.shape
    grid = cv2.dilate(_grid_mask(gray) if mask is None else mask, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(255 - grid, connectivity=4)
    cells = []
    for x, y, w, h, area in stats[1:]:
        if 22 < h < 400 and 40 < w < 0.92 * W and area > 0.6 * w * h:
            cells.append((int(x), int(y), int(w), int(h)))
    return cells


def erase_grid(gray, mask=None):
    """Copy of the page with the table ruling lines whited out; page-level
    OCR reads cell borders as '[' / '|' characters otherwise."""
    mask = _grid_mask(gray) if mask is None else mask
    clean = gray.copy()
    clean[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = 255
    return clean


def ink(gray, box, inset=6):
    x, y, w, h = box
    crop = gray[y + inset:y + h - inset, x + inset:x + w - inset]
    return float((crop < 128).mean()) if crop.size else 0.0


def read_page(args):
    """Worker: render + OCR one page. Returns plain data (picklable)."""
    pdf_path, page_no = args
    _setup_tesseract()
    gray = render_page(pdf_path, page_no)
    H, W = gray.shape
    header = pytesseract.image_to_string(gray[:int(H * 0.09), :], config='--psm 6')
    kind, ident = classify_header(header)
    if kind is None:
        return {'pdf': pdf_path, 'page': page_no, 'kind': None, 'header': header}
    mask = _grid_mask(gray)
    cells = detect_cells(gray, mask)
    data = pytesseract.image_to_data(erase_grid(gray, mask), config='--psm 11',
                                     output_type=pytesseract.Output.DICT)
    words = [(data['left'][i], data['top'][i], data['width'][i], data['height'][i], data['text'][i])
             for i in range(len(data['text'])) if data['text'][i].strip()]
    texts = [[] for _ in cells]
    for wx, wy, ww, wh, t in words:
        cx, cy = wx + ww / 2, wy + wh / 2
        best = None
        for i, (x, y, w, h) in enumerate(cells):
            if x <= cx <= x + w and y <= cy <= y + h and (best is None or w * h < cells[best][2] * cells[best][3]):
                best = i
        if best is not None:
            texts[best].append((wy, wx, t, (wx, wy, ww, wh)))
    out_cells = []
    for (x, y, w, h), ws in zip(cells, texts):
        ws.sort(key=lambda r: (round(r[0] / 25), r[1]))
        out_cells.append({'box': (x, y, w, h), 'text': ' '.join(r[2] for r in ws),
                          'words': [(r[2], r[3]) for r in ws], 'ink': ink(gray, (x, y, w, h))})
    return {'pdf': pdf_path, 'page': page_no, 'kind': kind, 'ident': ident, 'header': header,
            'size': (W, H), 'cells': out_cells,
            'all_words': [(t, (wx, wy, ww, wh)) for wx, wy, ww, wh, t in words]}


def page_words(page):
    """All OCR words on a page (re-reads the page if an older cache lacks them)."""
    if page.get('all_words'):
        return page['all_words']
    _setup_tesseract()
    gray = render_page(page['pdf'], page['page'])
    data = pytesseract.image_to_data(erase_grid(gray), config='--psm 11',
                                     output_type=pytesseract.Output.DICT)
    return [(data['text'][i], (data['left'][i], data['top'][i], data['width'][i], data['height'][i]))
            for i in range(len(data['text'])) if data['text'][i].strip()]


def classify_header(text):
    t = text.replace('\n', ' ')
    # "<lab> Isolate No: 585" on lab copies; de-identified copies drop the lab prefix
    # The leading 'I' is often misread ('|solate', 'jsolate', 'tsolate', 'colate')
    m = re.search(r'olate\s*N[o0]\W*(\d+)', t, re.IGNORECASE)
    if m:
        return 'isolate', m.group(1)
    m = re.search(r'C\s*Bank\s*N[o0]\W*(\d+)', t, re.IGNORECASE)     # 'QC' / '@C'
    if m:
        return 'qc', m.group(1)
    m = re.search(r'Sus\w{1,3}tibility\s*Testing\W*Run\W*(\d+)', t, re.IGNORECASE)      # 'Susseptibility'
    if m:
        return 'runsheet', m.group(1)
    return None, None


# ---------------------------------------------------------------------------
# Assembling pages into results
# ---------------------------------------------------------------------------
def _cx(c):
    x, y, w, h = c['box']
    return x + w / 2


def _cy(c):
    x, y, w, h = c['box']
    return y + h / 2


class WorksheetReader:
    def __init__(self, run_number, use_api=True, log=print, workers=None, crops_dir=None,
                 position_map=None, defer_api=False, progress=None):
        """defer_api: read with local OCR only and keep every held cell with what is
        needed to settle it later (resolve_with_claude / apply_answer), so a person
        can choose between reviewing, asking Claude, or leaving it for the review CSV.
        progress: optional callable(str) for short status-line updates."""
        self.run = run_number
        # {pos: ('isolate', '585') | ('qc', 'NCTC13304')}, usually from the BMD
        # image names; the most reliable source for which positions a sheet's
        # replicate columns are.
        self.position_map = position_map or {}
        self.log = log
        self.workers = workers or max(1, min(6, (os.cpu_count() or 2) - 1))
        self.crops_dir = crops_dir
        self.use_api = use_api
        self.client = _make_client() if use_api and not defer_api else None
        self.progress = progress or (lambda msg: None)
        self.colony_allowed = use_api      # handwritten colony counts need Claude
        self._ctx_default = {}
        self.runsheet = {}          # position -> dict(isolate, org_code, subject, specid)
        self.blocks = {}            # (run, pos, panel) -> block dict (newest wins)
        self.questions = []         # unresolved items for the review CSV
        self._results_seen = 0          # result cells looked at, to notice pages that gave none
        self.api_calls = 0
        self.claude_checks = []     # audit of held cells sent to Claude (write_claude_checks)
        self._last_api = None
        self.runsheet_pages = []    # run log pages (handwritten colony counts)

    # -- public ------------------------------------------------------------
    def read(self, pdf_paths):
        _setup_tesseract()
        for pdf in order_pdfs(pdf_paths):
            self.log(f"  Reading {os.path.basename(pdf)} ...")
            pages = self._read_pdf(pdf)
            n_kind = {}
            for p in pages:
                n_kind[p['kind']] = n_kind.get(p['kind'], 0) + 1
            self.log(f"    {len(pages)} page(s): " + ", ".join(
                f"{v} {k or 'other'}" for k, v in sorted(n_kind.items(), key=lambda kv: str(kv[0]))))
            for p in pages:
                if p['kind'] == 'runsheet':
                    self._parse_runsheet(p)
                    self.runsheet_pages.append(p)
            for p in pages:
                if p['kind'] is None and re.search(r'tib\w{2,5}ty\s*Test', p['header'], re.IGNORECASE):
                    self._page_unread(p, "worksheet title not recognised")
            doc_blocks = self._parse_sheets(pages)
            # A panel section with every result cell empty for a replicate (and no
            # status ticked) wasn't tested in this run; it isn't a result block, and
            # questions about its (empty) status are dropped with it.
            untested = {k for k, b in doc_blocks.items()
                        if b['status'] is None and not b.get('ws_colony')
                        and all(r.get('blank') for r in b['results'].values())}
            doc_blocks = {k: b for k, b in doc_blocks.items() if k not in untested}
            gone = {(k[1], k[2]) for k in untested}
            self.questions = [q for q in self.questions if (q['position'], q['panel']) not in gone]
            for key, blk in doc_blocks.items():
                self.blocks[key] = blk     # newer file replaces older for this run/pos/panel
        self._check_replicates()
        return self

    def _check_replicates(self):
        """A replicate two or more dilutions away from its sibling replicates
        (which agree within one dilution) is more likely a misread than a real
        result ('16' read as '4'); it is held back and listed for review."""
        groups = {}
        for (run, pos, panel), blk in self.blocks.items():
            if blk.get('conflict'):
                continue
            groups.setdefault((blk.get('sheet'), panel), []).append((pos, blk))
        for (sheet_id, panel), members in groups.items():
            if len(members) < 3:
                continue
            codes = set().union(*(b['results'].keys() for _, b in members))
            for code in codes:
                vals = [(pos, b, b['results'][code]) for pos, b in members
                        if code in b['results'] and b['results'][code]['value']]
                if len(vals) < 3:
                    continue
                for pos, b, r in vals:
                    others = [_steps(o['value']) for p2, _, o in vals if p2 != pos]
                    me = _steps(r['value'])
                    if None in others or me is None:
                        continue
                    if max(others) - min(others) <= 1 and min(abs(me - o) for o in others) >= 2:
                        self.questions.append({
                            'source': os.path.basename(b['pdf']), 'page': b['page'] + 1,
                            'sheet': f"{sheet_id[0]} {sheet_id[1]}" if sheet_id else '',
                            'run': self.run, 'position': pos, 'panel': panel, 'item': code,
                            'ocr_text': r['value'],
                            'issue': "replicate differs from the other replicates by 2+ dilutions "
                                     "(held back; check the sheet)"})
                        r['value'] = None

    def rows(self):
        """Result-export-format rows for approved, not Do-Not-Send results."""
        out = []
        for (run, pos, panel), blk in sorted(self.blocks.items()):
            if blk['status'] != 'Approved':
                continue
            for code, r in sorted(blk['results'].items()):
                if r['dns'] or not r['value']:
                    continue
                out.append({
                    'STUDYID': STUDYID, 'ISOLATENO': blk.get('isolate', ''),
                    'SPECID': blk.get('specid', ''), 'SUBNO': blk.get('subno', ''),
                    'SUBJECT': blk.get('subject', ''), 'ORGANISM': blk.get('organism', ''),
                    'PANELNAME': panel, 'RUNNUMBER': run, 'RUNPOSITION': pos, 'TESTGRP': 'MIC',
                    'TESTCODE': code, 'TESTDESC': DRUGS.get(code, ''), 'TESTDATE': blk.get('date', ''),
                    'TESTRSLT': r['value'], 'TESTUNIT': 'mcg/ml', 'WS_NOTE': r.get('note', ''),
                    'WS_SOURCE': f"{os.path.basename(blk['pdf'])} p{blk['page'] + 1}",
                    'WS_READ_BY': r.get('read_by', 'ocr'),
                })
        return out

    # -- colony counts -------------------------------------------------------
    def colony_counts(self):
        """Handwritten colony counts from the run log ('55/59' in Notes/Comments,
        '57' in Colony Count), read by Claude (handwriting is beyond local OCR),
        then checked here: the colony count must be the mean of the plate counts,
        and must agree with the worksheet's typed Colony Count row. Returns one
        dict per run-log row with handwriting; [] without API access."""
        if not self.runsheet_pages:
            return []
        if not self.colony_allowed:
            self.log("  Colony counts: skipped (reading the handwriting needs Claude, which wasn't allowed).")
            return []
        if self.client is None:
            self.client = _make_client()
        if self.client is None:
            self.log("  Colony counts: handwritten, so they need the Claude API (not available); skipped.")
            return []
        ws = {}
        for (run, pos, panel), blk in self.blocks.items():
            if blk.get('ws_colony'):
                ws.setdefault(pos, blk['ws_colony'])
        out = []
        for p in self.runsheet_pages:
            got = self._api_colony_page(p)
            if got is None:
                self.log(f"  ! Colony counts: no answer for run log page {p['page'] + 1}")
                continue
            for r in got.get('rows', []):
                pos = r['position']
                rs = self.runsheet.get(pos, {})
                row = {'run': self.run, 'position': pos,
                       # image names are more reliable than the run sheet's OCR
                       'isolate': self.position_map.get(pos, ('', rs.get('isolate', '')))[1],
                       'org_code': rs.get('org_code', ''),
                       'plate_counts': '/'.join(_fmt_count(c) for c in r['plate_counts']),
                       'struck_out': r['struck_out'], 'colony_count': r['colony_count_written'],
                       'mean_of_plates': '', 'log_check': '', 'worksheet_colony': ws.get(pos, ''),
                       'worksheet_check': '', 'legibility': r['legibility'], 'note': r['note'],
                       'source': f"{os.path.basename(p['pdf'])} p{p['page'] + 1}"}
                row['mean_of_plates'], row['log_check'] = _check_colony(r['plate_counts'],
                                                                        r['colony_count_written'])
                row['worksheet_check'] = _check_ws_colony(row['worksheet_colony'], r['plate_counts'],
                                                          r['colony_count_written'])
                out.append(row)
        return sorted(out, key=lambda r: r['position'])

    def _api_colony_page(self, p):
        gray = render_cached(p['pdf'], p['page'])
        scale = 1600 / max(gray.shape)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        ok, png = cv2.imencode('.png', small)
        self.api_calls += 1
        return _api_json(self.client, png.tobytes(), COLONY_PROMPT, COLONY_SCHEMA)

    def write(self, out_dir, run_label=None):
        """Write 'RunNNN - Worksheet MICs.csv' (patient isolates), 'RunNNN -
        Worksheet QC MICs.csv' (QC strains) and, if anything is unresolved,
        'RunNNN - Worksheet Review.csv'. Returns the list of CSV paths written
        (MIC files only)."""
        os.makedirs(out_dir, exist_ok=True)
        tag = run_label or f"Run{self.run:03d}"
        rows = self.rows()
        # Patient rows carry an accession (QC strains an ATCC/NCTC number); de-identified
        # copies have none, so a numeric isolate number also marks a patient isolate.
        def is_patient(r):
            sid = str(r['SPECID']).upper()
            return (bool(sid) and not sid.startswith(('ATCC', 'NCTC'))
                    or str(r['ISOLATENO']).strip().isdigit())   # '' on QC sheets
        qc = [r for r in rows if not is_patient(r)]
        pt = [r for r in rows if is_patient(r)]
        written = []
        for name, subset in ((f"{tag} - Worksheet MICs.csv", pt), (f"{tag} - Worksheet QC MICs.csv", qc)):
            if not subset:
                continue
            path = os.path.join(out_dir, name)
            with open(path, 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=EXPORT_COLUMNS + EXTRA_COLUMNS)
                w.writeheader()
                w.writerows(subset)
            written.append(path)
        colonies = self.colony_counts()
        if colonies:
            path = os.path.join(out_dir, f"{tag} - Colony Counts.csv")
            with open(path, 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=list(colonies[0]))
                w.writeheader()
                w.writerows(colonies)
            bad = sum(r['log_check'] not in ('OK', 'ROUNDED') for r in colonies)
            unconf = sum(r['worksheet_check'] == 'NOT_CONFIRMED' for r in colonies)
            self.log(f"  Colony counts: {len(colonies)} row(s); {bad} where the count isn't the mean of the "
                     f"plates; {unconf} not confirmed against the worksheet's typed row -> {os.path.basename(path)}")
        review = os.path.join(out_dir, f"{tag} - Worksheet Review.csv")
        if self.questions:
            with open(review, 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=['source', 'page', 'sheet', 'run', 'position',
                                                   'panel', 'item', 'ocr_text', 'issue'], extrasaction='ignore')
                w.writeheader()
                w.writerows(self.questions)
        elif os.path.exists(review):
            os.remove(review)
        return written

    # -- reading -----------------------------------------------------------
    def _read_pdf(self, pdf):
        doc = fitz.open(pdf)
        n = len(doc)
        doc.close()
        jobs = [(pdf, i) for i in range(n)]
        name = os.path.basename(pdf)
        if self.workers > 1 and n > 2:
            from concurrent.futures import as_completed
            out = [None] * n
            with ProcessPoolExecutor(max_workers=self.workers) as ex:
                futs = {ex.submit(read_page, j): j[1] for j in jobs}
                for k, f in enumerate(as_completed(futs), 1):
                    out[futs[f]] = f.result()
                    self.progress(f"OCR {name}: page {k} of {n}")
            return out
        res = []
        for k, j in enumerate(jobs, 1):
            res.append(read_page(j))
            self.progress(f"OCR {name}: page {k} of {n}")
        return res

    def _parse_runsheet(self, page):
        """'Samples Tested' table: Position | Isolate No | Org Code |
        Patient ID | Isolate ID | notes | colony count. Its row lines are faint,
        so cells often merge across rows; the words are grouped into text lines
        instead and each line is parsed."""
        words = [(t, b) for t, b in page_words(page) if t.strip() and b[1] > 0.08 * page['size'][1]]
        if not words:
            return
        mh = float(np.median([b[3] for _, b in words]))
        lines = []
        for t, b in sorted(words, key=lambda wb: wb[1][1] + wb[1][3] / 2):
            cy = b[1] + b[3] / 2
            if lines and abs(cy - lines[-1]['cy']) < 0.6 * mh:
                lines[-1]['w'].append((t, b))
            else:
                lines.append({'cy': cy, 'w': [(t, b)]})
        for ln in lines:
            toks = [t for t, b in sorted(ln['w'], key=lambda wb: wb[1][0])]
            if len(toks) < 4 or not re.fullmatch(r'\d{1,3}', toks[0]):
                continue
            pos = int(toks[0])
            iso = toks[1].upper()
            if iso in ('QC', 'OC', 'QG', '0C'):
                src = next((t for t in toks[2:] if re.fullmatch(r'ATCC|NCTC|ATCG|NCIC', t.upper())), None)
                if not src:
                    continue
                i = toks.index(src)
                num = [t for t in toks[i + 1:i + 3] if re.fullmatch(r'BAA|\d{3,6}', t.upper())]
                src = 'ATCC' if src.upper().startswith('AT') else 'NCTC'
                self.runsheet[pos] = {'isolate': 'QC', 'org_code': toks[2], 'subject': src,
                                      'specid': ' '.join([src] + num)}
            elif re.fullmatch(r'\d{2,5}', iso):
                ids = [normalize_specid(t) for t in toks[3:]]
                ids = [x for x in ids if x]
                # Patient ID column, then Isolate ID column
                subject = ids[0] if len(ids) > 1 else ''
                specid = ids[-1] if ids else ''
                self.runsheet[pos] = {'isolate': iso, 'org_code': toks[2],
                                      'subject': subject, 'specid': specid}

    @staticmethod
    def _rows_of(cells, tol=0.5):
        """Group cells into visual rows by vertical overlap."""
        rows = []
        for c in sorted(cells, key=_cy):
            x, y, w, h = c['box']
            for row in rows:
                ry, rh = row[0]['box'][1], row[0]['box'][3]
                ov = min(y + h, ry + rh) - max(y, ry)
                if ov > tol * min(h, rh):
                    row.append(c)
                    break
            else:
                rows.append([c])
        return rows

    def _parse_sheets(self, pages):
        """Walk isolate / QC pages in order, carrying the column layout and
        sheet identity across continuation pages."""
        blocks = {}
        model = None       # column layout of the current sheet
        sheet = None       # identity of the current sheet
        panel = None
        n_sheets = sum(p['kind'] in ('isolate', 'qc') for p in pages)
        k = 0
        for p in pages:
            if p['kind'] not in ('isolate', 'qc'):
                continue
            k += 1
            self.progress(f"Reading results: sheet page {k} of {n_sheets}  ({len(self.questions)} held so far)")
            ident = (p['kind'], p['ident'])
            if sheet is None or sheet['ident'] != ident:
                sheet = {'ident': ident, 'kind': p['kind'], 'pdf': p['pdf'], 'page': p['page']}
                model, panel = None, None
            self._parse_review_box(p, sheet)
            new_model = self._column_model(p)
            if new_model:
                model = new_model
                self._resolve_positions(model, sheet, p)
            if not model:
                self._page_unread(p, "table columns not recognised")
                continue
            before = (self._results_seen, len(self.questions))
            panel = self._parse_table(p, sheet, model, panel, blocks)
            if new_model and (self._results_seen, len(self.questions)) == before and not any(
                    q['page'] == p['page'] + 1 and q['source'] == os.path.basename(p['pdf']) for q in self.questions):
                self._page_unread(p, "no drug rows recognised")
        return blocks

    def _page_unread(self, p, why):
        """List a worksheet page nothing was read from, so it is never skipped silently."""
        kind, ident = p['kind'], p.get('ident')
        self.questions.append({
            'source': os.path.basename(p['pdf']), 'page': p['page'] + 1,
            'sheet': f"{'Isolate' if kind == 'isolate' else 'QC Bank'} {ident}" if kind else '',
            'run': self.run, 'position': '', 'panel': '', 'item': 'whole page',
            'ocr_text': ' '.join(p['header'].split())[:80],
            'issue': f"{why}; nothing was read from this page, check the sheet"})
        self.log(f"    ! Page {p['page'] + 1}: {why}; nothing was read from it")

    def _parse_review_box(self, p, sheet):
        labels = {
            'accession no': 'specid', 'patient id': 'subject',
            'sub no': 'subno', 'qc bank no': 'qc_bank',
            'qc source': 'qc_source', 'qc reference no': 'qc_ref',
            # labels may carry a lab prefix ('<lab> Isolate No')
            'isolate': 'isolate', 'isolate no': 'isolate', 'organism': 'organism',
        }
        for row in self._rows_of(p['cells']):
            row = sorted(row, key=lambda c: c['box'][0])
            for i, c in enumerate(row[:-1]):
                key = re.sub(r'[^a-z ]', '', c['text'].lower()).strip()
                key = key.replace('lsolate', 'isolate').replace('1solate', 'isolate')
                key = re.sub(r'^[a-z]{2,4} (?=isolate|organism)', '', key)   # lab prefix
                if key in labels and labels[key] not in sheet:
                    sheet[labels[key]] = row[i + 1]['text'].strip()
        if sheet['kind'] == 'qc' and 'qc_source' in sheet and 'qc_ref' in sheet:
            src = 'ATCC' if sheet['qc_source'].upper().startswith('AT') else sheet['qc_source'].upper()
            sheet['specid'] = f"{src} {sheet['qc_ref']}".strip()
        elif sheet['kind'] == 'isolate':
            for k in ('specid', 'subject'):
                if k in sheet:
                    sheet[k] = normalize_specid(sheet[k]) or sheet[k]

    # 'Run 135 - 16 - 10/21/2026' on lab copies; de-identified copies have no date
    # and may read 'Run 10 Pos 16'
    _GROUP_HDR_RE = re.compile(r'(\d+)\s*\D{1,3}\s*(\d+)\s*\D{1,4}\s*(\d{1,2}/\d{1,2}/\d{4})'
                               r'|R[uv]n\W{0,3}(\d+)\s*(?:P[o0]s\.?\s*([iIl](?!\w)|\d+)|\W{1,3}\s*(\d+))'      # 'Pos i' is Pos 1
                               r'(?![\d/])'         # 'Run 135 - 10/21/2026' has no position: 10 is the month
                               r'(?:\s*\D{1,4}\s*(\d{1,2}/\d{1,2}/\d{4}))?')

    @staticmethod
    def _hdr_parts(m):
        """(run, position, date) from a _GROUP_HDR_RE match, either form."""
        if m.group(1):
            return int(m.group(1)), int(m.group(2)), m.group(3)
        return int(m.group(4)), int(re.sub(r'\D', '1', m.group(5) or m.group(6))), m.group(7) or ''

    def _column_model(self, p):
        """Column layout from the header rows. Replicate groups come from the
        'Run 135 - 16 - 10/21/2026' group headers (they read reliably); the
        row under them holds each group's sub-columns, whose first is Result
        and whose last is Do Not Send (Result | CLSI | EUCAST | Do Not Send,
        or Result | QC Range | QC LO/IN/HI | Do Not Send). The two cells left
        of the groups are Drug and Dilutions."""
        cells = p['cells']
        W = p['size'][0]
        wide = [c for c in cells if c['box'][2] > 0.12 * W and c['box'][1] < 0.6 * p['size'][1]]
        full = [c for c in wide if self._GROUP_HDR_RE.search(c['text'].replace('\n', ' '))]
        if not full:
            full = self._groups_from_result_cells(p)
            wide = wide + full
        if not full:
            return None
        # A header whose date was misread still counts if it says "Run NNN" on
        # the same line; its position then comes from the image names / run sheet.
        y_line = np.median([c['box'][1] for c in full])
        ghs = sorted({id(c): c for c in full + [
            c for c in wide if abs(c['box'][1] - y_line) < 30
            and re.search(r'R[uv]n\W{0,3}\d', c['text'])]}.values(), key=lambda c: c['box'][0])
        gy1 = int(np.median([c['box'][1] + c['box'][3] for c in ghs]))
        hdr = sorted((c for c in cells if abs(c['box'][1] - gy1) < 25 and c['box'][3] < 200),
                     key=lambda c: c['box'][0])
        if not hdr:
            return None
        hy = int(np.median([c['box'][1] for c in hdr]))
        gx_left = ghs[0]['box'][0]
        labels = [c for c in hdr if c['box'][0] + c['box'][2] <= gx_left + 15]
        groups = []
        for gh in ghs:
            gx0, gx1 = gh['box'][0], gh['box'][0] + gh['box'][2]
            # Sub-column headers sit directly under this group's own header; on a
            # tilted scan that row is higher or lower than the page-wide median.
            gbot = gh['box'][1] + gh['box'][3]
            # (a cell spanning most of the group is a merged blank, not a column)
            sub = sorted((c for c in cells if abs(c['box'][1] - gbot) < 25 and c['box'][3] < 200
                          and gx0 - 10 <= _cx(c) <= gx1 + 10 and c['box'][2] < 0.4 * (gx1 - gx0)),
                         key=lambda c: c['box'][0])
            if not sub:
                sub = [c for c in hdr if gx0 - 10 <= _cx(c) <= gx1 + 10]
            if not sub:
                continue
            m = self._GROUP_HDR_RE.search(gh['text'].replace('\n', ' '))
            run_ocr, pos_ocr, date = self._hdr_parts(m) if m else (None, None, '')
            run_m = re.search(r'R[uv]n\W{0,3}(\d+)', gh['text'])
            run_hdr = run_ocr or (int(run_m.group(1)) if run_m else None)
            # Do Not Send is the last sub-column. When its header cell wasn't
            # detected, the last cell found is EUCAST / QC LO-IN-HI; the box is
            # then the space between that cell and the group's right edge.
            dns = None
            if len(sub) >= 3:
                last = sub[-1]['box']
                if re.search(r'send|not|do', sub[-1]['text'], re.IGNORECASE) or len(sub) >= 4:
                    dns = last
                elif gx1 - (last[0] + last[2]) > 0.5 * last[2]:
                    dns = (last[0] + last[2], last[1], gx1 - (last[0] + last[2]), last[3])
            groups.append({'x0': gx0, 'x1': gx1, 'result': sub[0]['box'],
                           'dns': dns,
                           'header_box': gh['box'],
                           'run_ocr': run_ocr, 'pos_ocr': pos_ocr,
                           'date': _export_date(date), 'run_hdr': run_hdr, 'pos': None})
        if not groups:
            return None
        # A date that didn't read is taken from another header of the same run
        dates = {g['run_hdr']: g['date'] for g in reversed(groups) if g['run_hdr'] and g['date']}
        for g in groups:
            g['date'] = g['date'] or dates.get(g['run_hdr'], '')
        for g in groups:
            g['label_right'] = gx_left      # crops for Claude / review: labels + this group only
        # Identify Drug / Dilutions by their text; a header cell that wasn't
        # detected must not shift the other one into its place.
        dil = next((c for c in labels if re.search(r'd[il1]{1,2}ut', c['text'], re.IGNORECASE)), None)
        drug = next((c for c in labels if re.search(r'dr[uv]g', c['text'], re.IGNORECASE)), None)
        if drug is None and dil is None:
            drug = labels[0] if labels else None
            dil = labels[1] if len(labels) > 1 else None
        elif drug is None:
            left = min((c['box'][0] for c in cells if c['box'][1] > hy), default=0)
            drug = {'box': (left, dil['box'][1], max(1, dil['box'][0] - left), dil['box'][3]), 'text': 'Drug'}
        return {'groups': groups, 'header_y': hy, 'page': p['page'],
                'drug_x': (drug['box'][0], drug['box'][0] + drug['box'][2]) if drug else None,
                'dil_x': (dil['box'][0], dil['box'][0] + dil['box'][2]) if dil else None,
                'label_right': gx_left}

    def _groups_from_result_cells(self, p):
        """Fallback when no 'Run 10 Pos 34' header cell was found (the ruling line
        under the group headers didn't detect, so the header text has no cell of
        its own). Each 'Result' sub-header cell starts a group that runs to the next
        one; the header text comes from the page's words just above it. Returns
        pseudo-cells shaped like detected header cells, ending at the sub-header row."""
        cells = p['cells']
        res = sorted((c for c in cells if re.fullmatch(r'\W*Res[uv][l1i|][t1]\W*', c['text'].strip(), re.IGNORECASE)
                      and c['box'][1] < 0.6 * p['size'][1]), key=lambda c: c['box'][0])
        if not res:
            return []
        right = max(c['box'][0] + c['box'][2] for c in cells)
        words = page_words(p)
        out = []
        for i, r in enumerate(res):
            x0, ry = r['box'][0], r['box'][1]
            x1 = res[i + 1]['box'][0] - 4 if i + 1 < len(res) else right
            above = sorted((wb for wb in words if x0 - 10 <= wb[1][0] + wb[1][2] / 2 <= x1
                            and ry - 3.0 * r['box'][3] <= wb[1][1] < ry - 5), key=lambda wb: wb[1][0])
            # Read line by line: a comment printed above the header would otherwise
            # be mixed into it ('Run Isolate 10 Comments Pos 34').
            lines = []
            for t, wb in sorted(above, key=lambda wb: wb[1][1]):
                if not lines or wb[1] - lines[-1][0][1][1] > 15:
                    lines.append([])
                lines[-1].append((t, wb))
            texts = [' '.join(t for t, _ in sorted(ln, key=lambda wb: wb[1][0])) for ln in lines]
            text = next((s for s in reversed(texts) if self._GROUP_HDR_RE.search(s)), None)
            if text:
                h = int(1.0 * r['box'][3])
                out.append({'box': (x0, ry - h, x1 - x0, h), 'text': text, 'words': [], 'ink': 0.0})
        return out

    def _resolve_positions(self, model, sheet, p):
        """Run positions for each replicate group. The run sheet (position ->
        isolate / QC strain) is the source of truth; the header OCR picks
        among those positions or, if unreadable, positions are assigned in the
        sheets' descending order."""
        groups = model['groups']
        if sheet['kind'] == 'isolate':
            want = ('isolate', sheet['ident'][1])
            rs_known = [pos for pos, e in self.runsheet.items() if e['isolate'] == sheet['ident'][1]]
        else:
            want = ('qc', _qc_key(sheet.get('specid', '')))
            rs_known = [pos for pos, e in self.runsheet.items()
                        if e['isolate'] == 'QC' and _qc_key(e['specid']) == want[1]]
        img_known = [pos for pos, v in self.position_map.items() if v == want]
        known, source = (img_known, 'image names') if img_known else (rs_known, 'run sheet')
        known = sorted(set(known), reverse=True)
        # Sheets can carry the isolate's earlier runs as extra columns ('Run 58 - 4').
        # A header that clearly names another run, at a position this run doesn't
        # use for the isolate, is that history: left out (pos None), not questioned.
        other = [g for g in groups if g['run_ocr'] not in (None, self.run) and g['pos_ocr'] not in known]
        for g in other:
            g['run'], g['pos'], g['other_run'] = g['run_ocr'], None, True
        groups = [g for g in groups if not g.get('other_run')]
        for g in groups:
            g['run'] = self.run if (g['run_ocr'] in (None, self.run) or known) else g['run_ocr']
        if not groups:
            return
        ocr = [g['pos_ocr'] for g in groups]
        if known:
            # Header digits that match a known position are kept; the other
            # groups take the remaining known positions in the sheets' usual
            # descending left-to-right order.
            for g in groups:
                g['pos'] = g['pos_ocr'] if g['pos_ocr'] in known else None
            # Two headers read as the same position ('Pos 111' misread as 'Pos 112'):
            # neither read can be trusted, so both columns are assigned below.
            seen = [g['pos'] for g in groups if g['pos'] is not None]
            for g in groups:
                if g['pos'] is not None and seen.count(g['pos']) > 1:
                    g['pos'] = None
            free = [k for k in known if k not in {g['pos'] for g in groups}]
            for g in groups:
                if g['pos'] is None and free:
                    g['pos'] = free.pop(0)
            got = [g['pos'] for g in groups if g['pos'] is not None]
            if got != sorted(got, reverse=True) or len(set(got)) != len(got):
                # positions run high -> low left to right; anything else is a misread
                self._question(p, sheet, None, None, 'replicate positions', ', '.join(map(str, ocr)),
                               f"replicate columns don't line up with positions {known}; not used")
                for g in groups:
                    g['pos'] = None
                return
            if any(g['pos'] is None for g in groups):
                self._question(p, sheet, None, None, 'replicate positions', ', '.join(map(str, ocr)),
                               f"more replicate columns than positions in the {source} ({known})")
        elif all(o is not None for o in ocr) and not self.position_map:
            for g in groups:
                g['pos'] = g['pos_ocr']
        elif self.position_map and all(o is not None and self.position_map.get(o, ('',))[0] == want[0]
                                       for o in ocr):
            # The sheet's strain / isolate number didn't read, but each header
            # position is one the image names give to the same kind of sample (QC
            # strain or isolate): trust the header.
            for g in groups:
                g['pos'] = g['pos_ocr']
        else:
            for g in groups:
                g['pos'] = None
            self._question(p, sheet, None, None, 'replicate positions', ', '.join(map(str, ocr)),
                           "sheet's isolate/strain not found in the image names or run sheet")

    def _parse_table(self, p, sheet, model, panel, blocks):
        cells = p['cells']
        label_right = model['label_right']
        top = model['header_y'] + 20 if p['page'] == model['page'] else 0
        leaders = [c for c in cells if c['box'][0] + c['box'][2] <= label_right + 15
                   and c['box'][1] > top and c['text'].strip()]
        if model['drug_x']:
            dx0 = model['drug_x'][0]
            leaders = [c for c in leaders if c['box'][0] >= dx0 - 40]
        leaders.sort(key=lambda c: c['box'][1])
        if model['dil_x']:
            d0, d1 = model['dil_x'][0] - 15, model['dil_x'][1]
            split = []
            for lead in leaders:
                y, h = lead['box'][1], lead['box'][3]
                dils = sorted((c for c in cells if c is not lead and d0 <= c['box'][0] <= d1
                               and y <= _cy(c) <= y + h), key=_cy)
                split += split_label_cell(lead, dils) if lead['box'][0] < d0 else [lead]
            leaders = split
        consumed = set()
        for lead in leaders:
            if id(lead) in consumed:
                continue
            ly0, lh = lead['box'][1], lead['box'][3]
            row = [c for c in cells if c is not lead and min(c['box'][1] + c['box'][3], ly0 + lh)
                   - max(c['box'][1], ly0) > 0.5 * min(c['box'][3], lh)]
            text = lead['text'].strip()
            low = text.lower()
            if is_table_end(text):
                break           # end of the susceptibility table (ID tests / custody / sign-off)
            # Panel header: the leading cell spans drug + dilution columns.
            looks_panel = re.search(r'pan|_sta|ent_|supp|ac[il1]n|pseu', low) and not drug_code(text)
            pn = match_panel(text) if looks_panel else None
            if pn:
                panel = pn
                continue
            if 'status' in low:
                self._parse_status(p, sheet, model, panel, row, blocks)
                continue
            if 'colony' in low or 'olony' in low:
                self._parse_colony_row(p, sheet, model, panel, row, blocks)
                continue
            if is_control_label(text) or 'drug' in low:
                continue
            # Drug row: leading cell is the drug name; the dilution cell next to it.
            if model['dil_x'] and lead['box'][0] >= model['dil_x'][0] - 10:
                continue        # this is a dilution cell; handled with its drug cell
            code = drug_code(text)
            dil_cell = next((c for c in row if model['dil_x'] and model['dil_x'][0] - 15 <= c['box'][0]
                             <= model['dil_x'][1]), None)
            if dil_cell is not None:
                consumed.add(id(dil_cell))
            if panel and (len(drug_names_in(text)) > 1 or self._stacked_results(model, row)):
                # Rows that couldn't be told apart: a result here could be the
                # neighbouring drug's, so none is kept.
                self._question(p, sheet, panel, None, f"drug name '{text}'", text,
                               "two table rows read as one; results not kept, check the sheet")
                continue
            if code is None:
                if panel and re.search(r'[A-Za-z]{4,}', text) and dil_cell is not None:
                    self._question(p, sheet, panel, None, f"drug name '{text}'", text,
                                   "drug name not recognised")
                continue
            if panel is None:
                continue
            rng = parse_dilution_range(dil_cell['text'] if dil_cell else '')
            for g in model['groups']:
                if g['pos'] is None:
                    continue
                key = (g['run'], g['pos'], panel)
                blk = self._block(blocks, key, sheet, g, p, panel)
                blk['results'][code] = self._read_result(p, sheet, g, row, rng, code, panel, text)
        return panel

    @staticmethod
    def _stacked_results(model, row):
        """True if a replicate has two result cells, one above the other, in this row."""
        for g in model['groups']:
            rx, _, rw, _ = g['result']
            col = [c for c in row if abs(_cx(c) - (rx + rw / 2)) < rw * 0.6 and c['box'][2] < 1.4 * rw]
            if len(col) > 1:
                return True
        return False

    def _block(self, blocks, key, sheet, g, p, panel):
        """The result block for run/position/panel. Within one file, a second
        sheet claiming the same key is a reading error (wrong position), not a
        newer result: it is reported and its values go to a throwaway block."""
        blk = blocks.get(key)
        if blk is None:
            blk = blocks[key] = self._new_block(sheet, g, p, panel)
            blk['sheet'] = sheet['ident']
        elif blk['sheet'] != sheet['ident']:
            if not blk.get('conflict'):
                blk['conflict'] = True
                self._question(p, sheet, panel, g, 'replicate positions', str(g['pos_ocr']),
                               f"position {key[1]} also claimed by {blk['sheet'][0]} {blk['sheet'][1]}; "
                               "neither sheet's values are used for it")
            return {'results': {}, 'status': None}
        return blk

    def _new_block(self, sheet, g, p, panel):
        rs = self.runsheet.get(g['pos'], {})
        if sheet['kind'] == 'isolate':
            # Review box first, then the run sheet; only readings that look like IDs.
            specid = next((normalize_specid(s) for s in (sheet.get('specid', ''), rs.get('specid', ''))
                           if normalize_specid(s)), '')
            subject = next((normalize_specid(s) for s in (sheet.get('subject', ''), rs.get('subject', ''))
                            if normalize_specid(s)), '')
        else:
            specid = sheet.get('specid') or rs.get('specid', '')
            subject = sheet.get('qc_source') or rs.get('subject', '')
        return {'pdf': sheet['pdf'], 'page': p['page'], 'panel': panel, 'status': None,
                'isolate': sheet['ident'][1] if sheet['kind'] == 'isolate' else '',
                'specid': specid, 'subject': subject,
                'subno': re.sub(r'[^0-9]', '', sheet.get('subno', '')) or '1',
                'organism': sheet.get('organism', ''), 'date': _export_date(g['date']),
                'results': {}}

    def _read_result(self, p, sheet, g, row, rng, code, panel, drug_text):
        self._results_seen += 1
        rx0, ry0, rw, rh = g['result']
        in_group = [c for c in row if g['x0'] - 5 <= _cx(c) <= g['x1'] + 5]
        res_cell = min((c for c in in_group if abs(_cx(c) - (rx0 + rw / 2)) < rw * 0.6),
                       key=lambda c: c['box'][1], default=None)
        dns_cell = None
        if g['dns']:
            dx, _, dw, _ = g['dns']
            dns_cell = min((c for c in in_group if abs(_cx(c) - (dx + dw / 2)) < dw * 0.6),
                           key=lambda c: c['box'][1], default=None)
        if dns_cell is None:
            # Header cell for Do Not Send not found: in a row of four sub-columns
            # (Result | CLSI/QC range | EUCAST/LO-IN-HI | DNS) it is the last one.
            row_cells = sorted((c for c in in_group if c['box'][3] < 2.5 * rh), key=lambda c: c['box'][0])
            if len(row_cells) >= 4:
                dns_cell = row_cells[-1]
        notes = [c['text'] for c in in_group if c['box'][2] > 0.5 * (g['x1'] - g['x0'])
                 and res_cell is not None and c['box'][1] > res_cell['box'][1] + 5 and c['text'].strip()]
        out = {'value': None, 'dns': False, 'note': ' '.join(notes).strip(), 'read_by': 'ocr'}
        if dns_cell is not None:
            # Empty '[ ]' boxes measure ~0.03 ink; a mark roughly doubles it.
            out['dns'] = dns_cell['ink'] > DNS_INK_MIN or bool(
                re.search(r'[Xx/]', dns_cell['text']) and dns_cell['ink'] > 0.05)
        if res_cell is None or (not res_cell['text'].strip() and self._inner_ink(p, res_cell) < BLANK_INK_MAX):
            # No ink where the result goes: this replicate wasn't tested on this panel
            # (sheets list an isolate's earlier runs under extra panel sections).
            out['blank'] = True
            return out
        # Questions raised below for this cell carry what's needed to settle them
        # later (by a reviewer or Claude); `out` is the result dict the block keeps.
        self._ctx_default = {'kind': 'result', 'p': p, 'g': g, 'cell': res_cell, 'rng': rng, 'code': code,
                             'drug': drug_text, 'out': out, 'panel': panel}
        if dns_cell is None:
            # Can't see the Do Not Send box: never pass the result as sendable unchecked.
            self._question(p, sheet, panel, g, code, res_cell['text'], "Do Not Send box not found")
            return out
        raw = normalize_result(res_cell['text'])
        v = validate_result(raw, rng)
        # Every cell gets a second, cell-level read. Page OCR often drops '>' and
        # '<=' ('>8' read as '8'), and both are legal, so a value is trusted only
        # when the two reads agree.
        cell_raw = self._cell_read(p, res_cell)
        cell_v = validate_result(cell_raw, rng)
        cell_q = cell_raw[:1] in ('<', '>')
        if v is not None and cell_v is not None and v != cell_v:
            tie = None if v.lstrip('<=>') == cell_v.lstrip('<=>') else self._reocr(p, res_cell, rng)
            if v.lstrip('<=>') == cell_v.lstrip('<=>'):
                v = v if v[0] in '<>' else cell_v       # keep the read that has the qualifier
                out['read_by'] = 'ocr-cell'
            elif tie in (v, cell_v):
                # page and cell reads differ ('4' vs '64'): two more cell reading modes
                # agreeing on one of the two candidates settle it
                v, out['read_by'] = tie, 'ocr-cell'
            else:
                self._question(p, sheet, panel, g, code, res_cell['text'],
                               f"page read '{v}' and cell read '{cell_raw}' disagree")
                return out
        elif v is not None and cell_v is None and cell_q and v[0] not in '<>':
            self._question(p, sheet, panel, g, code, res_cell['text'],
                           f"page read '{v}' but the cell shows a qualifier ('{cell_raw}')")
            return out
        if v is not None and rng and v[0] not in '<>' and _snap(float(v)) == _snap(rng[1]):
            # A top-of-range value without '>' is where a dropped '>' hides; both
            # reads can miss it ('>256' read twice as '256'), so it is always checked.
            if self.client is not None:
                v2 = self._ask_api(p, sheet, g, res_cell, rng, code, drug_text)
                if v2:
                    out['value'], out['read_by'] = v2, 'api'
                    return out
            self._question(p, sheet, panel, g, code, res_cell['text'],
                           f"'{v}' is the top of the range; check it isn't '>{v}'")
            return out
        if v is None:
            v = self._reocr(p, res_cell, rng)           # two reading modes must agree
            if v:
                out['read_by'] = 'ocr-cell'
        if v is not None and out['read_by'] != 'ocr':
            # The page read saw more characters than the value has ('a2' -> '2'):
            # a digit the cell reads lost (speckled print), not noise.
            glyphs = re.sub(r'[^0-9A-Za-z§$]', '', res_cell['text'])
            if len(glyphs) > len(re.sub(r'[^0-9]', '', v)):
                self._question(p, sheet, panel, g, code, res_cell['text'],
                               f"cell read '{v}' but the page shows more characters ('{res_cell['text']}')")
                return out
        if v is None and raw:
            v = repair_result(raw, rng)
            if v:
                out['read_by'] = 'ocr-repaired'
        # '1' and '4' are both legal and OCR confuses them on these scans:
        # settle by the digit's shape; if the shape is ambiguous, ask.
        m14 = re.fullmatch(r'(<=|>)?([14])', v or '')
        if m14:
            shape = glyph_1_or_4(render_cached(p['pdf'], p['page']), res_cell['box'])
            if shape and shape != m14.group(2):
                alt = validate_result((m14.group(1) or '') + shape, rng)
                if alt:
                    v, out['read_by'] = alt, 'ocr+shape'
            elif shape is None:
                v = None if self.client is None else v
                if v is None:
                    self._question(p, sheet, panel, g, code, res_cell['text'],
                                   "'1' or '4'? digit shape unclear")
                    out['value'] = None
                    return out
        if v is None and self.client is not None:
            v = self._ask_api(p, sheet, g, res_cell, rng, code, drug_text)
            if v:
                out['read_by'] = 'api'
        if v is None:
            self._question(p, sheet, panel, g, code, res_cell['text'],
                           f"result not legal for range {rng}" if rng else "result unreadable")
        out['value'] = v
        return out

    def _parse_colony_row(self, p, sheet, model, panel, row, blocks):
        """Typed 'Colony Count' row ('55 / 59 / 57'): per replicate group, or one
        merged cell across the groups on QC sheets."""
        if panel is None:
            return
        for g in model['groups']:
            if g['pos'] is None:
                continue
            gc = (g['x0'] + g['x1']) / 2
            txt = ' '.join(c['text'] for c in row if g['x0'] - 5 <= _cx(c) <= g['x1'] + 5).strip()
            if not re.search(r'\d', txt):       # merged cell spanning this group
                txt = ' '.join(c['text'] for c in row
                               if c['box'][0] <= gc <= c['box'][0] + c['box'][2]).strip()
            if re.search(r'\d', txt):
                self._block(blocks, (g['run'], g['pos'], panel), sheet, g, p, panel)['ws_colony'] = txt

    def _parse_status(self, p, sheet, model, panel, row, blocks):
        if panel is None:
            return
        gray = None
        for g in model['groups']:
            if g['pos'] is None:
                continue
            in_g = [c for c in row if g['x0'] - 5 <= _cx(c) <= g['x1'] + 5]
            # Prefer the cell holding the option words: a merged Colony Count cell
            # above can overlap the Status row and is often the widest.
            worded = [c for c in in_g if re.search(r'pprov|epea|ransf|Not', c['text'])]
            cell = max(worded or in_g, key=lambda c: c['box'][2], default=None)
            key = (g['run'], g['pos'], panel)
            blk = self._block(blocks, key, sheet, g, p, panel)
            if cell is None:
                self._question(p, sheet, panel, g, 'Status', '', "status cell not found")
                continue
            if gray is None:
                gray = render_cached(p['pdf'], p['page'])
            status, conf = status_from_cell(gray, cell)
            if status is None and self.client is not None:
                status = self._ask_api_status(p, g, cell)
            if status is None:
                self._question(p, sheet, panel, g, 'Status', cell['text'],
                               f"status tick unclear ({conf})",
                               ctx={'kind': 'status', 'p': p, 'g': g, 'cell': cell, 'blk': blk, 'panel': panel})
            blk['status'] = status

    # -- fallbacks ---------------------------------------------------------
    @staticmethod
    def _inner_ink(p, cell):
        """Dark-pixel share inside a cell, away from its ruling lines."""
        gray = render_cached(p['pdf'], p['page'])
        x, y, w, h = cell['box']
        crop = gray[y + 10:y + h - 10, x + 10:x + w - 10]
        return float((crop < 128).mean()) if crop.size else 0.0

    @staticmethod
    def _cell_image(p, cell, blur=True):
        gray = render_cached(p['pdf'], p['page'])
        x, y, w, h = cell['box']
        crop = gray[y + 5:y + h - 5, x + 5:x + w - 5]
        if crop.size == 0:
            return None
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        if blur:            # smooths the speckled, pixelated print of scanned copies
            crop = cv2.GaussianBlur(crop, (5, 5), 0)
        crop = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

    def _cell_read(self, p, cell):
        """Normalised single-line read of one result cell (unvalidated, may be '')."""
        img = self._cell_image(p, cell)
        if img is None:
            return ''
        t = pytesseract.image_to_string(img, config='--psm 7 -c tessedit_char_whitelist=0123456789.<>=,')
        return normalize_result(t)

    def _reocr(self, p, cell, rng):
        # A whitelisted re-read will produce digits from almost anything, so a
        # value is accepted only when two reading modes agree on it.
        reads = []
        for blur, psm in ((True, 7), (False, 7), (True, 13)):
            img = self._cell_image(p, cell, blur=blur)
            if img is None:
                return None
            t = pytesseract.image_to_string(
                img, config=f'--psm {psm} -c tessedit_char_whitelist=0123456789.<>=,')
            v = validate_result(normalize_result(t), rng)
            if v:
                if v in reads:
                    return v
                reads.append(v)
        return None

    @staticmethod
    def _labels_and_group(gray, g, y0, y1):
        """Rows y0:y1 of the drug/dilution label columns joined to this replicate
        group's columns only. Other replicates are cut out: given the full width,
        Claude reads the leftmost replicate's value instead of this one's."""
        lr = int(g.get('label_right') or g['x0'])
        gx0, gx1 = max(0, int(g['x0']) - 4), min(gray.shape[1], int(g['x1']) + 6)
        y0, y1 = max(0, int(y0)), min(gray.shape[0], int(y1))
        sep = np.full((y1 - y0, 14), 160, np.uint8)
        return np.hstack([gray[y0:y1, 0:lr], sep, gray[y0:y1, gx0:gx1]]), lr + 14 - gx0

    def _row_crop_png(self, p, g, cell, extra_boxes=()):
        """PNG bytes of this replicate's header + the cell's row: the drug and
        dilution labels plus this replicate group only."""
        gray = render_cached(p['pdf'], p['page'])
        x, y, w, h = cell['box']
        crop, _ = self._labels_and_group(gray, g, y - 15, y + max(h, 60) * 2)
        parts = [crop]
        if g.get('header_box'):
            hx, hy, hw, hh = g['header_box']
            hdr, _ = self._labels_and_group(gray, g, hy - 5, hy + hh * 3)
            parts = [hdr, np.full((10, crop.shape[1]), 255, np.uint8), crop]
        img = np.vstack([cv2.copyMakeBorder(c, 0, 0, 0, max(0, crop.shape[1] - c.shape[1]),
                                            cv2.BORDER_CONSTANT, value=255)[:, :crop.shape[1]]
                         for c in parts])
        ok, buf = cv2.imencode('.png', img)
        return buf.tobytes() if ok else None

    def _ask_api(self, p, sheet, g, cell, rng, code, drug_text):
        png = self._row_crop_png(p, g, cell)
        if png is None:
            return None
        allowed = []
        if rng:
            lo, hi = rng
            allowed = [f"<={fmt_value(lo)}"] + [fmt_value(s) for s in SERIES if lo < s <= hi] + [f">{fmt_value(hi)}"]
        q = (f"This is a crop of a scanned lab worksheet showing one replicate. On the left are "
             f"the drug and dilution-range labels; after the grey bar are that replicate's columns "
             f"(Result, then interpretation columns, then Do Not Send), with its header (run and "
             f"position) on top. Read the value in the Result column (the first column after the "
             f"grey bar) for the row of the drug '{drug_text}'. Include a leading '>' or '<=' if "
             f"one is printed."
             + (f" Legal values for this row are: {', '.join(allowed)}." if allowed else "")
             + " If the cell is blank or you cannot read it with confidence, say so.")
        ans = _api_json(self.client, png, q, {
            "type": "object",
            "properties": {"result": {"type": "string"},
                           "readable": {"type": "boolean"},
                           "reason": {"type": "string"}},
            "required": ["result", "readable", "reason"], "additionalProperties": False})
        self.api_calls += 1
        self._last_api = {'png': png, 'answer': (ans or {}).get('result', ''),
                          'readable': (ans or {}).get('readable'), 'reason': (ans or {}).get('reason', ''),
                          'error': '' if ans else _api_note['error'] or 'no answer'}
        if not ans or not ans.get('readable'):
            return None
        return validate_result(normalize_result(ans.get('result', '')), rng)

    def _ask_api_status(self, p, g, cell):
        png = self._row_crop_png(p, g, cell)
        if png is None:
            return None
        ans = _api_json(self.client, png,
                        "This is a crop of a scanned lab worksheet. The bottom row is a Status line "
                        "with three options: Approved, Repeat, Do Not Transfer, each with a small "
                        "box or bracket that may be ticked by hand. Which option is ticked for the "
                        "replicate column shown? Answer 'none' if no option is ticked and 'unclear' "
                        "if you cannot tell.",
                        {"type": "object",
                         "properties": {"ticked": {"type": "string",
                                                   "enum": ["Approved", "Repeat", "Do Not Transfer",
                                                            "none", "unclear"]}},
                         "required": ["ticked"], "additionalProperties": False})
        self.api_calls += 1
        t = (ans or {}).get('ticked')
        self._last_api = {'png': png, 'answer': t or '', 'readable': t not in (None, 'unclear'),
                          'reason': '', 'error': '' if ans else _api_note['error'] or 'no answer'}
        return t if t in ('Approved', 'Repeat', 'Do Not Transfer') else None

    def _question(self, p, sheet, panel, g, item, ocr_text, issue, ctx=None):
        d = self._ctx_default
        if ctx is None and d and d.get('code') == item and d.get('g') is g and d.get('p') is p:
            ctx = d                     # raised while reading this result cell
        self.questions.append({
            'source': os.path.basename(p['pdf']), 'page': p['page'] + 1,
            'sheet': f"{'Isolate' if sheet['kind'] == 'isolate' else 'QC Bank'} {sheet['ident'][1]}",
            'run': g['run'] if g else self.run, 'position': g['pos'] if g else '',
            'panel': panel or '', 'item': item, 'ocr_text': ocr_text, 'issue': issue,
            '_ctx': ctx})

    # -- settling held cells (review window or Claude) ---------------------------
    def resolvable(self):
        """Held cells that a reviewer can settle: a result or a status tick on a
        known replicate. (Position and drug-name questions stay in the review CSV.)"""
        return [q for q in self.questions if q.get('_ctx') and q['position'] != '']

    @staticmethod
    def claude_can_settle(q):
        # Claude reads the value; a Do Not Send box that wasn't found needs a person.
        return not q['issue'].startswith('Do Not Send box')

    def apply_answer(self, q, answer, by='review', dns=None):
        """Record a settled cell. Results: a legal value, or '' for blank/not tested.
        Status: 'Approved', 'Repeat' or 'Do Not Transfer'."""
        ctx = q['_ctx']
        if ctx['kind'] == 'status':
            ctx['blk']['status'] = answer
        else:
            out = ctx['out']
            out['value'] = answer or None
            out['blank'] = not answer
            out['read_by'] = by
            if dns is not None:
                out['dns'] = bool(dns)
        if q in self.questions:
            self.questions.remove(q)

    def resolve_with_claude(self, qs, progress=None):
        """Ask Claude about each held cell (a cropped row image per cell). Cells it
        reads with confidence are settled; the rest stay held. Returns the count settled."""
        progress = progress or self.progress
        if self.client is None:
            self.client = _make_client()
        if self.client is None:
            self.log("  ! Claude API not available (no ANTHROPIC_API_KEY); cells left for review.")
            return 0
        done = 0
        for i, q in enumerate(qs, 1):
            progress(f"Asking Claude: {i} of {len(qs)}  ({done} settled)")
            ctx = q['_ctx']
            self._last_api = None
            if ctx['kind'] == 'status':
                ans = self._ask_api_status(ctx['p'], ctx['g'], ctx['cell'])
            elif self.claude_can_settle(q):
                ans = self._ask_api(ctx['p'], None, ctx['g'], ctx['cell'], ctx['rng'], ctx['code'], ctx['drug'])
            else:
                ans = None
            self._record_check(q, ans)
            if ans:
                self.apply_answer(q, ans, by='api')
                done += 1
        return done

    def _record_check(self, q, final):
        """Audit row for one held cell sent to Claude: what OCR called it, what
        Claude answered, and what was kept."""
        last = self._last_api or {}
        ctx = q['_ctx']
        m = re.search(r"'([^']*)'", q['issue'])
        ocr_call = m.group(1) if m else normalize_result(q['ocr_text'] or '') if ctx['kind'] != 'status' else ''
        if final:
            outcome = 'settled' if not ocr_call or ocr_call == final else 'settled - changed'
        elif last.get('error'):
            outcome = f"not settled - {last['error']}"
        elif not last.get('readable'):
            outcome = 'not settled - Claude could not read it'
        else:
            outcome = 'not settled - answer not a legal value'
        self.claude_checks.append({
            'source': q['source'], 'page': q['page'], 'sheet': q['sheet'], 'run': q['run'],
            'position': q['position'], 'panel': q['panel'], 'item': q['item'],
            'drug': ctx.get('drug', '') if ctx['kind'] != 'status' else 'Status',
            'range': ('-'.join(fmt_value(x) for x in ctx['rng']) if ctx.get('rng') else ''),
            'why_held': q['issue'], 'ocr_text': q['ocr_text'], 'ocr_call': ocr_call,
            'claude_answer': last.get('answer', ''), 'claude_reason': last.get('reason', ''),
            'final': final or '', 'outcome': outcome, '_png': last.get('png')})

    def write_claude_checks(self, out_dir, tag):
        """'RunNNN - Claude Checks.csv' and a viewable .html with the crop Claude saw
        for each cell. Returns the paths written ([] when nothing was asked)."""
        if not self.claude_checks:
            return []
        import html as _html
        cols = [k for k in self.claude_checks[0] if not k.startswith('_')]
        csv_path = os.path.join(out_dir, f"{tag} - Claude Checks.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(self.claude_checks)
        n = len(self.claude_checks)
        counts = {}
        for r in self.claude_checks:
            k = r['outcome'].split(' - ')[0] if r['outcome'].startswith('not') else r['outcome']
            counts[k] = counts.get(k, 0) + 1
        e = _html.escape
        rows = []
        for r in self.claude_checks:
            img = (f'<img src="data:image/png;base64,{base64.b64encode(r["_png"]).decode()}">'
                   if r.get('_png') else '<i>no crop</i>')
            cls = 'chg' if r['outcome'] == 'settled - changed' else 'ok' if r['final'] else 'held'
            rows.append(
                f'<tr class="{cls}"><td>{e(r["sheet"])}<br>Pos {e(str(r["position"]))}<br>'
                f'<small>{e(r["source"])} p{r["page"]}</small></td>'
                f'<td><b>{e(r["item"])}</b><br><small>{e(r["drug"])} {e(r["range"])}</small></td>'
                f'<td class="v">{e(r["ocr_call"]) or "&ndash;"}</td>'
                f'<td class="v">{e(r["claude_answer"]) or "&ndash;"}</td>'
                f'<td class="v"><b>{e(r["final"]) or "held"}</b></td>'
                f'<td><small>{e(r["why_held"])}</small><br>{e(r["outcome"])}'
                f'{"<br><small>Claude: " + e(r["claude_reason"]) + "</small>" if r["claude_reason"] else ""}</td>'
                f'<td>{img}</td></tr>')
        summary = ' &middot; '.join(f'{e(k)}: {v}' for k, v in counts.items())
        page = f"""<!doctype html><meta charset="utf-8"><title>{tag} Claude checks</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px;background:#fff;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:6px;vertical-align:top;text-align:left}}
th{{position:sticky;top:0;background:#f4f4f4}}td.v{{font:16px ui-monospace,monospace;white-space:nowrap}}
tr.chg{{background:#fff4d6}}tr.held{{background:#fde8e8}}img{{max-width:560px;border:1px solid #ccc}}
.k span{{display:inline-block;padding:2px 8px;margin-right:6px;border-radius:4px}}</style>
<h1>{tag}: cells checked by Claude</h1>
<p>{n} held cell(s) sent to Claude ({API_MODEL}). {summary}</p>
<p class="k"><span style="background:#fff4d6">changed from the OCR call</span><span style="background:#fde8e8">still held for review</span></p>
<table><tr><th>Sheet</th><th>Item</th><th>OCR call</th><th>Claude</th><th>Kept</th><th>Why held / outcome</th><th>Crop sent to Claude</th></tr>
{''.join(rows)}</table>"""
        html_path = os.path.join(out_dir, f"{tag} - Claude Checks.html")
        with open(html_path, 'w', encoding='utf-8') as fh:
            fh.write(page)
        return [csv_path, html_path]

    def review_image(self, q, max_width=1100):
        """RGB numpy image for the review window: the replicate's header and the
        held row, with the held cell outlined in red."""
        ctx = q['_ctx']
        gray = render_cached(ctx['p']['pdf'], ctx['p']['page'])
        g, (x, y, w, h) = ctx['g'], ctx['cell']['box']
        y0 = max(0, y - int(1.2 * h))
        body, dx = self._labels_and_group(gray, g, y0, y + int(2.2 * h))
        body = cv2.cvtColor(body, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(body, (x + dx - 4, y - y0 - 4), (x + dx + w + 4, y - y0 + h + 4), (0, 0, 255), 4)
        parts = [body]
        if g.get('header_box'):
            hx, hy, hw, hh = g['header_box']
            hdr, _ = self._labels_and_group(gray, g, hy - 5, hy + hh * 2 + 10)
            hdr = cv2.cvtColor(hdr, cv2.COLOR_GRAY2BGR)
            hdr = cv2.copyMakeBorder(hdr, 0, 0, 0, max(0, body.shape[1] - hdr.shape[1]),
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255))[:, :body.shape[1]]
            parts = [hdr, np.full((12, body.shape[1], 3), 200, np.uint8), body]
        img = np.vstack(parts)
        if img.shape[1] > max_width:
            s = max_width / img.shape[1]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


BLANK_INK_MAX = 0.004       # below this, a result cell is empty (a printed '4' is ~0.03)
STATUS_TICK_MIN = 0.08      # tick ink in the bracket gap, per cap-height squared
STATUS_TICK_RATIO = 2.5     # winner must beat the runner-up by this factor

# Printed width of each option word in units of the width of the word "Not"
# (measured on Run 135 worksheets). "Not" is almost always read cleanly; the
# option words often are not, because OCR folds a hand tick into the word box.
_OPTION_UNITS = {'Approved': 2.85, 'Repeat': 2.12, 'Do Not Transfer': 0.79}
_APPROVED_W = 2.98              # Run 10 sheets, same units
_APPROVED_TO_REPEAT = 1.73      # gap from the end of "Approved" to the start of "Repeat"


def _bars(gray, x0, x1, top, bottom, cap):
    """x positions of the printed bracket bars ('|') in a status line. The bars
    run from above the capitals to below the baseline, taller than any letter
    stem, so a vertical opening of ~1.12 cap heights keeps only them."""
    y0, y1 = max(0, int(top - 0.3 * cap)), int(bottom + 0.4 * cap)
    crop = (gray[y0:y1, int(x0):int(x1)] < 128).astype(np.uint8) * 255
    if crop.size == 0:
        return [], None
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, int(1.12 * cap))))
    bars = cv2.morphologyEx(crop, cv2.MORPH_OPEN, k)
    cols = np.where(bars.max(axis=0) > 0)[0]
    xs, run = [], []
    for c in cols:
        if run and c - run[-1] > 2:
            xs.append(int(x0 + np.mean(run)))
            run = []
        run.append(c)
    if run:
        xs.append(int(x0 + np.mean(run)))
    return xs, bars


def _stroke_ink(gray, x0, x1, y0, y1, cap):
    crop = gray[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
    if crop.size == 0 or x1 - x0 < 4:
        return 0.0
    ink_ = (crop < 128).astype(np.uint8) * 255
    vert = cv2.morphologyEx(ink_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(6, int(0.9 * cap)))))
    hor = cv2.morphologyEx(ink_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(6, int(1.5 * cap)), 1)))
    strokes = ink_ & ~cv2.dilate(vert | hor, np.ones((3, 3), np.uint8))
    return float((strokes > 0).sum()) / (cap * cap)


def status_from_cell(gray, cell):
    """Which status option ('|  |Approved |  |Repeat |  |Do Not Transfer') is
    ticked by hand. Each option's tick box is the gap between the two printed
    bars just left of the option word; only diagonal pen strokes in that gap
    (extended upward, where ticks usually rise) are counted.
    Returns (status or None, debug string)."""
    x, y, w, h = cell['box']
    words = [(re.sub(r'[^A-Za-z]', '', t), b) for t, b in cell['words']]
    anchors = {}
    for t, b in words:
        tl = t.lower()
        if 'approv' in tl or tl.endswith('pproved'):
            anchors.setdefault('Approved', b)
        elif 'repea' in tl or tl.endswith('epeat'):
            anchors.setdefault('Repeat', b)
        elif tl in ('do', 'donot'):
            anchors.setdefault('Do Not Transfer', b)
    not_box = next((b for t, b in words if t == 'Not'), None)
    rep_box = next((b for t, b in words if t == 'Repeat'), None)
    if not_box is not None and rep_box is not None and not_box[3] > 1.3 * 0.78 * rep_box[3]:
        not_box = None      # 'Not' box swollen by a stray mark; size from 'Repeat' instead
    if not_box is not None:
        unit, top, cap = not_box[2], not_box[1], not_box[3]
    elif rep_box is not None:
        unit, top, cap = rep_box[2] / _OPTION_UNITS['Repeat'], rep_box[1], int(rep_box[3] * 0.78)
    else:
        return None, 'status words not readable'
    # A tick drawn through "Approved" often hides the word from OCR; place it (or
    # "Repeat") from the other word on the same line. Measured on Run 10 sheets:
    # Repeat starts 1.73 "Not"-widths after Approved ends; Approved is 2.98 wide.
    if 'Approved' not in anchors and 'Repeat' in anchors:
        r = anchors['Repeat']
        right = r[0] - _APPROVED_TO_REPEAT * unit
        anchors['Approved'] = (int(right - _APPROVED_W * unit), r[1], int(_APPROVED_W * unit), r[3])
    elif 'Repeat' not in anchors and 'Approved' in anchors and rep_box is None:
        a = anchors['Approved']
        left = a[0] + a[2] + _APPROVED_TO_REPEAT * unit
        if left + _OPTION_UNITS['Repeat'] * unit < x + w:
            anchors['Repeat'] = (int(left), a[1], int(_OPTION_UNITS['Repeat'] * unit), a[3])
    if len(anchors) < 2:
        return None, f'only {len(anchors)} option word(s) found'
    cap = max(cap, 15)
    scores = {}
    for k, b in anchors.items():
        # Some layouts put "Do Not Transfer" on a second line: measure each option
        # on its own line (its word's top), not at the height of the word "Not".
        ltop = b[1] if 0.5 * cap <= b[3] <= 1.8 * cap else top
        bars, _ = _bars(gray, x + 2, x + w - 2, ltop, ltop + cap, cap)
        start = b[0] + b[2] - _OPTION_UNITS[k] * unit
        inner = min(bars, key=lambda bx: abs(bx - start), default=None)
        if inner is None or abs(inner - start) > 0.45 * unit:
            inner = start - 0.1 * unit
        outer = max((bx for bx in bars if inner - 1.7 * unit <= bx <= inner - 0.35 * unit), default=None)
        if outer is None:
            outer = inner - 1.0 * unit
        # Approved is the first option: nothing is printed left of its outer
        # bar, and ticks there usually start left of that bar.
        left = outer - 0.5 * unit if k == 'Approved' else outer + 4
        scores[k] = _stroke_ink(gray, left, inner - 4, ltop - 0.9 * cap, ltop + 1.3 * cap, cap)
    best = max(scores, key=scores.get)
    rest = max([v for k2, v in scores.items() if k2 != best], default=0.0)
    dbg = ' '.join(f"{k}={v:.2f}" for k, v in scores.items()) + f" cap={cap} bars={len(bars)}"
    if rest >= STATUS_TICK_MIN:
        # Two options carry a mark: usually a correction (a tick crossed out and
        # another ticked, with initials). A crossed-out tick can outscore the real
        # one, so this is never decided from ink alone.
        return None, 'two options marked (correction?) ' + dbg
    if scores[best] >= STATUS_TICK_MIN and scores[best] >= STATUS_TICK_RATIO * rest:
        return best, dbg
    return None, dbg


def _export_date(d):
    """'09/06/2026' -> '9/6/2026'; '' for no date or an impossible (misread) one."""
    m = re.match(r'(\d{1,2})/(\d{1,2})/(\d{4})', d or '')
    try:
        return '{0.month}/{0.day}/{0.year}'.format(datetime(int(m[3]), int(m[1]), int(m[2]))) if m else ''
    except ValueError:
        return ''


# ---------------------------------------------------------------------------
# Colony counts (run log, handwritten)
# ---------------------------------------------------------------------------
COLONY_SCHEMA = {
    "type": "object",
    "properties": {"rows": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "position": {"type": "integer", "description": "Printed Position number of the row"},
            "plate_counts": {"type": "array", "items": {"type": "number"},
                             "description": "Plate counts written in Notes/Comments, in order, "
                                            "excluding any that are struck out"},
            "struck_out": {"type": "string", "description": "Struck-out writing in the row, else ''"},
            "colony_count_written": {"type": "string",
                                     "description": "Colony Count column exactly as written, '' if blank"},
            "legibility": {"type": "string", "enum": ["clear", "uncertain"]},
            "note": {"type": "string", "description": "What is uncertain, else ''"},
        },
        "required": ["position", "plate_counts", "struck_out", "colony_count_written", "legibility", "note"],
        "additionalProperties": False}}},
    "required": ["rows"],
    "additionalProperties": False,
}

COLONY_PROMPT = """This is a page of a laboratory run log. Its 'Samples Tested' table has a Position
column on the left and, on the right, a Notes/Comments column and a Colony Count column. The
table may be split across the page, with the Notes and Colony Count cells on the right lined up
with the Position rows on the left.

Some rows have handwritten plate counts in Notes/Comments (for example '55/59') and a handwritten
colony count (for example '57'). For every row that has handwriting in Notes/Comments or Colony
Count, give the printed Position of that row, the plate counts as written, any struck-out writing,
and the colony count as written. Copy what is written; do not calculate or correct anything. If a
digit could be read two ways, give the likelier reading, set legibility to 'uncertain' and say why
in note. Skip rows with no handwriting."""


def _fmt_count(v):
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _num(text):
    m = re.search(r'\d+(?:\.\d+)?', (text or '').replace(',', '.'))
    return float(m.group(0)) if m else None


def _check_colony(counts, written):
    """(mean of plate counts, check) where check is OK (equal), ROUNDED (within 0.5),
    MISMATCH, or NO_COUNTS / NO_COLONY_COUNT."""
    if not counts:
        return '', 'NO_COUNTS'
    mean = sum(counts) / len(counts)
    w = _num(written)
    if w is None:
        return _fmt_count(mean), 'NO_COLONY_COUNT'
    d = abs(mean - w)
    return _fmt_count(mean), 'OK' if d < 0.01 else 'ROUNDED' if d <= 0.5 else 'MISMATCH'


def _check_ws_colony(ws_text, counts, written):
    """The worksheet's typed 'a / b / c' row (read by local OCR) against the log:
    OK when every log number is found in it, NOT_CONFIRMED otherwise (the OCR of
    that small typed row is often noisy, so a difference is a prompt to look, not a
    finding), or '' when the worksheet has no colony count."""
    nums = [float(n) for n in re.findall(r'\d+(?:\.\d+)?', (ws_text or '').replace(',', '.'))]
    if not nums:
        return ''
    log_vals = list(counts) + ([_num(written)] if _num(written) is not None else [])
    found = all(any(abs(a - b) < 0.01 for b in nums) for a in log_vals)
    return 'OK' if found and log_vals else 'NOT_CONFIRMED'


# ---------------------------------------------------------------------------
# Claude API (questions only)
# ---------------------------------------------------------------------------
def _make_client():
    """Anthropic client if credentials are configured, else None (questions
    then go to the review CSV instead)."""
    try:
        import anthropic
    except ImportError:
        return None
    if not (os.environ.get('ANTHROPIC_API_KEY') or os.environ.get('ANTHROPIC_AUTH_TOKEN')
            or os.path.isdir(os.path.expanduser('~/.config/anthropic'))):
        return None
    try:
        return anthropic.Anthropic()
    except Exception:
        return None


# Last API outcome, for the audit of what Claude was asked ('' = answered).
_api_note = {'error': ''}


def _api_cache_dir():
    """Saved Claude answers, keyed by the exact request, so a rerun of the same
    worksheets doesn't pay twice. Local only (holds worksheet-derived answers)."""
    d = os.environ.get('MTR_CLAUDE_CACHE') or os.path.join(
        os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), 'microtiter-read-overlay', 'claude_cache')
    os.makedirs(d, exist_ok=True)
    return d


def _api_json(client, png_bytes, question, schema):
    import hashlib
    key = hashlib.sha256(json.dumps([API_MODEL, question, schema], sort_keys=True).encode()
                         + png_bytes).hexdigest()
    path = os.path.join(_api_cache_dir(), key + '.json')
    if os.path.isfile(path):
        try:
            with open(path, encoding='utf-8') as fh:
                _api_note['error'] = ''
                return json.load(fh)
        except (OSError, ValueError):
            pass
    ans = _api_json_call(client, png_bytes, question, schema)
    if ans is not None:
        _api_note['error'] = ''
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(ans, fh)
    return ans


def _api_json_call(client, png_bytes, question, schema):
    import anthropic
    try:
        resp = client.beta.messages.create(
            model=API_MODEL,
            max_tokens=2000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium",
                           "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.standard_b64encode(png_bytes).decode()}},
                {"type": "text", "text": question}]}],
        )
    except anthropic.RateLimitError:
        _api_note['error'] = 'rate limited'
        print("  ! Claude API rate limited; question left for review.")
        return None
    except anthropic.APIStatusError as e:
        _api_note['error'] = f"API error {e.status_code}"
        print(f"  ! Claude API error {e.status_code}: {e.message}")
        return None
    except anthropic.APIConnectionError:
        _api_note['error'] = 'API unreachable'
        print("  ! Claude API unreachable; question left for review.")
        return None
    if resp.stop_reason in ('refusal', 'max_tokens'):
        _api_note['error'] = f"stopped: {resp.stop_reason}"
        return None
    text = next((b.text for b in resp.content if b.type == 'text'), None)
    try:
        return json.loads(text) if text else None
    except json.JSONDecodeError:
        _api_note['error'] = 'answer not JSON'
        return None


# ---------------------------------------------------------------------------
# Convenience entry point used by the GUI
# ---------------------------------------------------------------------------
def build_worksheet_csvs(run_number, pdf_paths, out_dir, use_api=True, log=print,
                         position_map=None, review=None, progress=None):
    """Read the worksheets for one run and write the CSVs into `out_dir`.
    Reuses the CSVs from a previous read of the same PDFs (same names, sizes
    and modified times) when nothing was left held. Returns (csv_paths, n_questions).

    review: optional callable(reader) run after reading and before writing. The
    reader then makes no API calls on its own; the callable settles held cells
    (reader.resolvable(), apply_answer, resolve_with_claude) and sets
    reader.colony_allowed. Used by the GUI's cost check and review window."""
    tag = f"Run{run_number:03d}"
    existing = [os.path.join(out_dir, f"{tag} - Worksheet MICs.csv"),
                os.path.join(out_dir, f"{tag} - Worksheet QC MICs.csv")]
    existing = [e for e in existing if os.path.isfile(e)]
    stamp = os.path.join(out_dir, f".{tag}_worksheets.json")
    sig = [list(s) for s in sorted((os.path.basename(p), os.path.getsize(p), int(os.path.getmtime(p)))
                                   for p in pdf_paths)]
    pm_sig = sorted([k, list(v)] for k, v in (position_map or {}).items())
    if existing and os.path.isfile(stamp):
        try:
            with open(stamp, encoding='utf-8') as fh:
                prev = json.load(fh)
            if (prev.get('sources') == sig and prev.get('positions') == pm_sig
                    and (review is None or not prev.get('questions'))):
                log(f"  Worksheet CSVs for Run {run_number} are up to date - reusing.")
                return existing, prev.get('questions', 0)
        except (OSError, ValueError):
            pass
    reader = WorksheetReader(run_number, use_api=use_api, log=log, position_map=position_map,
                             defer_api=review is not None, progress=progress).read(pdf_paths)
    if review is not None:
        review(reader)
    paths = reader.write(out_dir, tag)
    try:
        for p in reader.write_claude_checks(out_dir, tag):
            log(f"  + {p}")
    except PermissionError as e:
        log(f"  ! Claude check report not written (file open elsewhere? close it and rerun): {e.filename}")
    n_rows = len(reader.rows())
    log(f"  Worksheet results kept: {n_rows}  |  questions sent to Claude: {reader.api_calls}"
        f"  |  left for review: {len(reader.questions)}")
    with open(stamp, 'w', encoding='utf-8') as fh:
        json.dump({'sources': sig, 'positions': pm_sig, 'questions': len(reader.questions)}, fh)
    return paths, len(reader.questions)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run', type=int)
    ap.add_argument('pdfs', nargs='*')
    ap.add_argument('--find', help="'Raw images' root folder to search for this run's PDFs")
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--images', help="BMD image folder for this run (positions from image names)")
    ap.add_argument('--no-api', action='store_true', help="never call the Claude API")
    a = ap.parse_args(argv)
    pdfs = list(a.pdfs) or find_worksheet_pdfs(a.find, a.run)
    if not pdfs:
        sys.exit("No worksheet PDFs found.")
    pm = position_map_from_images(a.images, a.run) if a.images else None
    reader = WorksheetReader(a.run, use_api=not a.no_api, position_map=pm).read(pdfs)
    for p in reader.write(a.out_dir):
        print("wrote", p)
    print(f"{len(reader.rows())} results, {reader.api_calls} API questions, "
          f"{len(reader.questions)} left for review")


if __name__ == '__main__':
    main()
