import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import pandas as pd
import re
import os
import json


# ---------------------------------------------------------------------------
# Grid calibration data (produced by calibrate_grid_bounds.py)
# Loaded once at import time; None if the file has not been generated yet.
# ---------------------------------------------------------------------------
_CALIBRATION_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 'grid_calibration.json')
_GRID_CALIBRATION = None
try:
    with open(_CALIBRATION_PATH) as _f:
        _GRID_CALIBRATION = json.load(_f)
    print(f"[calibration] Loaded grid_calibration.json "
          f"({_GRID_CALIBRATION['n_images']} images, "
          f"L={_GRID_CALIBRATION['avg_left_frac']:.3f} "
          f"T={_GRID_CALIBRATION['avg_top_frac']:.3f} "
          f"R={_GRID_CALIBRATION['avg_right_frac']:.3f} "
          f"B={_GRID_CALIBRATION['avg_bottom_frac']:.3f})")
except FileNotFoundError:
    pass


# Column labels for Ent Panel 2_v3 plates (col_index -> list of labels per row A-H)
ACIN_PANEL_LABELS = {
    0: [" AMP-SUB 512", "", " FEP 512", " PIP-TAZ 1024",
        " MIN 32", " CIP 8", " SUL-DUR 32", " AMK 256"],
    1: [" AMP-SUB 256", "", " FEP 256", " PIP-TAZ 512",
        " MIN 16", " CIP 4", " SUL-DUR 16", " AMK 128"],
    2: [" AMP-SUB 128", "", " FEP 128", " PIP-TAZ 256",
        " MIN 8", " CIP 2", " SUL-DUR 8", " AMK 64"],
    3: [" AMP-SUB 64", "", " FEP 64", " PIP-TAZ 128",
        " MIN 4", " CIP 1", " SUL-DUR 4", " AMK 32"],
    4: [" AMP-SUB 32", "", " FEP 32", " PIP-TAZ 64",
        " MIN 2", " CIP 0.5", " SUL-DUR 2", " AMK 16"],
    5: [" AMP-SUB 16", "", " FEP 16", " PIP-TAZ 32",
        " MIN 1", " CIP 0.25", " SUL-DUR 1", " AMK 8"],
    6: [" AMP-SUB 8", "", " FEP 8", " PIP-TAZ 16",
        " MIN 0.5", " CIP 0.125", " SUL-DUR 0.5", " AMK 4"],
    7: [" AMP-SUB 4", "", " FEP 4", " PIP-TAZ 8",
         " MIN 0.25", " CIP 0.06", " SUL-DUR <=0.25", " AMK 2"],
    8: [" AMP-SUB 2", "", " FEP 2", " PIP-TAZ 4",
         " MIN <=0.12", " CIP <=0.03", "", " AMK 1"],
    9: [" AMP-SUB 1", "", " FEP 1", " PIP-TAZ 2",
         "", "", "", " AMK <=0.5"],
    10: [" AMP-SUB 0.5", "", " FEP 0.5", " PIP-TAZ 1",
         "", "", "", ""],
    11: [" AMP-SUB <=0.25", "", " FEP <=0.25", " PIP-TAZ <=0.5",
         "", "", " GC", " NC"]
}

ACIN_SUPP_PANEL_LABELS = {
    0: [" MEM 128", "", " MEM 128", "",
         " MEM 128", "", "", ""],
    1: [" MEM 64", "", " MEM 64", "",
         " MEM 64", "", "", ""],
    2: [" MEM 32", "", " MEM 32", "",
         " MEM 32", "", "", ""],
    3: [" MEM 16", "", " MEM 16", "",
         " MEM 16", "", "", ""],
    4: [" MEM 8", "", " MEM 8", "",
         " MEM 8", "", "", ""],
    5: [" MEM 4", "", " MEM 4", "",
         " MEM 4", "", "", ""],
    6: [" MEM 2", "", " MEM 2", "",
         " MEM 2", "", "", ""],
    7: [" MEM 1", "", " MEM 1", "",
         " MEM 1", "", "", ""],
    8: [" MEM 0.5", "", " MEM 0.5", "",
         " MEM 0.5", "", "", ""],
    9: [" MEM 0.25", "", " MEM 0.25", "",
         " MEM 0.25", "", "", ""],
    10: [" MEM 0.12", "", " MEM 0.12", "",
         " MEM 0.12", "", "", ""],
    11: [" MEM <=0.06", "", " MEM <=0.06", "",
         " MEM <=0.06", " GC", "", " NC"],
}

ENT_PANEL_2V3_LABELS = {
    3: [" AMX-CLA 128", " AMX-CLA 64", " AMX-CLA 32", " AMX-CLA 16",
        " AMX-CLA 8", " AMX-CLA 4", " AMX-CLA 2", " AMX-CLA <=1"],
    4: [" FEP 256", " FEP 128", " FEP 64", " FEP 32",
        " FEP 16", " FEP 8", " FEP 4", " FEP 2"],
    5: [" FEP 1", " FEP 0.5", " FEP 0.25", " FEP 0.12",
        " FEP <=0.06", " LEV 0.12", " LEV 0.06", " LEV <=0.03"],
    6: [" LEV 32", " LEV 16", " LEV 8", " LEV 4",
        " LEV 2", " LEV 1", " LEV 0.5", " LEV 0.25"],
    7: [" CRO 256", " CRO 128", " CRO 64", " CRO 32",
        " CRO 16", " CRO 8", " CRO 4", " CRO 2"],
    8: [" CRO 1", " CRO 0.5", " CRO 0.25", " CRO 0.12",
        " CRO 0.06", " CRO <=0.03", " CFZ 0.5", " CFZ <=0.25"],
    9: [" CFZ 128", " CFZ 64", " CFZ 32", " CFZ 16",
        " CFZ 8", " CFZ 4", " CFZ 2", " CFZ 1"],
    10: ["", "", " NIT 64", " NIT 32",
         " NIT 16", " NIT 8", " NIT 4", " NIT <=2"],
    11: [" CAZ 128", " CAZ 64", " CAZ 32", " CAZ 16",
         " CAZ 8", " CAZ <=4", " GC", " NC"]
}
PSEU_PANEL_LABELS = {
    0: [" PIP-TAZ 1024", " C-T 256", " FEP 512", " LEV 32",
        " MEM 128", " CAZ-AVI 256", " CAZ 64"],
    1: [" PIP-TAZ 512", " C-T 128", " FEP 256", " LEV 16",
        " MEM 64", " CAZ-AVI 128", " CAZ 32"],
    2: [" PIP-TAZ 256", " C-T 64", " FEP 128", " LEV 8",
        " MEM 32", " CAZ-AVI 64", " CAZ 16"],
    3: [" PIP-TAZ 128", " C-T 32", " FEP 64", " LEV 4",
        " MEM 16", " CAZ-AVI 32", " CAZ 8"],
    4: [" PIP-TAZ 64", " C-T 16", " FEP 32", " LEV 2",
        " MEM 8", " CAZ-AVI 16", " CAZ 4"],
    5: [" PIP-TAZ 32", " C-T 8", " FEP 16", " LEV 1",
        " MEM 4", " CAZ-AVI 8", " CAZ 2"],
    6: [" PIP-TAZ 16", " C-T 4", " FEP 8", " LEV 0.5",
        " MEM 2", " CAZ-AVI 4", " CAZ 1"],
    7: [" PIP-TAZ 8", " C-T 2", " FEP 4", " LEV 0.25",
         " MEM 1", " CAZ-AVI 2", " CAZ 0.5"],
    8: [" PIP-TAZ 4", " C-T 1", " FEP 2", " LEV 0.12",
         " MEM 0.5", " CAZ-AVI 1", " CAZ 0.25"],
    9: [" PIP-TAZ 2", " C-T 0.5", " FEP 1", " LEV 0.06",
         " MEM 0.25", " CAZ-AVI 0.5", " CAZ 0.12"],
    10: [" PIP-TAZ 1", " C-T 0.25", " FEP 0.5", " LEV 0.03",
         " MEM 0.12", " CAZ-AVI 0.25", " CAZ 0.06"],
    11: [" PIP-TAZ <=0.5", " C-T <=0.12", " FEP <=0.25", " LEV <=0.015",
         " MEM <=0.06", " CAZ-AVI <=0.12", " GC", " NC"]
}
STA_v2_PANEL_LABELS = {
    0: [" DAP 8", " DAP 4", " DAP 2", " DAP 1",
        " DAP 0.5", " DAP 0.25", " DAP 0.12", " DAP <=0.06"],
    1: [" LZD 64", " LZD 32", " LZD 16", " LZD 8",
        " LZD 4", " LZD 2", " LZD 1", " LZD <=0.5"],
    2: [" MIN 128", " MIN 64", " MIN 32", " MIN 16",
        " MIN 8", " MIN 4", " MIN 2", " MIN 1"],
    3: [" MIN 0.5", " MIN 0.25", " MIN 0.12", " MIN 0.06",
        " MIN <=0.03", " LEV 0.12", " LEV 0.06", " LEV <=0.03"],
    4: [" LEV 32", " LEV 16", " LEV 8", " LEV 4",
        " LEV 2", " LEV 1", " LEV 0.5", " LEV 0.25"],
    5: [" LEV 64", " FOX 32", " FOX 16", " FOX 8",
        " FOX 4", " FOX 2", " FOX <=1", " VAN <=0.25"],
    6: [" VAN 64", " VAN 32", " VAN 16", " VAN 8",
        " VAN 4", " VAN 2", " VAN 1", " VAN 0.5"],
    7: [" VAN 128", "", "", " NIT 64",
         " NIT 32", " NIT 16", " NIT 8", " NIT <=4"],
    8: [" OXA 32", " OXA 16", " OXA 8", " OXA 4",
         " OXA 2", " OXA 1", " OXA 0.5", " OXA 0.25"],
    9: [" OXA 0.12", " OXA <=0.06", " TMP-SMX 4", " TMP-SMX 2",
         " TMP-SMX 1", " TMP-SMX <=0.5", " CPT 0.12", " CPT <=0.06"],
    10: [" CPT 32", " CPT 16", " CPT 8", " CPT 4",
         " CPT 2", " CPT 1", " CPT 0.5", " CPT 0.25"],
    11: [" DOX 8", " DOX 4", " DOX 2", " DOX 1",
         " DOX 0.5", " DOX <=0.25", " GC", " NC"]
}
ENT_SUPP_PANEL_LABELS = {
    0: [" AMK 256", " TMP-SMX 32", " ETP 8", " FOX 128",
         "", "", "", ""],
    1: [" AMK 128", " TMP-SMX 16", " ETP 4", " FOX 64",
         "", "", "", ""],
    2: [" AMK 64", " TMP-SMX 8", " ETP 2", " FOX 32",
         "", "", "", ""],
    3: [" AMK 32", " TMP-SMX 4", " ETP 1", " FOX 16",
         "", "", "", ""],
    4: [" AMK 16", " TMP-SMX 2", " ETP 0.5", " FOX 8",
         "", "", "", ""],
    5: [" AMK 8", " TMP-SMX 1", " ETP 0.25", " FOX 4",
         "", "", "", ""],
    6: [" AMK 4", " TMP-SMX 0.5", " ETP 0.125", " FOX 2",
         "", "", "", ""],
    7: [" AMK <=2", " TMP-SMX <=0.25", " ETP <=0.06", " FOX 1",
         "", "", "", ""],
    8: ["", "", "", " FOX <=0.5",
         "", "", "", ""],
    9: ["", "", "", "",
         "", "", "", ""],
    10: ["", "", "", "",
         "", "", "", ""],
    11: ["", "", "", "",
         "", "", " GC", " NC"],
}

ENT_PANEL_1v2_LABELS = {
    0: [" CIP 8", " AMP-SUB 512", " PIP-TAZ 512", " MIN 256",
        " MEM 64", " C-T 128", "", " CAZ-AVI 256"],
    1: [" CIP 4", " AMP-SUB 256", " PIP-TAZ 256", " MIN 128",
        " MEM 32", " C-T 64", "", " CAZ-AVI 128"],
    2: [" CIP 2", " AMP-SUB 128", " PIP-TAZ 128", " MIN 64",
        " MEM 16", " C-T 32", "", " CAZ-AVI 64"],
    3: [" CIP 1", " AMP-SUB 64", " PIP-TAZ 64", " MIN 32",
        " MEM 8", " C-T 16", "", " CAZ-AVI 32"],
    4: [" CIP 0.5", " AMP-SUB 32", " PIP-TAZ 32", " MIN 16",
        " MEM 4", " C-T 8", "", " CAZ-AVI 16"],
    5: [" CIP 0.25", " AMP-SUB 16", " PIP-TAZ 16", " MIN 8",
        " MEM 2", " C-T 4", "", " CAZ-AVI 8"],
    6: [" CIP 0.12", " AMP-SUB 8", " PIP-TAZ 8", " MIN 4",
        " MEM 1", " C-T 2", "", " CAZ-AVI 4"],
    7: [" CIP 0.06", " AMP-SUB 4", " PIP-TAZ 4", " MIN 2",
         " MEM 0.5", " C-T 1", "", " CAZ-AVI 2"],
    8: [" CIP <=0.03", " AMP-SUB 2", " PIP-TAZ 2", " MIN 1",
         " MEM 0.25", " C-T 0.5", "", " CAZ-AVI 1"],
    9: ["", " AMP-SUB 1", " PIP-TAZ 1", " MIN 0.5",
         " MEM 0.12", " C-T 0.25", "", " CAZ-AVI 0.5"],
    10: ["", " AMP-SUB 0.5", " PIP-TAZ 0.5", " MIN 0.25",
         " MEM 0.06", " C-T 0.12", "", " CAZ-AVI <=0.25"],
    11: ["", " AMP-SUB <=0.25", " PIP-TAZ <=0.25", " MIN <=0.12",
         " MEM <=0.03", " C-T <=0.06", " GC", " NC"]
}

ENT_PANEL_Phase2_2V4_LABELS = {
    0: [" AMK 256", " AMK 128", " AMK 64", " AMK 32",
        " AMK 16", " AMK 8", " AMK 4", " AMK <=2"],
    1: [" TMP-SMX 32", " TMP-SMX 16", " TMP-SMX 8", " TMP-SMX 4",
        " TMP-SMX 2", " TMP-SMX 1", " TMP-SMX 0.5", " TMP-SMX <=0.25"],
    2: [" ETP 8", " ETP 4", " ETP 2", " ETP 1",
        " ETP 0.5", " ETP 0.25", " ETP 0.12", " ETP <=0.06"],
    3: [" AMX-CLA 128", " AMX-CLA 64", " AMX-CLA 32", " AMX-CLA 16",
        " AMX-CLA 8", " AMX-CLA 4", " AMX-CLA 2", " AMX-CLA <=1"],
    4: [" FEP 256", " FEP 128", " FEP 64", " FEP 32",
        " FEP 16", " FEP 8", " FEP 4", " FEP 2"],
    5: [" FEP 1", " FEP 0.5", " FEP 0.25", " FEP 0.12",
        " FEP <=0.06", " LEV 0.12", " LEV 0.06", " LEV <=0.03"],
    6: [" LEV 32", " LEV 16", " LEV 8", " LEV 4",
        " LEV 2", " LEV 1", " LEV 0.5", " LEV 0.25"],
    7: [" CRO 256", " CRO 128", " CRO 64", " CRO 32",
        " CRO 16", " CRO 8", " CRO 4", " CRO 2"],
    8: [" CRO 1", " CRO 0.5", " CRO 0.25", " CRO 0.12",
        " CRO 0.06", " CRO <=0.03", " CFZ 0.5", " CFZ <=0.25"],
    9: [" CFZ 128", " CFZ 64", " CFZ 32", " CFZ 16",
        " CFZ 8", " CFZ 4", " CFZ 2", " CFZ 1"],
    10: ["", "", " NIT 64", " NIT 32",
         " NIT 16", " NIT 8", " NIT 4", " NIT <=2"],
    11: [" CAZ 128", " CAZ 64", " CAZ 32", " CAZ 16",
         " CAZ 8", " CAZ <=4", " GC", " NC"]
}

ENT_PANEL_Phase2_1_LABELS = {
    0: [" CIP 8", " AMP-SUB 512", " PIP-TAZ 512", " MIN 256",
        " MEM 64", " C-T 128", " FOX 128", ""],
    1: [" CIP 4", " AMP-SUB 256", " PIP-TAZ 256", " MIN 128",
        " MEM 32", " C-T 64", " FOX 64", " CAZ-AVI 128"],
    2: [" CIP 2", " AMP-SUB 128", " PIP-TAZ 128", " MIN 64",
        " MEM 16", " C-T 32", " FOX 32", " CAZ-AVI 64"],
    3: [" CIP 1", " AMP-SUB 64", " PIP-TAZ 64", " MIN 32",
        " MEM 8", " C-T 16", " FOX 16", " CAZ-AVI 32"],
    4: [" CIP 0.5", " AMP-SUB 32", " PIP-TAZ 32", " MIN 16",
        " MEM 4", " C-T 8", " FOX 8", " CAZ-AVI 16"],
    5: [" CIP 0.25", " AMP-SUB 16", " PIP-TAZ 16", " MIN 8",
        " MEM 2", " C-T 4", " FOX 4", " CAZ-AVI 8"],
    6: [" CIP 0.12", " AMP-SUB 8", " PIP-TAZ 8", " MIN 4",
        " MEM 1", " C-T 2", " FOX 2", " CAZ-AVI 4"],
    7: [" CIP 0.06", " AMP-SUB 4", " PIP-TAZ 4", " MIN 2",
         " MEM 0.5", " C-T 1", " FOX 1", " CAZ-AVI 2"],
    8: [" CIP <=0.03", " AMP-SUB 2", " PIP-TAZ 2", " MIN 1",
         " MEM 0.25", " C-T 0.5", " FOX <=0.5", " CAZ-AVI 1"],
    9: ["", " AMP-SUB 1", " PIP-TAZ 1", " MIN 0.5",
         " MEM 0.12", " C-T 0.25", "", " CAZ-AVI 0.5"],
    10: ["", " AMP-SUB 0.5", " PIP-TAZ 0.5", " MIN 0.25",
         " MEM 0.06", " C-T 0.12", "", " CAZ-AVI <=0.25"],
    11: ["", " AMP-SUB <=0.25", " PIP-TAZ <=0.25", " MIN <=0.12",
         " MEM <=0.03", " C-T <=0.06", " GC", " NC"]
}

# Breakpoint thresholds for each panel.
# upper: MIC value whose cell gets a red (resistance) line on its high-MIC edge.
# lower: MIC value whose cell gets a yellow (susceptibility) line on its low-MIC edge.
# None means that line is omitted for this antibiotic.
# organisms: if present, breakpoint only applies when the isolate organism matches one of the listed names.
# Antibiotics with organism-dependent values use a list of rules; the first matching rule is used.
PANEL_BREAKPOINTS = {
    # ── ACIN Panel (vertical: MIC decreases right, higher MIC to left) ────────
    "ACIN Panel": {
        "orientation": "vertical",
        "antibiotics": {
            "AMP-SUB":  {"upper": 32,  "lower": 8},
            "FEP":      {"upper": None, "lower": None},
            "PIP-TAZ":  {"upper": 128,  "lower": 16},
            "MIN":     {"upper": 4, "lower": 1},
            "CIP":     {"upper": 4,  "lower": 1},
            "SUL-DUR": {"upper": 16,  "lower": 4},
            "AMK":     {"upper": 64, "lower": 16},
        },
    },
    # ── ACIN SUPP Panel (vertical: MIC decreases right, higher MIC to left) ────────
    "ACIN Supp Panel": {
        "orientation": "vertical",
        "antibiotics": {
            "MEM":  {"upper": 8,  "lower": 2}
        },
    },
    # ── Ent Panel 2_v3 (horizontal: MIC decreases down rows) ──────────────────
    "Ent Panel 2_v3": {
        "orientation": "horizontal",
        "antibiotics": {
            "LEV":     {"upper": 2,  "lower": 0.5},
            "AMX-CLA": {"upper": 32, "lower": 8},
            "CRO":     {"upper": 4,  "lower": 1},
            "FEP":     {"upper": 16,  "lower": 2},
            "CFZ":     {"upper": 8,  "lower": 2},
            "NIT":     {"upper": 128, "lower": 32},
            "CAZ":     {"upper": 16,  "lower": 4},
        },
    },
    # ── ENT Panel 2_v4 / Phase 2 (horizontal: MIC decreases down rows) ────────
    # Same as Ent Panel 2_v3 plus AMK/TMP-SMX/ETP folded in from ENT Supp.
    "ENT Panel 2_v4": {
        "orientation": "horizontal",
        "antibiotics": {
            "LEV":     {"upper": 2,  "lower": 0.5},
            "AMX-CLA": {"upper": 32, "lower": 8},
            "CRO":     {"upper": 4,  "lower": 1},
            "FEP":     {"upper": 16,  "lower": 2},
            "CFZ":     {"upper": 8,  "lower": 2},
            "NIT":     {"upper": 128, "lower": 32},
            "CAZ":     {"upper": 16,  "lower": 4},
            "AMK":     {"upper": 16, "lower": 4},
            "TMP-SMX": {"upper": 4,  "lower": None},
            "ETP":     {"upper": 2,  "lower": 0.5},
        },
    },
    # ── PSEU Panel (vertical: MIC decreases right, higher MIC to left) ────────
    "PSEU Panel": {
        "orientation": "vertical",
        "antibiotics": {
            "LEV":     {"upper": 4,  "lower": 1,    "organisms": ["Pseudomonas aeruginosa"]},
            "PIP-TAZ": {"upper": 64, "lower": 16,   "organisms": ["Pseudomonas aeruginosa"]},
            "C-T":     {"upper": 16,  "lower": 4,    "organisms": ["Pseudomonas aeruginosa"]},
            "FEP":     {"upper": 32, "lower": 8,   "organisms": ["Pseudomonas aeruginosa"]},
            "MEM":     {"upper": 8,  "lower": 2,    "organisms": ["Pseudomonas aeruginosa"]},
            "CAZ-AVI": {"upper": 16,  "lower": None, "organisms": ["Pseudomonas aeruginosa"]},
            "CAZ":     {"upper": 32, "lower": 8,   "organisms": ["Pseudomonas aeruginosa"]},
        },
    },
    # ── STA_ (horizontal: MIC decreases down rows) ────────────────────────────
    "STA_": {
        "orientation": "horizontal",
        "antibiotics": {
            "DAP": {"upper": 2,  "lower": None},
            "LZD": {"upper": 8,  "lower": 4},
            "MIN": {"upper": 16, "lower": 4},
            "LEV": {"upper": 8,  "lower": 2,    "organisms": ["Staphylococcus aureus"]},
            "FOX": {"upper": 8,  "lower": None, "organisms": ["Staphylococcus aureus", "Staphylococcus lugdunensis"]},
            "VAN": [
                {"upper": 16, "lower": 2,  "organisms": ["Staphylococcus aureus"]},
                {"upper": 32, "lower": 4},
            ],
            "NIT": {"upper":128, "lower": 32},
            "DOX": {"upper": 16, "lower": 4},
            "OXA": [
                {"upper": 4, "lower": None, "organisms": ["Staphylococcus aureus", "Staphylococcus lugdunensis"]},
                {"upper": 1, "lower": None},
            ],
            "CPT": {"upper": 8, "lower": 1, "organisms": ["Staphylococcus aureus"]},
            "TMP-SMX": {"upper": 16,  "lower": 2}
        },
    },
    # ── ENT Supp (vertical: MIC decreases right, higher MIC to left) ──────────
    "ENT Supp": {
        "orientation": "vertical",
        "antibiotics": {
            "AMK":     {"upper": 16, "lower": 4},
            "TMP-SMX": {"upper": 4,  "lower": None},
            "ETP":     {"upper": 2,  "lower": 0.5},
            "FOX":     {"upper": 16, "lower": 4},
        },
    },
    # ── ENT Panel 1_v2 (vertical: MIC decreases right, higher MIC to left) ────
    "ENT Panel 1_v2": {
        "orientation": "vertical",
        "antibiotics": {
            "CIP":     {"upper": 1,  "lower": 0.25},
            "AMP-SUB": {"upper": 32, "lower": 8},
            "PIP-TAZ": {"upper": 32, "lower": 8},
            "MIN":      {"upper": 16, "lower": 4},
            "MEM":     {"upper": 4,  "lower": 1},
            "C-T":     {"upper": 8,  "lower": 2},
            "CAZ-AVI": {"upper": 16, "lower": None},
        },
    },
    # ── ENT Panel 1 Phase 2 (vertical: MIC decreases right, higher MIC to left) ─
    # Same as ENT Panel 1_v2 plus FOX folded in from ENT Supp.
    "ENT Panel 1 Phase 2": {
        "orientation": "vertical",
        "antibiotics": {
            "CIP":     {"upper": 1,  "lower": 0.25},
            "AMP-SUB": {"upper": 32, "lower": 8},
            "PIP-TAZ": {"upper": 32, "lower": 8},
            "MIN":      {"upper": 16, "lower": 4},
            "MEM":     {"upper": 4,  "lower": 1},
            "C-T":     {"upper": 8,  "lower": 2},
            "FOX":     {"upper": 16, "lower": 4},
            "CAZ-AVI": {"upper": 16, "lower": None},
        },
    },
}

ABX_QC_RANGES = {
    "AMK": {
        "ATCC 25922": (0.5, 4),
        "ATCC 27853": (1, 4),
        "ATCC 29213": (1, 4),
    },
    "CAZ": {
        "ATCC 25922": (0.06, 0.5),
        "ATCC 27853": (1, 4),
        "ATCC 29213": (4, 16),
        "ATCC 700603": (16, 64),
    },
    "CFZ": {
        "ATCC 25922": (1, 4),
        "ATCC 29213": (0.25, 1),
    },
    "FEP": {
        "ATCC 25922": (0.016, 0.12),
        "ATCC 27853": (0.5, 4),
        "ATCC 29213": (1, 4),
        "ATCC 700603": (0.5, 2),
        "NCTC 13304": (16, 128),
    },
    "CIP": {
        "ATCC 25922": (0.004, 0.015),
        "ATCC 27853": (0.12, 1),
        "ATCC 29213": (0.12, 0.5),
    },
    "CPT": {
        "ATCC 25922": (0.03, 0.12),
        "ATCC 29213": (0.12, 0.5),
        "ATCC 700603": (2, 8),
    },
    "CRO": {
        "ATCC 25922": (0.03, 0.12),
        "ATCC 27853": (8, 64),
        "ATCC 29213": (1, 8),
    },
    "DAP": {
        "ATCC 29213": (0.12, 1),
    },
    "DOX": {
        "ATCC 25922": (0.5, 2),
        "ATCC 29213": (0.12, 0.5),
    },
    "ETP": {
        "ATCC 25922": (0.004, 0.015),
        "ATCC 27853": (2, 8),
        "ATCC 29213": (0.06, 0.25),
    },
    "FOX": {
        "ATCC 25922": (2, 8),
        "ATCC 29213": (1, 4),
    },
    "LZD": {
        "ATCC 29213": (1, 4),
    },
    "LEV": {
        "ATCC 25922": (0.008, 0.06),
        "ATCC 27853": (0.5, 4),
        "ATCC 29213": (0.06, 0.5),
    },
    "MEM": {
        "ATCC 25922": (0.008, 0.06),
        "ATCC 27853": (0.12, 1),
        "ATCC 29213": (0.03, 0.12),
        "ATCC BAA 1705": (8, 64),
        "NCTC 13304": (32, 128),
    },
    "MIN": {
        "ATCC 25922": (0.25, 1),
        "ATCC 29213": (0.06, 0.5),
    },
    "NIT": {
        "ATCC 25922": (4, 16),
        "ATCC 29213": (8, 32),
    },
    "OXA": {
        "ATCC 29213": (0.12, 0.5),
    },
    "VAN": {
        "ATCC 29213": (0.5, 2),
    },
    "AMP-SUB": {
        "ATCC 25922": (2, 8),
        "ATCC 700603": (8, 32),
    },
    "AMX-CLA": {
        "ATCC 25922": (2, 8),
        "ATCC 29213": (0.12, 0.5),
        "ATCC 700603": (4, 16),
    },
    "C-T": {
        "ATCC 25922": (0.12, 0.5),
        "ATCC 27853": (0.25, 1),
        "ATCC 29213": (16, 64),
        "ATCC 700603": (0.5, 2),
    },
    "CAZ-AVI": {
        "ATCC 25922": (0.06, 0.5),
        "ATCC 27853": (0.5, 4),
        "ATCC 29213": (4, 16),
        "ATCC 700603": (0.25, 2),
        "ATCC BAA 1705": (0.25, 2),
    },
    "PIP-TAZ": {
        "ATCC 25922": (1, 8),
        "ATCC 27853": (1, 8),
        "ATCC 29213": (0.25, 2),
        "ATCC 700603": (8, 32),
    },
    "TMP-SMX": {
        "ATCC 25922": (0, 0.5),
        "ATCC 27853": (8, 32),
        "ATCC 29213": (0, 0.5),
    },
    "SUL-DUR": {
        "NCTC 13304": (0.5, 2),
    },
}

def normalize_mic_value(s):
    """Normalize a MIC value string for comparison.
    Removes extra spaces around <= and >= operators."""
    s = s.strip()
    s = re.sub(r'\s*<=\s*', '<=', s)
    s = re.sub(r'\s*>=\s*', '>=', s)
    return s


def find_highest_mic_cell(testcode, column_labels):
    """Find the cell with the highest MIC value for the given antibiotic code."""
    highest_value = None
    highest_cell = None

    for col_idx, labels in column_labels.items():
        for row_idx, label_text in enumerate(labels):
            if not label_text or label_text.strip() in ('GC', 'NC', ''):
                continue
            normalized = normalize_mic_value(label_text.strip())
            # Label format: "AMX-CLA 128" or "FEP <=0.06"
            match = re.match(r'^(.+?)\s+[<>=]*(\d+\.?\d*)$', normalized)
            if match:
                antibiotic = match.group(1).strip()
                if antibiotic == testcode:
                    mic_value = float(match.group(2))
                    if highest_value is None or mic_value > highest_value:
                        highest_value = mic_value
                        highest_cell = (row_idx, col_idx)

    return highest_cell


def load_mic_calls(csv_path, input_path, column_labels, skip_testgrp_filter=False):
    """
    Load MIC call data from CSV and match to grid cells.

    Parses the image filename to extract Run number, Pos number, and Panel name,
    then filters the CSV and matches TESTCODE+TESTRSLT to grid labels.

    Returns a tuple of:
        - set of (row_idx, col_idx) tuples for cells that should be highlighted
        - dict of metadata fields from the first matching CSV row
        - set of (row_idx, col_idx) tuples for cells that need a '>' yellow line above
    """
    filename = os.path.basename(input_path)

    # Extract Run number (e.g., "Run022" -> 22)
    run_match = re.search(r'Run(\d+)', filename)
    if not run_match:
        print("Warning: Could not extract Run number from filename")
        return set(), {}, set()
    run_number = int(run_match.group(1))

    # Extract Pos number (e.g., "Pos002" -> 2)
    pos_match = re.search(r'Pos(\d+)', filename)
    if not pos_match:
        print("Warning: Could not extract Pos number from filename")
        return set(), {}, set()
    pos_number = int(pos_match.group(1))

    print(f"Parsed filename: Run={run_number}, Pos={pos_number}")

    # Load CSV/Excel
    df = read_table(csv_path)

    # Filter by run number and position
    filtered = df[(df['RUNNUMBER'] == run_number) & (df['RUNPOSITION'] == pos_number)]

    if filtered.empty:
        print(f"Warning: No CSV rows found for Run={run_number}, Pos={pos_number}")
        return set(), {}, set()

    # Find which PANELNAME matches the filename
    matching_panels = []
    for panel_name in filtered['PANELNAME'].unique():
        if panel_name in filename:
            matching_panels.append(panel_name)

    if not matching_panels:
        print(f"Warning: No PANELNAME from CSV matches the filename")
        print(f"  Available panels: {filtered['PANELNAME'].unique().tolist()}")
        return set(), {}, set()

    panel_name = matching_panels[0]
    filtered = filtered[filtered['PANELNAME'] == panel_name]

    # Filter to only MIC rows (exclude MIC_CLSI, MIC_FDA interpretations)
    # Skip this filter for QC/ATCC/NCTC CSVs that have no TESTGRP column
    if not skip_testgrp_filter and 'TESTGRP' in filtered.columns:
        filtered = filtered[filtered['TESTGRP'] == 'MIC']
    print(f"Matched panel: '{panel_name}', {len(filtered)} MIC test results")

    # Build lookup: normalized label text -> (row_idx, col_idx)
    label_to_cell = {}
    for col_idx, labels in column_labels.items():
        for row_idx, label_text in enumerate(labels):
            if not label_text or label_text in ('GC', 'NC'):
                continue
            normalized = normalize_mic_value(label_text)
            label_to_cell[normalized] = (row_idx, col_idx)
    # Match each TESTCODE+TESTRSLT to a grid cell
    mic_cells = set()
    gt_cells = set()
    for _, row in filtered.iterrows():
        testcode = str(row['TESTCODE']).strip()
        testrslt = str(row['TESTRSLT']).strip()
        search_key = normalize_mic_value(f"{testcode} {testrslt}")

        if search_key in label_to_cell:
            cell = label_to_cell[search_key]
            mic_cells.add(cell)
            print(f"  MIC match: {testcode} {testrslt} -> row {cell[0]}, col {cell[1]}")
        else:
            print(f"  MIC no match: {testcode} {testrslt} (searched: '{search_key}')")

        if '>' in testrslt:
            highest_cell = find_highest_mic_cell(testcode, column_labels)
            if highest_cell:
                gt_cells.add(highest_cell)
                print(f"  GT indicator: {testcode} {testrslt} -> green line above row {highest_cell[0]}, col {highest_cell[1]}")

    # Extract metadata from the first matching row
    metadata = {}
    first_row = filtered.iloc[0]
    for col_name in ['ORGANISM', 'SPECID', 'PANELNAME', 'RUNNUMBER', 'RUNPOSITION', 'TESTDATE']:
        if col_name in filtered.columns:
            metadata[col_name] = str(first_row[col_name]).strip()

    return mic_cells, metadata, gt_cells


def load_mic_calls_acin_supp(csv_path, input_path, column_labels, skip_testgrp_filter=False):
    """
    Load MIC calls for ACIN Supp Panel.

    The panel has 3 MEM rows at row indices 0, 2, and 4 (rows A, C, E).
    The filename contains 'PosXX-PosYY' giving the consecutive run positions;
    the i-th position (in ascending order) maps to the i-th MEM row.

    Returns (mic_cells, metadata, gt_cells).
    """
    filename = os.path.basename(input_path)

    run_match = re.search(r'Run(\d+)', filename)
    if not run_match:
        print("Warning: Could not extract Run number from filename")
        return set(), {}, set()
    run_number = int(run_match.group(1))

    # Parse "Pos16-Pos18" or "Pos007-009" -> [16, 17, 18]; fall back to single Pos
    pos_range_match = re.search(r'Pos(\d+)-(?:Pos)?(\d+)', filename)
    if pos_range_match:
        start_pos = int(pos_range_match.group(1))
        end_pos   = int(pos_range_match.group(2))
        pos_numbers = list(range(start_pos, end_pos + 1))
    else:
        pos_match = re.search(r'Pos(\d+)', filename)
        if not pos_match:
            print("Warning: Could not extract Pos number from filename")
            return set(), {}, set()
        pos_numbers = [int(pos_match.group(1))]

    print(f"Parsed filename: Run={run_number}, Positions={pos_numbers}")

    # MEM rows in ACIN_SUPP_PANEL are at row indices 0, 2, 4
    mem_row_indices = [0, 2, 4]

    df = read_table(csv_path)

    mic_cells = set()
    gt_cells  = set()
    metadata  = {}
    specid_list = []  # [(mem_replicate_num, specid), ...]

    for pos_idx, pos_number in enumerate(pos_numbers):
        if pos_idx >= len(mem_row_indices):
            break
        row_idx = mem_row_indices[pos_idx]

        filtered = df[(df['RUNNUMBER'] == run_number) & (df['RUNPOSITION'] == pos_number)]
        if filtered.empty:
            print(f"  Warning: No CSV rows for Run={run_number}, Pos={pos_number}")
            continue

        if not skip_testgrp_filter and 'TESTGRP' in filtered.columns:
            filtered = filtered[filtered['TESTGRP'] == 'MIC']

        print(f"  Pos={pos_number} -> MEM row index {row_idx}, {len(filtered)} test results")

        # Collect SPECID for this replicate
        if not filtered.empty and 'SPECID' in filtered.columns:
            specid_list.append((pos_idx + 1, str(filtered.iloc[0]['SPECID']).strip()))

        # Build lookup: normalized "TESTCODE MIC" -> col_idx for this specific row only
        label_to_col = {}
        for col_idx, labels in column_labels.items():
            if row_idx < len(labels) and labels[row_idx]:
                label_to_col[normalize_mic_value(labels[row_idx])] = col_idx

        for _, csv_row in filtered.iterrows():
            testcode  = str(csv_row['TESTCODE']).strip()
            testrslt  = str(csv_row['TESTRSLT']).strip()
            search_key = normalize_mic_value(f"{testcode} {testrslt}")

            if search_key in label_to_col:
                col_idx = label_to_col[search_key]
                mic_cells.add((row_idx, col_idx))
                print(f"    MIC match: {testcode} {testrslt} -> row {row_idx}, col {col_idx}")
            else:
                print(f"    MIC no match: {testcode} {testrslt} (searched: '{search_key}')")

            if '>' in testrslt:
                highest_col = None
                highest_val = None
                for col_idx, labels in column_labels.items():
                    if row_idx < len(labels) and labels[row_idx]:
                        norm = normalize_mic_value(labels[row_idx])
                        m = re.match(r'^(.+?)\s+[<>=]*(\d+\.?\d*)$', norm)
                        if m and m.group(1).strip() == testcode:
                            val = float(m.group(2))
                            if highest_val is None or val > highest_val:
                                highest_val = val
                                highest_col = col_idx
                if highest_col is not None:
                    gt_cells.add((row_idx, highest_col))
                    print(f"    GT indicator: {testcode} {testrslt} -> green line above row {row_idx}, col {highest_col}")

        # Capture shared metadata from the first position only
        if not metadata and not filtered.empty:
            first_row = filtered.iloc[0]
            for col_name in ['ORGANISM', 'PANELNAME', 'RUNNUMBER', 'RUNPOSITION', 'TESTDATE']:
                if col_name in filtered.columns:
                    metadata[col_name] = str(first_row[col_name]).strip()

    # Override RUNPOSITION to show full range when multiple positions were extracted
    if metadata and len(pos_numbers) > 1:
        metadata['RUNPOSITION'] = f"{pos_numbers[0]}-{pos_numbers[-1]}"

    # Store per-replicate SPECIDs: raw list for filename, grouped string for header
    if specid_list:
        metadata['SPECID_LIST'] = specid_list
        # Group MEMs that share the same SPECID: [(1,'A'),(2,'A'),(3,'B')] -> "MEM1/2: A  MEM3: B"
        groups = {}
        for mem_num, specid in specid_list:
            groups.setdefault(specid, []).append(mem_num)
        specid_parts = []
        for specid, mems in groups.items():
            mem_str = "/".join(f"MEM{n}" for n in mems)
            specid_parts.append(f"{mem_str}: {specid}")
        metadata['SPECID'] = "  ".join(specid_parts)

    return mic_cells, metadata, gt_cells


def build_header_text(csv_metadata):
    """
    Build the two- or three-line header string from CSV metadata.

    For ACIN Supp panels (detected by SPECID_LIST in metadata) the SPECID line
    is placed on its own row so it does not overflow horizontally.
    Fields that are blank (NaN from pandas, e.g. no SPECID or date on de-identified
    worksheets) are left out.
    """
    csv_metadata = {k: v for k, v in csv_metadata.items()
                    if k == 'SPECID_LIST' or str(v).strip().lower() not in ('', 'nan', 'none')}
    if 'SPECID_LIST' in csv_metadata:
        line1 = "  |  ".join(
            f"{k}: {csv_metadata[k]}" for k in ['ORGANISM', 'PANELNAME', 'ISOLATE#']
            if k in csv_metadata
        )
        line2 = f"SPECID: {csv_metadata['SPECID']}" if 'SPECID' in csv_metadata else ''
        line3 = "  |  ".join(
            f"{k}: {csv_metadata[k]}" for k in ['RUNNUMBER', 'RUNPOSITION', 'TESTDATE']
            if k in csv_metadata
        )
        return "\n".join(p for p in [line1, line2, line3] if p)
    else:
        parts = [
            f"{k}: {csv_metadata[k]}"
            for k in ['ORGANISM', 'SPECID', 'PANELNAME', 'ISOLATE#', 'RUNNUMBER', 'RUNPOSITION', 'TESTDATE']
            if k in csv_metadata
        ]
        text = "  |  ".join(parts)
        return text.replace('RUNNUMBER', '\n' + 'RUNNUMBER', 1)


def check_brightness(gray_img, x, y, radius):
    """
    Check the average brightness in the center of a circle.
    Returns a value between 0 (dark) and 255 (bright).
    """
    sample_radius = int(radius * 0.5)
    y_start = max(0, y - sample_radius)
    y_end = min(gray_img.shape[0], y + sample_radius)
    x_start = max(0, x - sample_radius)
    x_end = min(gray_img.shape[1], x + sample_radius)

    center_region = gray_img[y_start:y_end, x_start:x_end]
    avg_brightness = np.mean(center_region)
    return avg_brightness


def detect_flip_by_brightness(img_cv):
    """
    Detect if the image should be flipped horizontally by comparing average
    brightness in the center-left vs center-right edge strips.

    Regions measured (as fractions of image dimensions):
      - Vertical band: center ± 10% of height  (y: 40% – 60%)
      - Left strip:    5% – 12% of width        (edge-anchored, ~7% wide)
      - Right strip:  88% – 95% of width        (edge-anchored, ~7% wide)

    If the left strip is brighter than the right, the image should be flipped.

    Returns:
        (should_flip: bool,
         left_avg: float,
         right_avg: float,
         regions: (y1f, y2f, lx1f, lx2f, rx1f, rx2f))   ← all as 0-1 fractions
    """
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Region fractions
    y1f,  y2f  = 0.40, 0.70
    lx1f, lx2f = 0.05, 0.10   # left edge strip  (~7% wide)
    rx1f, rx2f = 0.88, 0.95   # right edge strip (~7% wide)

    y1  = int(h * y1f);  y2  = int(h * y2f)
    lx1 = int(w * lx1f); lx2 = int(w * lx2f)
    rx1 = int(w * rx1f); rx2 = int(w * rx2f)

    left_avg  = float(np.mean(gray[y1:y2, lx1:lx2]))
    right_avg = float(np.mean(gray[y1:y2, rx1:rx2]))
    should_flip = left_avg > right_avg

    print(f"Brightness flip check - Left: {left_avg:.1f}  Right: {right_avg:.1f} "
          f"-> {'FLIP' if should_flip else 'no flip'}")

    return should_flip, left_avg, right_avg, (y1f, y2f, lx1f, lx2f, rx1f, rx2f)


def compute_well_stats_grid(gray, row_positions, col_positions, col_spacing,
                            offset_x, offset_y, angle_deg):
    """Per well: (mean, p99) brightness over the same centre box that
    check_brightness averages, at the same offset + rotation applied when
    rendering the grid overlay (see draw_grid_and_labels's grid_cx/grid_cy/
    rotate_point use). The 99th percentile picks up pinpoint growth
    (Acinetobacter) that the mean averages away.
    Returns {(row_idx, col_idx): (mean, p99)}."""
    row_pos = [r + offset_y for r in row_positions]
    col_pos = [c + offset_x for c in col_positions]
    # Same rotation center as draw_grid_and_labels — the ±half-cell boundary
    # extensions cancel out of the (first+last)/2 average, so plain centers
    # give the identical point.
    grid_cx = (col_pos[0] + col_pos[-1]) / 2
    grid_cy = (row_pos[0] + row_pos[-1]) / 2
    angle_rad = np.radians(angle_deg)
    half = int(int(col_spacing / 2) * 0.5)

    stats = {}
    for row_idx, ry in enumerate(row_pos):
        for col_idx, cx_val in enumerate(col_pos):
            x, y = rotate_point(cx_val, ry, grid_cx, grid_cy, angle_rad)
            x, y = int(round(x)), int(round(y))
            patch = gray[max(0, y - half):min(gray.shape[0], y + half),
                         max(0, x - half):min(gray.shape[1], x + half)]
            if patch.size == 0:
                stats[(row_idx, col_idx)] = (0.0, 0.0)
            else:
                stats[(row_idx, col_idx)] = (float(np.mean(patch)), float(np.percentile(patch, 99)))
    return stats


def compute_well_brightness_grid(gray, row_positions, col_positions, col_spacing,
                                  offset_x, offset_y, angle_deg):
    """Average brightness (0=dark/no growth, 255=bright/growth) at every well
    centre. Returns {(row_idx, col_idx): brightness}."""
    return {k: v[0] for k, v in compute_well_stats_grid(
        gray, row_positions, col_positions, col_spacing, offset_x, offset_y, angle_deg).items()}


_AB_MIC_RE = re.compile(r'^(.+?)\s*[<>=]*\s*(\d+\.?\d*)$')

# ---------------------------------------------------------------------------
# Brightness QC rule (tuned on the 2026-12-01 dry run: Runs 74/126/129/133/
# 135/136, 851 plates, 4,795 lab calls). Each well is scored on its own plate's
# controls: n = (well - NC) / (GC - NC), so NC = 0 and GC = 1.
# ---------------------------------------------------------------------------
QC_MIC_MAX = 0.20            # MIC well must look clear: n at or below this
QC_MIC_MAX_BY_DRUG = {       # looser MIC-well limit where partial (80%) inhibition is read
    'TMP-SMX': 0.30,
}
QC_GROWTH_MIN = 0.10         # a well below the MIC counts as growth above this
QC_WEAK_MAX = 0.50           # ...and as weak growth up to this
QC_TRAIL_MIN_WELLS = 2       # weak wells in a row directly under the MIC = trailing
QC_TRAIL_NOTE_ONLY = {       # (family, drug) where trailing is expected: note, not FLAG
    ('Staph', 'LZD'), ('Staph', 'OXA'), ('Staph', 'MIN'),
}
QC_P99_FAMILIES = {'Acinetobacter'}   # pinpoint growth: growth = max(mean, p99) score
QC_MIN_CONTROL_SPAN = 60     # GC must be this much brighter than NC (0-255 scale)
QC_DARKER_THAN_NC_MAX = 0.25  # share of wells far darker than NC that means GC/NC are misplaced


def mic_call_text(column_labels, mic_cells, gt_cells=None):
    """{antibiotic: called result as printed on the plate label ('0.25',
    '<=2') or '>top' for an off-scale call}, from the matched grid cells."""
    out, top = {}, {}
    for col_idx, labels in (column_labels or {}).items():
        for row_idx, label_text in enumerate(labels):
            text = normalize_mic_value((label_text or '').strip())
            # normalize_mic_value drops the space before '<=' ('CAZ<=4')
            m = re.match(r'^(.+?)(?:\s+|(?=[<>]))([<>]=?\d+\.?\d*|\d+\.?\d*)$', text)
            if not m or text in ('GC', 'NC'):
                continue
            ab, val = m.group(1).strip(), m.group(2)
            if (row_idx, col_idx) in (mic_cells or set()):
                out[ab] = val
            if (row_idx, col_idx) in (gt_cells or set()):
                out.setdefault(ab, '>' + re.sub(r'[<>=]', '', val))
    return out


def panel_family(name):
    """Organism family from a panel name or image file name."""
    up = (name or '').upper()
    if 'STA' in up.replace('STATUS', ''):
        return 'Staph'
    if 'PSEU' in up:
        return 'Pseudomonas'
    if 'ACIN' in up:
        return 'Acinetobacter'
    return 'Enterobacterales'


def check_orientation(well_stats, gc_cell, nc_cell):
    """(ok, reason). GC/NC land on the wrong wells when the plate photo was
    flipped the wrong way; then GC is not clearly brighter than NC, or many
    wells read far darker than the 'NC' well."""
    gc, nc = well_stats[gc_cell][0], well_stats[nc_cell][0]
    span = gc - nc
    if span < QC_MIN_CONTROL_SPAN:
        return False, f"GC ({gc:.0f}) not clearly brighter than NC ({nc:.0f})"
    darker = [v[0] for k, v in well_stats.items() if k not in (gc_cell, nc_cell)]
    if darker:
        share = sum(1 for b in darker if b < nc - 0.25 * span) / len(darker)
        if share > QC_DARKER_THAN_NC_MAX:
            return False, f"{share:.0%} of wells are much darker than NC"
    return True, ''


def analyze_mic_brightness_qc(gray, row_positions, col_positions, col_spacing,
                               offset_x, offset_y, angle_deg, column_labels, mic_cells,
                               gt_cells=None, panel_name=''):
    """
    For each antibiotic on the panel, check whether the called MIC fits the
    growth pattern visible in the image, scoring every well against the
    plate's own controls (n = (well - NC) / (GC - NC); NC = 0, GC = 1).

    Rule (see the QC_* constants above):
      - MIC well must look clear: n <= QC_MIC_MAX (per-drug overrides, e.g.
        TMP-SMX 0.30 for trailing read at 80% inhibition).
      - The well just below the MIC must show growth (n > QC_GROWTH_MIN); if
        it reads clear, the call may be one dilution too high.
      - Skips are always counted and reported: wells above the MIC showing
        growth, and clear wells below the MIC with growth above them. One
        on each side is allowed (CLSI); two or more is flagged.
      - Trailing: QC_TRAIL_MIN_WELLS or more weak-growth wells in a row
        directly under the MIC is flagged (noted only for drugs that are
        expected to trail, QC_TRAIL_NOTE_ONLY).
      - Acinetobacter grows as pinpoints, so its growth test uses the higher
        of the mean and 99th-percentile scores.
      - '>' calls (no MIC well): every well should show growth.
      - If GC/NC look misplaced (wrong flip), every antibiotic gets status
        'CHECK ORIENTATION' instead of OK/FLAG.

    Returns {antibiotic_name: {
        'status': 'OK' | 'FLAG' | 'CHECK ORIENTATION' | 'NO CALL',
        'reasons': [...flag reasons...], 'notes': [...informational...],
        'mic_cell': (row_idx, col_idx) or None, 'mic_brightness': float or None,
        'mic_score': float or None, 'gc_brightness': float, 'nc_brightness': float,
        'skips_above': int, 'skips_below': int, 'weak_below': int,
        'mic_no_growth_ok': bool or None, 'gradient_ok': bool or None,
        'orientation_ok': bool,
        'wells': [(conc, row_idx, col_idx, brightness, score, is_growth), ...],  # low->high
    }}
    Returns {} if the panel's GC/NC cells can't be located.
    """
    gt_cells = gt_cells or set()
    gc_cell = nc_cell = None
    for col_idx, labels in column_labels.items():
        for row_idx, label_text in enumerate(labels):
            text = (label_text or '').strip()
            if text == 'GC':
                gc_cell = (row_idx, col_idx)
            elif text == 'NC':
                nc_cell = (row_idx, col_idx)
    if gc_cell is None or nc_cell is None:
        return {}

    stats = compute_well_stats_grid(
        gray, row_positions, col_positions, col_spacing, offset_x, offset_y, angle_deg)
    gc_b, gc_p = stats[gc_cell]
    nc_b, nc_p = stats[nc_cell]
    orientation_ok, orientation_reason = check_orientation(stats, gc_cell, nc_cell)
    span = max(gc_b - nc_b, 1e-6)
    span_p = max(gc_p - nc_p, 1.0)
    family = panel_family(panel_name)

    def score(cell):
        b, p = stats.get(cell, (nc_b, nc_p))
        return (b - nc_b) / span, (p - nc_p) / span_p

    # Group antibiotic-concentration cells by antibiotic name.
    by_antibiotic = {}
    for col_idx, labels in column_labels.items():
        for row_idx, label_text in enumerate(labels):
            text = (label_text or '').strip()
            if not text or text in ('GC', 'NC'):
                continue
            m = _AB_MIC_RE.match(normalize_mic_value(text))
            if not m:
                continue
            try:
                conc = float(m.group(2))
            except ValueError:
                continue
            by_antibiotic.setdefault(m.group(1).strip(), []).append((conc, row_idx, col_idx))

    results = {}
    for ab_name, cells in by_antibiotic.items():
        cells.sort(key=lambda c: c[0])  # ascending concentration
        t_mic = QC_MIC_MAX_BY_DRUG.get(ab_name, QC_MIC_MAX)
        use_p99 = family in QC_P99_FAMILIES
        m_scores, g_scores = [], []
        for _, r, c in cells:
            mean_s, p99_s = score((r, c))
            m_scores.append(mean_s)
            g_scores.append(max(mean_s, p99_s) if use_p99 else mean_s)
        wells = [(conc, r, c, stats.get((r, c), (None,))[0], round(m_scores[i], 3),
                  g_scores[i] > QC_GROWTH_MIN)
                 for i, (conc, r, c) in enumerate(cells)]
        mic_idx = next((i for i, (_, r, c) in enumerate(cells) if (r, c) in mic_cells), None)
        is_gt = mic_idx is None and any((r, c) in gt_cells for _, r, c in cells)

        reasons, notes = [], []
        skips_above = skips_below = weak_below = 0
        mic_bad = mic1_clear = None
        if mic_idx is not None or is_gt:
            k = mic_idx if mic_idx is not None else len(cells)   # '>' call: all wells below the "MIC"
            below = g_scores[:k]
            clear = [s <= QC_GROWTH_MIN for s in below]
            skips_below = sum(1 for i in range(len(below)) if clear[i] and not all(clear[i + 1:]))
            if mic_idx is not None:
                mic_bad = m_scores[k] > t_mic
                skips_above = sum(1 for s in m_scores[k + 1:] if s > t_mic)
                mic1_clear = bool(below) and clear[-1]
                if mic_bad:
                    reasons.append(f"MIC well looks like growth ({m_scores[k]:.2f} > {t_mic:.2f})")
                if mic1_clear:
                    reasons.append("well below the MIC looks clear (call too high?)")
            elif below and clear[-1]:
                reasons.append("top well looks clear ('>' call too high?)")
            if skips_above > 1:
                reasons.append(f"{skips_above} wells above the MIC show growth")
            if skips_below > 1:
                reasons.append(f"{skips_below} skipped (clear) wells below the MIC")
            # trailing: weak wells in a row directly under the MIC, then stronger growth
            for s in reversed(below):
                if QC_GROWTH_MIN < s <= QC_WEAK_MAX:
                    weak_below += 1
                else:
                    break
            if mic_idx is not None and weak_below >= QC_TRAIL_MIN_WELLS:
                msg = f"trailing: {weak_below} weak-growth wells directly below the MIC"
                (notes if (family, ab_name) in QC_TRAIL_NOTE_ONLY else reasons).append(msg)
            if skips_above == 1:
                notes.append("1 well above the MIC shows growth (1 skip allowed)")
            if skips_below == 1:
                notes.append("1 skipped well below the MIC (1 skip allowed)")

        if mic_idx is None and not is_gt:
            status = 'NO CALL'
        elif not orientation_ok:
            status = 'CHECK ORIENTATION'
            reasons = [f"orientation: {orientation_reason}"]
        else:
            status = 'FLAG' if reasons else 'OK'

        mic_cell = (cells[mic_idx][1], cells[mic_idx][2]) if mic_idx is not None else None
        gradient_ok = None
        if mic_idx is not None or is_gt:
            gradient_ok = not any(r for r in reasons if not r.startswith('MIC well'))
        results[ab_name] = {
            'status': status,
            'reasons': reasons,
            'notes': notes,
            'mic_cell': mic_cell,
            'gt_call': is_gt,
            'mic_brightness': stats[mic_cell][0] if mic_cell else None,
            'mic_score': round(m_scores[mic_idx], 3) if mic_idx is not None else None,
            'gc_brightness': gc_b,
            'nc_brightness': nc_b,
            'skips_above': skips_above,
            'skips_below': skips_below,
            'weak_below': weak_below,
            'mic_no_growth_ok': (not mic_bad) if mic_bad is not None else None,
            'gradient_ok': gradient_ok,
            'orientation_ok': orientation_ok,
            'family': family,
            'wells': wells,
        }
    return results


# ---------------------------------------------------------------------------
# Issue markers on the overlay: a filled corner of the MIC well's grid square
# per issue (colour = issue type), a dashed ring in the same colour on the
# well(s) behind it, and one legend strip at the bottom of the composite.
# ---------------------------------------------------------------------------
QC_ISSUES = {   # number -> (kind, colour, generic description)
    1: ('flag', (230, 25, 75), "MIC well looks like growth"),
    2: ('flag', (245, 130, 48), "Well below the MIC looks clear - call may be too high"),
    3: ('flag', (255, 225, 25), "Top well looks clear on a '>' call - call may be too high"),
    4: ('flag', (240, 50, 230), "2+ wells above the MIC show growth (skips)"),
    5: ('flag', (145, 30, 180), "2+ skipped (clear) wells below the MIC"),
    6: ('flag', (70, 240, 240), "Trailing: 2+ weak-growth wells directly below the MIC"),
    7: ('flag', (255, 255, 255), "GC/NC don't fit - check the plate orientation"),
    8: ('note', (250, 190, 212), "Note: 1 well above the MIC shows growth (1 skip allowed)"),
    9: ('note', (200, 170, 255), "Note: 1 skipped well below the MIC (1 skip allowed)"),
    10: ('note', (0, 150, 150), "Note: trailing below the MIC (expected for this drug)"),
    11: ('sheet', (170, 110, 40), "Worksheet: replicate differs from the others by 2+ dilutions (value held back)"),
}
_CORNER_ORDER = (3, 2, 1, 0)    # bottom-right, bottom-left, top-right, top-left (drug label)


def qc_issue_marks(ab_name, r):
    """[(issue number, anchor cell, [cells behind it])] for one antibiotic's
    brightness-QC result. The anchor is the MIC well (top well on a '>' call)."""
    wells = r.get('wells') or []
    if not wells or r['status'] == 'NO CALL':
        return []
    cells = [(w[1], w[2]) for w in wells]
    k = cells.index(r['mic_cell']) if r.get('mic_cell') in cells else len(cells)
    anchor = cells[k] if k < len(cells) else cells[-1]
    t = QC_MIC_MAX_BY_DRUG.get(ab_name, QC_MIC_MAX)
    clear = [not w[5] for w in wells[:k]]
    skips_below = [cells[i] for i in range(k) if clear[i] and not all(clear[i + 1:])]
    above = [cells[i] for i in range(k + 1, len(cells)) if wells[i][4] > t]
    trail = cells[k - r.get('weak_below', 0):k] if r.get('weak_below') else []
    out = []
    for text in r['reasons'] + r['notes']:
        is_note = text in r['notes']
        if text.startswith('orientation'):
            out.append((7, None, []))
        elif text.startswith('MIC well looks like growth'):
            out.append((1, anchor, [anchor]))
        elif text.startswith('well below the MIC looks clear'):
            out.append((2, anchor, cells[k - 1:k]))
        elif text.startswith('top well looks clear'):
            out.append((3, anchor, [cells[-1]]))
        elif text.startswith('trailing'):
            out.append((10 if is_note else 6, anchor, trail))
        elif 'above the MIC' in text:
            out.append((8 if is_note else 4, anchor, above))
        elif 'below the MIC' in text:
            out.append((9 if is_note else 5, anchor, skips_below))
    return out


def _sheet_issue_cell(drug, value, column_labels):
    """Well for a worksheet value ('>256' -> top well, '<=0.5' -> bottom well)."""
    wells = []
    for col_idx, labels in (column_labels or {}).items():
        for row_idx, text in enumerate(labels):
            m = _AB_MIC_RE.match(normalize_mic_value((text or '').strip()))
            if m and m.group(1).strip() == drug:
                try:
                    wells.append((float(m.group(2)), (row_idx, col_idx)))
                except ValueError:
                    pass
    if not wells:
        return None
    wells.sort()
    v = str(value).strip()
    if v.startswith('>'):
        return wells[-1][1]
    if v.startswith('<'):
        return wells[0][1]
    try:
        x = float(v)
    except ValueError:
        return None
    return min(wells, key=lambda w: abs(w[0] - x))[1]


def _font(size, bold=True):
    for name in (("arialbd.ttf", "arial.ttf") if bold else ("arial.ttf",)):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


CORNER_FRACTION = 0.28   # triangle leg as a fraction of the cell side: stays outside the well


def _corner(draw, quad, k, rgb, frac=CORNER_FRACTION):
    """Fill corner k of a grid square quad = [tl, tr, bl, br] with a triangle."""
    adj = {0: (1, 2), 1: (0, 3), 2: (0, 3), 3: (1, 2)}[k]
    c = quad[k]
    tri = [c] + [(c[0] + frac * (quad[a][0] - c[0]), c[1] + frac * (quad[a][1] - c[1])) for a in adj]
    draw.polygon(tri, fill=rgb, outline=(0, 0, 0))


def annotate_qc_issues(img_pil, geometry, qc_results, sheet_issues=None, column_labels=None):
    """Mark issues on the plate: each issue fills one corner of its MIC well's
    grid square in the issue's colour (QC_ISSUES). geometry = grid_points(...).
    sheet_issues: [{'drug', 'value'}] from the worksheet review (replicate 2+
    dilutions off). Draws in place; returns the set of issue numbers marked."""
    points = geometry[0]

    def quad(rc):
        r, c = rc
        if r + 1 >= len(points) or c + 1 >= len(points[0]):
            return None
        return [points[r][c], points[r][c + 1], points[r + 1][c], points[r + 1][c + 1]]

    marks = []      # (number, anchor cell or None for the whole plate)
    for ab_name in sorted(qc_results or {}):
        marks += [(n, a) for n, a, _ in qc_issue_marks(ab_name, qc_results[ab_name])]
    for it in sheet_issues or []:
        rc = _sheet_issue_cell(it['drug'], it['value'], column_labels)
        if rc is not None:
            marks.append((11, rc))
    draw = ImageDraw.Draw(img_pil)
    used = {}
    for number, anchor in marks:
        rgb = QC_ISSUES[number][1]
        if anchor is None:          # whole plate: the grid's outer bottom-right corner, larger
            q = [points[0][0], points[0][-1], points[-1][0], points[-1][-1]]
            _corner(draw, q, 3, rgb, frac=0.06)
            continue
        q = quad(anchor)
        if q is None:
            continue
        i = used.get(anchor, 0)
        used[anchor] = i + 1
        _corner(draw, q, _CORNER_ORDER[i % 4], rgb)
    return {m[0] for m in marks}


def draw_issue_legend(img_pil, issues, qc_ran=True):
    """Append one legend strip under an image (the composite): a coloured corner
    swatch and the generic description for each issue number in `issues`."""
    present = sorted(issues or ())
    fsize = max(22, int(img_pil.width / 90))
    f = _font(fsize, bold=False)
    line_h = int(fsize * 1.6)
    pad = int(fsize * 0.7)
    ncol = 2 if len(present) > 3 else 1
    nrow = max(1, -(-len(present) // ncol))
    strip_h = pad * 2 + line_h * nrow
    out = Image.new('RGB', (img_pil.width, img_pil.height + strip_h), (0, 0, 0))
    out.paste(img_pil, (0, 0))
    d = ImageDraw.Draw(out)
    y0 = img_pil.height + pad
    if not present:
        msg = "Brightness QC: no issues" if qc_ran else "Brightness QC: not run (no MIC calls)"
        d.text((pad, y0 + (line_h - fsize) / 2), msg, fill=(200, 200, 200), font=f)
        return out
    col_w = (img_pil.width - pad) // ncol
    sw = int(line_h * 0.8)
    for i, number in enumerate(present):
        x = pad + (i // nrow) * col_w
        y = y0 + (i % nrow) * line_h
        top = y + (line_h - sw) / 2
        # swatch: a grid square with its bottom-right corner filled, like on the plate
        box = [(x, top), (x + sw, top), (x, top + sw), (x + sw, top + sw)]
        d.rectangle([x, top, x + sw, top + sw], outline=(90, 90, 255), width=2)
        _corner(d, box, 3, QC_ISSUES[number][1], frac=0.6)
        d.text((x + sw + pad, y + (line_h - fsize) / 2 - 2), QC_ISSUES[number][2],
               fill=(255, 255, 255), font=f)
    return out


def read_table(path):
    """Load a CSV or Excel (.xlsx/.xls) file and return a pandas DataFrame.
    Lab exports prefix some columns with the lab's initials ('<XYZ>ORGANISM',
    '<XYZ>ISOLATENO'); those are renamed to ORGANISM / ISOLATENO."""
    ext = os.path.splitext(path)[1].lower()
    df = pd.read_excel(path) if ext in ('.xlsx', '.xls', '.xlsm') else pd.read_csv(path)
    return df.rename(columns=lambda c: re.sub(r'^[A-Z]{2,4}(ORGANISM|ISOLATENO)$', r'\1', str(c)))


def load_csv_df(csv_path):
    """Load a CSV or Excel data file and return a pandas DataFrame. Raises on failure."""
    return read_table(csv_path)


def reformat_mic_csv(input_path, output_path):
    """Reshape a long-format MIC CSV into one row per specimen+antibiotic.

    Output columns (in order):
        SPECID, SUBJECT, ORGANISM, PANELNAME, TESTDATE,
        RUNNUMBER, RUNPOSITION, TESTCOND,
        ABX — single TESTCODE value
        MIC — all TESTRST values for TESTGRP == 'MIC', joined with '; '
        SIR — all TESTRST values for TESTGRP == 'MIC_FDA', joined with '; '

    Rows are sorted by (SPECID, RUNNUMBER, RUNPOSITION, PANELNAME, TESTCODE).
    TESTCOND is taken from the TESTGRP=='MIC' row for each specimen+antibiotic.
    """
    IDENTITY_COLS = ['SPECID', 'SUBJECT', 'ORGANISM', 'PANELNAME', 'TESTDATE',
                     'RUNNUMBER', 'TESTCOND']
    GROUP_COLS = ['SPECID', 'RUNNUMBER', 'PANELNAME']
    OUT_COLS = ['SPECID', 'SUBJECT', 'ORGANISM', 'PANELNAME', 'TESTDATE',
                'RUNNUMBER', 'RUNPOS', 'TESTCOND', 'ABX', 'MIC', 'SIR']

    df = read_table(input_path)

    group_cols = [c for c in GROUP_COLS if c in df.columns]
    if not group_cols:
        raise ValueError("CSV is missing all grouping columns (SPECID, RUNNUMBER, RUNPOSITION, PANELNAME).")

    result_col = next((c for c in ('TESTRST', 'TESTRSLT') if c in df.columns), None)
    if result_col is None:
        raise ValueError("CSV must contain a TESTRST or TESTRSLT column.")
    if 'TESTCODE' not in df.columns:
        raise ValueError("CSV must contain a TESTCODE column.")
    if 'TESTGRP' not in df.columns:
        raise ValueError("CSV must contain a TESTGRP column.")

    rows = []
    for key, group in df.groupby(group_cols, sort=False):
        key_dict = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))

        mic_rows = group[group['TESTGRP'] == 'MIC']
        fda_rows = group[group['TESTGRP'] == 'MIC_FDA']

        mic_by_code = mic_rows.groupby('TESTCODE')[result_col].apply(list) if not mic_rows.empty else {}
        fda_by_code = fda_rows.groupby('TESTCODE')[result_col].apply(list) if not fda_rows.empty else {}
        meta_by_code = (mic_rows.drop_duplicates('TESTCODE').set_index('TESTCODE')
                        if not mic_rows.empty else pd.DataFrame())

        runpos = '; '.join(str(v) for v in sorted(group['RUNPOSITION'].unique())) \
                 if 'RUNPOSITION' in df.columns else ''

        all_codes = sorted(mic_rows['TESTCODE'].unique()) if not mic_rows.empty else []
        for testcode in all_codes:
            meta_row = meta_by_code.loc[testcode] if testcode in meta_by_code.index else group.iloc[0]
            row = {}
            for col in IDENTITY_COLS:
                if col in group_cols:
                    row[col] = key_dict[col]
                elif col in df.columns:
                    row[col] = meta_row[col]
                else:
                    row[col] = ''
            row['RUNPOS'] = runpos
            row['ABX'] = testcode
            row['MIC'] = '; '.join(str(v) for v in mic_by_code[testcode]) if testcode in mic_by_code else ''
            row['SIR'] = '; '.join(str(v) for v in fda_by_code[testcode]) if testcode in fda_by_code else ''
            rows.append(row)

    out_cols = [c for c in OUT_COLS if c in ('ABX', 'MIC', 'SIR', 'RUNPOS') or c in df.columns]
    pd.DataFrame(rows, columns=out_cols).to_csv(output_path, index=False)


def get_csv_match(df, image_path):
    """
    Check if an image has matching MIC data in a pre-loaded CSV DataFrame.

    Matches on RUNNUMBER + RUNPOSITION (parsed from filename) and PANELNAME
    (substring of filename). Requires at least one MIC-group row to be present.

    Args:
        df:         pandas DataFrame (from load_csv_df)
        image_path: path to the image file

    Returns:
        dict with keys {run, pos, panel_name, specid} or None if no match.
    """
    filename = os.path.basename(image_path)

    run_match = re.search(r'Run(\d+)', filename, re.IGNORECASE)
    if not run_match:
        return None
    run_number = int(run_match.group(1))

    # Handle pos ranges (e.g. "Pos16-Pos18" or "Pos007-009") as well as single pos
    pos_range_match = re.search(r'Pos(\d+)-(?:Pos)?(\d+)', filename, re.IGNORECASE)
    if pos_range_match:
        pos_numbers = list(range(int(pos_range_match.group(1)), int(pos_range_match.group(2)) + 1))
    else:
        pos_match = re.search(r'Pos(\d+)', filename, re.IGNORECASE)
        if not pos_match:
            return None
        pos_numbers = [int(pos_match.group(1))]

    pos_number = pos_numbers[0]
    filtered = df[(df['RUNNUMBER'] == run_number) & (df['RUNPOSITION'] == pos_number)]
    if filtered.empty:
        return None

    # Find a PANELNAME from the CSV that appears as a substring of the filename
    panel_match = None
    for panel_name in filtered['PANELNAME'].unique():
        if str(panel_name) in filename:
            panel_match = str(panel_name)
            break
    if panel_match is None:
        # Some runs name plate photos without the panel ("Run010 Pos006 Isolate
        # 114.jpg"). With a single panel at this run + position there is only one
        # plate it can be; with several, the photo is ambiguous and left unmatched.
        panels = [str(p) for p in filtered['PANELNAME'].unique()]
        if len(panels) != 1 or re.search(r'Panel|_STA|ENT|PSEU|ACIN', filename, re.IGNORECASE):
            return None
        panel_match = panels[0]

    filtered = filtered[filtered['PANELNAME'] == panel_match]
    if 'TESTGRP' in filtered.columns:
        mic_rows = filtered[filtered['TESTGRP'] == 'MIC']
        if not mic_rows.empty:
            filtered = mic_rows

    if filtered.empty:
        return None

    def _sid(v):                      # blank cells come back from pandas as NaN
        return '' if v is None or (isinstance(v, float) and v != v) else str(v).strip()

    first = filtered.iloc[0]
    specid = _sid(first['SPECID']) if 'SPECID' in filtered.columns else ''

    # Collect SPECIDs for all positions in range (for ACIN Supp multi-pos images)
    all_specids = []
    for pn in pos_numbers:
        pf = df[(df['RUNNUMBER'] == run_number) & (df['RUNPOSITION'] == pn)]
        if not pf.empty and 'SPECID' in pf.columns:
            all_specids.append(_sid(pf.iloc[0]['SPECID']))
    if not all_specids:
        all_specids = [specid]

    return {
        'run': run_number,
        'pos': pos_number,
        'pos_numbers': pos_numbers,
        'panel_name': panel_match,
        'specid': specid,
        'specids': all_specids,
    }


def rotate_point(x, y, cx, cy, angle_rad):
    """Rotate point (x, y) around center (cx, cy) by angle in radians."""
    dx, dy = x - cx, y - cy
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


def get_content_bounds(img_pil, black_threshold=20, min_content_fraction=0.05):
    """Return (xmin, ymin, xmax, ymax) of the non-black content area.

    A row/column is only considered 'content' if at least min_content_fraction
    of its pixels exceed black_threshold.  This prevents JPEG/noise artifacts
    in the black border from being mistaken for real content.
    """
    arr = np.array(img_pil)
    if arr.ndim == 3:
        mask = np.any(arr > black_threshold, axis=2)
    else:
        mask = arr > black_threshold
    h, w = mask.shape[:2]
    row_content = mask.sum(axis=1) / w >= min_content_fraction
    col_content = mask.sum(axis=0) / h >= min_content_fraction
    if not row_content.any():
        return 0, 0, w, h
    ymin = int(np.argmax(row_content))
    ymax = int(len(row_content) - np.argmax(row_content[::-1]) - 1)
    xmin = int(np.argmax(col_content))
    xmax = int(len(col_content) - np.argmax(col_content[::-1]) - 1)
    return xmin, ymin, xmax, ymax


def constrain_grid_offset(row_positions, col_positions, col_spacing, offset_x, offset_y, content_bounds):
    """
    Adjust offset_x/offset_y so the full grid stays within content_bounds.
    Returns (offset_x, offset_y) shifted as needed.
    """
    half = col_spacing / 2
    xmin, ymin, xmax, ymax = content_bounds

    grid_left  = col_positions[0]  + offset_x - half
    grid_right = col_positions[-1] + offset_x + half
    grid_top   = row_positions[0]  + offset_y - half
    grid_bot   = row_positions[-1] + offset_y + half

    if grid_left < xmin:
        offset_x += xmin - grid_left
    if grid_right > xmax:
        offset_x -= grid_right - xmax
    if grid_top < ymin:
        offset_y += ymin - grid_top
    if grid_bot > ymax:
        offset_y -= grid_bot - ymax

    return offset_x, offset_y


def draw_dashed_line(draw, start, end, fill, width, dash_length=15, gap_length=10):
    """Draw a dashed line between two points."""
    x1, y1 = start
    x2, y2 = end
    total_length = ((x2 - x1)**2 + (y2 - y1)**2)**0.5
    if total_length == 0:
        return
    dx = (x2 - x1) / total_length
    dy = (y2 - y1) / total_length

    pos = 0
    drawing = True
    while pos < total_length:
        seg_len = dash_length if drawing else gap_length
        seg_end = min(pos + seg_len, total_length)
        if drawing:
            sx = x1 + dx * pos
            sy = y1 + dy * pos
            ex = x1 + dx * seg_end
            ey = y1 + dy * seg_end
            draw.line([(sx, sy), (ex, ey)], fill=fill, width=width)
        pos = seg_end
        drawing = not drawing


def extract_qc_strain(filename):
    """Return the QC strain name embedded in a filename, or None if not found."""
    # Normalize hyphens to spaces so "ATCC-25922" matches "ATCC 25922", etc.
    normalized = filename.replace('-', ' ')
    # Check longer/compound names first to avoid partial matches
    known_strains = [
        "ATCC BAA 1705", "ATCC 700603", "ATCC 29213",
        "ATCC 27853", "ATCC 25922", "NCTC 13304",
    ]
    for strain in known_strains:
        if strain in normalized:
            return strain
    return None


def draw_qc_ranges(draw, points, column_labels, qc_strain, panel_key):
    """
    Draw orange dashed lines marking expected QC ranges for each antibiotic.

    For each antibiotic in ABX_QC_RANGES that has a range for qc_strain:
    - upper-bound line: at the top/left edge of the first cell (descending) whose
      MIC value is <= upper_val. If upper_val is below the grid's lowest MIC, no
      upper line is drawn (the single lower line covers the "both below grid" case).
      If upper_val exceeds the grid's highest MIC, the line is drawn above the
      highest cell.
    - lower-bound line: always drawn at the bottom/right edge of the last cell
      (descending) whose MIC value is >= lower_val. If lower_val is 0 or below the
      grid's lowest MIC, the line is drawn below the lowest cell.

    Line orientation is defined per panel via panel_key (not auto-detected):
      horizontal=True  -> lines are horizontal (top/bottom edges of cells).
      horizontal=False -> lines are vertical (left/right edges of cells).
    """
    # Per-panel orientation: (horizontal)
    #   True  = higher MIC is at a lower column index (same-row antibiotics, e.g. ENT Panel 1_v2)
    #   False = higher MIC is at a lower row index (same-column antibiotics, e.g. Ent Panel 2_v3, STA_)
    PANEL_QC_LAYOUT = {
        "ACIN Panel":     (False),
        "ACIN Supp Panel":     (False),
        "Ent Panel 2_v3": (True),
        "ENT Panel 2_v4": (True),
        "PSEU Panel":     (False),
        "STA_":           (True),
        "ENT Supp":       (False),
        "ENT Panel 1_v2": (False),
        "ENT Panel 1 Phase 2": (False),
    }
    layout = PANEL_QC_LAYOUT.get(panel_key)
    if layout is None:
        return
    horizontal = layout

    from collections import defaultdict as _dd
    red_orange = (255, 80, 0)
    yellow_orange = (255, 200, 0)
    orange = (255, 165, 0)
    width = 6
    mic_re = re.compile(r'^(.+?)\s+[<>=]*(\d+\.?\d*)$')

    for antibiotic, strain_ranges in ABX_QC_RANGES.items():
        if qc_strain not in strain_ranges:
            continue
        lower_val, upper_val = strain_ranges[qc_strain]

        # Gather all cells for this antibiotic
        cells = []  # (mic_value, row_idx, col_idx)
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text.strip() in ('GC', 'NC', ''):
                    continue
                m = mic_re.match(label_text.strip())
                if m and m.group(1).strip() == antibiotic:
                    cells.append((float(m.group(2)), row_idx, col_idx))

        if not cells:
            continue

        # Sort descending by MIC value (highest first)
        cells.sort(key=lambda x: x[0], reverse=True)

        if horizontal:
            # Group by col_idx so each independent column of this antibiotic gets its own lines
            from collections import defaultdict as _dd
            col_groups = _dd(list)
            for cell in cells:
                col_groups[cell[2]].append(cell)

            for grp_cells in col_groups.values():
                grp_cells.sort(key=lambda x: x[0], reverse=True)
                grp_lowest = grp_cells[-1][0]

                if upper_val < grp_lowest - 1e-9:
                    grp_upper = None
                else:
                    grp_upper = next((c for c in grp_cells if c[0] <= upper_val + 1e-9), None) or grp_cells[0]

                if lower_val <= 1e-9 or lower_val < grp_lowest - 1e-9:
                    grp_lower = grp_cells[-1]
                else:
                    grp_lower = next((c for c in reversed(grp_cells) if c[0] >= lower_val - 1e-9), None) or grp_cells[-1]

                grp_lower_color = red_orange if grp_upper is None else yellow_orange

                if grp_upper is not None:
                    r, c = grp_upper[1], grp_upper[2]
                    draw_dashed_line(draw, points[r][c], points[r][c + 1], fill=red_orange, width=width)

                r, c = grp_lower[1], grp_lower[2]
                draw_dashed_line(draw, points[r + 1][c], points[r + 1][c + 1], fill=grp_lower_color, width=width)

                if grp_upper is not None:
                    for cell in grp_cells:
                        if lower_val - 1e-9 <= cell[0] <= upper_val + 1e-9:
                            r, c = cell[1], cell[2]
                            draw.line([points[r][c], points[r + 1][c]], fill=orange, width=2)
                            draw.line([points[r][c + 1], points[r + 1][c + 1]], fill=orange, width=2)

        else:
            # Group by row_idx so each independent row of this antibiotic gets its own lines.
            # This handles panels like ACIN Supp where MEM appears in rows 0, 2, and 4.
            from collections import defaultdict as _dd
            row_groups = _dd(list)
            for cell in cells:
                row_groups[cell[1]].append(cell)

            for grp_cells in row_groups.values():
                grp_cells.sort(key=lambda x: x[0], reverse=True)
                grp_lowest = grp_cells[-1][0]

                if upper_val < grp_lowest - 1e-9:
                    grp_upper = None
                else:
                    grp_upper = next((c for c in grp_cells if c[0] <= upper_val + 1e-9), None) or grp_cells[0]

                if lower_val <= 1e-9 or lower_val < grp_lowest - 1e-9:
                    grp_lower = grp_cells[-1]
                else:
                    grp_lower = next((c for c in reversed(grp_cells) if c[0] >= lower_val - 1e-9), None) or grp_cells[-1]

                grp_lower_color = red_orange if grp_upper is None else yellow_orange

                if grp_upper is not None:
                    r, c = grp_upper[1], grp_upper[2]
                    draw_dashed_line(draw, points[r][c], points[r + 1][c], fill=red_orange, width=width)

                r, c = grp_lower[1], grp_lower[2]
                draw_dashed_line(draw, points[r][c + 1], points[r + 1][c + 1], fill=grp_lower_color, width=width)

                if grp_upper is not None:
                    for cell in grp_cells:
                        if lower_val - 1e-9 <= cell[0] <= upper_val + 1e-9:
                            r, c = cell[1], cell[2]
                            draw.line([points[r][c], points[r][c + 1]], fill=orange, width=2)
                            draw.line([points[r + 1][c], points[r + 1][c + 1]], fill=orange, width=2)

def draw_panel_breakpoints(draw, points, column_labels, panel_key, organism, is_qc):
    """
    Draw red and yellow dashed breakpoint lines for all antibiotics in the given panel.

    Red line:    low-MIC edge of the upper-threshold cell (resistance boundary).
    Yellow line: high-MIC edge of the lower-threshold cell (susceptibility boundary).

    If the breakpoint value is not present on the panel:
      - upper_val above the highest MIC on the panel → red line drawn at the
        high-MIC extreme edge (above/left of the highest MIC cell).
      - lower_val below the lowest MIC on the panel → yellow line drawn at the
        low-MIC extreme edge (below/right of the lowest MIC cell).

    Reads thresholds from PANEL_BREAKPOINTS. Skips all drawing when is_qc is True.
    """
    if is_qc or panel_key not in PANEL_BREAKPOINTS:
        return

    panel = PANEL_BREAKPOINTS[panel_key]
    horizontal = (panel["orientation"] == "horizontal")

    # Regex to extract numeric MIC from a normalized label string such as
    # "CAZ 8", "CAZ<=4", "CIP 0.25".
    _ab_mic_re = re.compile(r'^(.+?)\s*[<>=]*\s*(\d+\.?\d*)$')

    def collect_ab_cells(ab_name):
        """Return [(mic_float, row_idx, col_idx), ...] for all cells of ab_name."""
        cells = []
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                norm = normalize_mic_value(label_text.strip())
                m = _ab_mic_re.match(norm)
                if m and m.group(1).strip() == ab_name:
                    try:
                        cells.append((float(m.group(2)), row_idx, col_idx))
                    except ValueError:
                        pass
        return cells

    for ab_name, spec in panel["antibiotics"].items():
        # Resolve organism-conditional rules.
        if isinstance(spec, list):
            resolved = None
            fallback = None
            for rule in spec:
                orgs = rule.get("organisms")
                if orgs is None:
                    fallback = rule
                elif organism in orgs:
                    resolved = rule
                    break
            spec = resolved if resolved is not None else fallback
            if spec is None:
                continue
        else:
            orgs = spec.get("organisms")
            if orgs is not None and organism not in orgs:
                continue

        upper_val = spec.get("upper")
        lower_val = spec.get("lower")

        # --- Upper (red) line ---
        # Primary: exact match on ALL cells with this value (handles panels like ACIN Supp
        #          where the same antibiotic appears in multiple rows).
        # Fallback: upper_val above all panel MICs → high-MIC extreme edge per row group.
        if upper_val is not None:
            matching = [(row_idx, col_idx)
                        for col_idx, labels in column_labels.items()
                        for row_idx, label_text in enumerate(labels)
                        if normalize_mic_value(label_text.strip()) == f"{ab_name} {upper_val}"]
            if matching:
                for r, c in matching:
                    if horizontal:
                        draw_dashed_line(draw, points[r + 1][c], points[r + 1][c + 1],
                                         fill=(255, 0, 0), width=6)
                    else:
                        draw_dashed_line(draw, points[r][c + 1], points[r + 1][c + 1],
                                         fill=(255, 0, 0), width=6)
            else:
                cells = collect_ab_cells(ab_name)
                if cells:
                    max_mic, max_r, max_c = max(cells, key=lambda x: x[0])
                    if float(upper_val) > max_mic:
                        if horizontal:
                            draw_dashed_line(draw, points[max_r][max_c], points[max_r][max_c + 1],
                                             fill=(255, 0, 0), width=6)
                        else:
                            draw_dashed_line(draw, points[max_r][max_c], points[max_r + 1][max_c],
                                             fill=(255, 0, 0), width=6)

        # --- Lower (yellow) line ---
        # Primary: exact match on ALL cells with this value.
        # Fallback: lower_val below all panel MICs → low-MIC extreme edge per row group.
        if lower_val is not None:
            matching = [(row_idx, col_idx)
                        for col_idx, labels in column_labels.items()
                        for row_idx, label_text in enumerate(labels)
                        if re.sub(r"<=", " ", normalize_mic_value(label_text.strip())) == f"{ab_name} {lower_val}"]
            if matching:
                for r, c in matching:
                    if horizontal:
                        draw_dashed_line(draw, points[r][c], points[r][c + 1],
                                         fill=(255, 255, 0), width=6)
                    else:
                        draw_dashed_line(draw, points[r][c], points[r + 1][c],
                                         fill=(255, 255, 0), width=6)
            else:
                cells = collect_ab_cells(ab_name)
                if cells:
                    min_mic, min_r, min_c = min(cells, key=lambda x: x[0])
                    if float(lower_val) < min_mic:
                        if horizontal:
                            draw_dashed_line(draw, points[min_r + 1][min_c], points[min_r + 1][min_c + 1],
                                             fill=(255, 255, 0), width=6)
                        else:
                            draw_dashed_line(draw, points[min_r][min_c + 1], points[min_r + 1][min_c + 1],
                                             fill=(255, 255, 0), width=6)


def interactive_grid_adjust(img_rgb, row_positions, col_positions, row_spacing, col_spacing,
                            initial_angle=0.0):
    """
    Open an interactive matplotlib window showing the image with grid overlay.
    User can nudge/rotate the grid and confirm with Enter.

    Controls:
        Arrow keys         : Move grid 2 px
        Shift + Arrow keys : Move grid 10 px
        , / .              : Rotate 0.1 degrees
        < / >              : Rotate 0.5 degrees
        [ / ]              : Decrease / increase column width 2 px
        { / }              : Decrease / increase row height 2 px
        = / -              : Add / remove rightmost column
        + / _              : Add / remove bottom row
        R                  : Reset everything to original (including auto-tilt angle)
        Enter              : Confirm and close

    Returns:
        (offset_x, offset_y, angle_deg, row_positions, col_positions, row_spacing, col_spacing)
    """
    state = [0.0, 0.0, float(initial_angle)]  # [offset_x, offset_y, angle_degrees]
    step_small = 2
    step_large = 10
    rot_small = 0.1
    rot_large = 0.5
    spacing_step = 2

    # Mutable copies — modified in place by key handlers
    spacing_state = [float(row_spacing), float(col_spacing)]  # [row_sp, col_sp]
    pos_state = {'rows': list(row_positions), 'cols': list(col_positions)}

    # Originals for reset
    orig_rows = list(row_positions)
    orig_cols = list(col_positions)

    # Disable matplotlib key bindings that may conflict with our keys
    _saved_keymap = {}
    for km in ('keymap.zoom', 'keymap.back', 'keymap.forward', 'keymap.home',
               'keymap.pan', 'keymap.fullscreen', 'keymap.save', 'keymap.quit',
               'keymap.quit_all', 'keymap.grid', 'keymap.yscale', 'keymap.xscale'):
        _saved_keymap[km] = list(plt.rcParams.get(km, []))
        plt.rcParams[km] = []

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.imshow(img_rgb)

    # Compute content bounds from the numpy image to avoid drawing in the black border
    _mask = np.any(img_rgb > 20, axis=2)
    _h, _w = _mask.shape[:2]
    _row_content = _mask.sum(axis=1) / _w >= 0.05
    _col_content = _mask.sum(axis=0) / _h >= 0.05
    _cb = (int(np.argmax(_col_content)), int(np.argmax(_row_content)),
           int(_w - np.argmax(_col_content[::-1]) - 1),
           int(_h - np.argmax(_row_content[::-1]) - 1))  # xmin, ymin, xmax, ymax

    # Draw the detected content border as a static cyan dashed rectangle
    import matplotlib.patches as mpatches
    _bx, _by, _bx2, _by2 = _cb
    _border_rect = mpatches.Rectangle(
        (_bx, _by), _bx2 - _bx, _by2 - _by,
        linewidth=1.5, edgecolor='white', facecolor='none',
        linestyle='--', zorder=5
    )
    ax.add_patch(_border_rect)

    grid_lines = []

    def draw_grid():
        for line in grid_lines:
            line.remove()
        grid_lines.clear()

        ox, oy, angle_deg = state
        angle_rad = np.radians(angle_deg)
        cur_rows = pos_state['rows']
        cur_cols = pos_state['cols']
        half_row = spacing_state[0] / 2
        half_col = spacing_state[1] / 2

        # Row boundary y-values
        row_ys = [cur_rows[0] - half_row]
        for i in range(len(cur_rows) - 1):
            row_ys.append((cur_rows[i] + cur_rows[i + 1]) / 2)
        row_ys.append(cur_rows[-1] + half_row)

        # Col boundary x-values
        col_xs = [cur_cols[0] - half_col]
        for i in range(len(cur_cols) - 1):
            col_xs.append((cur_cols[i] + cur_cols[i + 1]) / 2)
        col_xs.append(cur_cols[-1] + half_col)

        # Grid center for rotation
        cx = (col_xs[0] + col_xs[-1]) / 2 + ox
        cy = (row_ys[0] + row_ys[-1]) / 2 + oy

        for ry in row_ys:
            x1, y1 = rotate_point(col_xs[0] + ox, ry + oy, cx, cy, angle_rad)
            x2, y2 = rotate_point(col_xs[-1] + ox, ry + oy, cx, cy, angle_rad)
            ln, = ax.plot([x1, x2], [y1, y2], color='red', linewidth=0.8)
            grid_lines.append(ln)

        for cx_val in col_xs:
            x1, y1 = rotate_point(cx_val + ox, row_ys[0] + oy, cx, cy, angle_rad)
            x2, y2 = rotate_point(cx_val + ox, row_ys[-1] + oy, cx, cy, angle_rad)
            ln, = ax.plot([x1, x2], [y1, y2], color='red', linewidth=0.8)
            grid_lines.append(ln)

        ax.set_xlim(0, img_rgb.shape[1])
        ax.set_ylim(img_rgb.shape[0], 0)
        ax.set_title(
            f"offset x={ox:+.0f}  y={oy:+.0f}  rot={angle_deg:+.1f}\u00b0  |  "
            f"rows={len(cur_rows)}  cols={len(cur_cols)}  "
            f"row h={spacing_state[0]:.0f}  col w={spacing_state[1]:.0f}\n"
            f"Arrows: move  ,/.: rotate  [/]: col width  {{/}}: row height  "
            f"=/- col  +/_ row  R: reset  Enter: confirm"
        )
        fig.canvas.draw_idle()

    def on_key(event):
        key = event.key or ''

        if key == 'enter':
            plt.close(fig)
            return

        if key == 'r':
            state[0] = state[1] = 0.0
            state[2] = float(initial_angle)
            spacing_state[0] = float(row_spacing)
            spacing_state[1] = float(col_spacing)
            pos_state['rows'] = list(orig_rows)
            pos_state['cols'] = list(orig_cols)
            draw_grid()
            return

        is_shift = 'shift' in key
        move_step = step_large if is_shift else step_small

        if key in ('right', 'shift+right'):
            state[0] += move_step
        elif key in ('left', 'shift+left'):
            state[0] -= move_step
        elif key in ('down', 'shift+down'):
            state[1] += move_step
        elif key in ('up', 'shift+up'):
            state[1] -= move_step
        elif key == ',':
            state[2] -= rot_small
        elif key == '.':
            state[2] += rot_small
        elif key == '<':
            state[2] -= rot_large
        elif key == '>':
            state[2] += rot_large
        # Cell size (square: row height == column width, all keys adjust both)
        elif key in ('[', '{'):
            new_sp = max(10, spacing_state[1] - spacing_step)
            spacing_state[0] = spacing_state[1] = new_sp
            pos_state['cols'] = [pos_state['cols'][0] + i * new_sp for i in range(len(pos_state['cols']))]
            pos_state['rows'] = [pos_state['rows'][0] + i * new_sp for i in range(len(pos_state['rows']))]
        elif key in (']', '}'):
            new_sp = spacing_state[1] + spacing_step
            spacing_state[0] = spacing_state[1] = new_sp
            pos_state['cols'] = [pos_state['cols'][0] + i * new_sp for i in range(len(pos_state['cols']))]
            pos_state['rows'] = [pos_state['rows'][0] + i * new_sp for i in range(len(pos_state['rows']))]
        # Add / remove column
        elif key == '=':
            last = pos_state['cols'][-1]
            pos_state['cols'].append(last + spacing_state[1])
        elif key == '-':
            if len(pos_state['cols']) > 1:
                pos_state['cols'].pop()
        # Add / remove row
        elif key == '+':
            last = pos_state['rows'][-1]
            pos_state['rows'].append(last + spacing_state[0])
        elif key == '_':
            if len(pos_state['rows']) > 1:
                pos_state['rows'].pop()
        else:
            return

        # Constrain offset so the full grid stays within the non-black content area
        state[0], state[1] = constrain_grid_offset(
            pos_state['rows'], pos_state['cols'], spacing_state[1],
            state[0], state[1], _cb)

        draw_grid()

    fig.canvas.mpl_connect('key_press_event', on_key)
    draw_grid()
    plt.tight_layout()
    plt.show()

    # Restore matplotlib key bindings
    for km, val in _saved_keymap.items():
        plt.rcParams[km] = val

    final_rows = pos_state['rows']
    final_cols = pos_state['cols']
    final_row_sp = spacing_state[0]
    final_col_sp = spacing_state[1]
    print(
        f"Grid adjustment: offset_x={state[0]:+.0f}, offset_y={state[1]:+.0f}, "
        f"rotation={state[2]:+.1f}\u00b0  |  "
        f"rows={len(final_rows)}, cols={len(final_cols)}, "
        f"row_h={final_row_sp:.1f}, col_w={final_col_sp:.1f}"
    )
    return state[0], state[1], state[2], final_rows, final_cols, final_row_sp, final_col_sp


def interactive_mic_selection(img_rgb, row_positions, col_positions, row_spacing, col_spacing,
                               offset_x, offset_y, angle_deg, mic_cells, gt_cells,
                               column_labels=None):
    """
    Show the image with auto MIC overlay and allow right-click to add/remove manual MIC calls.

    Auto MIC cells shown as green circles; auto GT cells as green lines above.
    Right-click a cell to toggle a manual MIC interpretation:
      - If the cell is the highest-MIC column for its antibiotic row → pink line above the cell.
      - Otherwise → pink circle.
    Right-click an already-selected cell to remove it.
    Press Enter or close the window to confirm.

    Returns (manual_mic_cells, manual_gt_cells).
    """
    import matplotlib.patches as mpatches

    angle_rad = np.radians(angle_deg)

    # Apply offsets
    row_pos = [r + offset_y for r in row_positions]
    col_pos = [c + offset_x for c in col_positions]

    # Grid boundaries (unrotated)
    half = col_spacing / 2
    row_bnd = [row_pos[0] - half]
    for i in range(len(row_pos) - 1):
        row_bnd.append((row_pos[i] + row_pos[i + 1]) / 2)
    row_bnd.append(row_pos[-1] + half)

    col_bnd = [col_pos[0] - half]
    for i in range(len(col_pos) - 1):
        col_bnd.append((col_pos[i] + col_pos[i + 1]) / 2)
    col_bnd.append(col_pos[-1] + half)

    # Rotation centre
    grid_cx = (col_bnd[0] + col_bnd[-1]) / 2
    grid_cy = (row_bnd[0] + row_bnd[-1]) / 2

    def rot(x, y):
        return rotate_point(x, y, grid_cx, grid_cy, angle_rad)

    # Rotated corner grid: pts[row_bnd_idx][col_bnd_idx]
    pts = [[rot(cx_val, ry) for cx_val in col_bnd] for ry in row_bnd]

    # Precompute which cells represent the highest MIC for their antibiotic
    highest_mic_cells = set()
    if column_labels:
        seen = set()
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text.strip() in ('GC', 'NC', ''):
                    continue
                normalized = normalize_mic_value(label_text.strip())
                m = re.match(r'^(.+?)\s+[<>=]*(\d+\.?\d*)$', normalized)
                if m:
                    ab = m.group(1).strip()
                    if ab not in seen:
                        seen.add(ab)
                        cell = find_highest_mic_cell(ab, column_labels)
                        if cell:
                            highest_mic_cells.add(cell)

    manual_mic_cells = set()
    manual_gt_cells  = set()

    # Suppress conflicting matplotlib key bindings
    _saved_keymap = {}
    for km in ('keymap.zoom', 'keymap.back', 'keymap.forward', 'keymap.home',
               'keymap.pan', 'keymap.fullscreen', 'keymap.save', 'keymap.quit',
               'keymap.quit_all', 'keymap.grid', 'keymap.yscale', 'keymap.xscale'):
        _saved_keymap[km] = list(plt.rcParams.get(km, []))
        plt.rcParams[km] = []

    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.imshow(img_rgb)
    overlay_artists = []

    def _cell_center(ri, ci):
        tl, tr = pts[ri][ci], pts[ri][ci + 1]
        bl, br = pts[ri + 1][ci], pts[ri + 1][ci + 1]
        return ((tl[0] + tr[0] + bl[0] + br[0]) / 4,
                (tl[1] + tr[1] + bl[1] + br[1]) / 4)

    def _cell_radius(ri, ci):
        cw = col_bnd[ci + 1] - col_bnd[ci]
        ch = row_bnd[ri + 1] - row_bnd[ri]
        return min(cw, ch) / 2

    def draw_overlay():
        for a in overlay_artists:
            a.remove()
        overlay_artists.clear()

        # Grid lines
        for i in range(len(row_bnd)):
            p1, p2 = pts[i][0], pts[i][-1]
            ln, = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color='red', linewidth=0.8, zorder=2)
            overlay_artists.append(ln)
        for j in range(len(col_bnd)):
            p1, p2 = pts[0][j], pts[-1][j]
            ln, = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color='red', linewidth=0.8, zorder=2)
            overlay_artists.append(ln)

        # Auto MIC — green circles
        for (ri, ci) in mic_cells:
            if ri < len(row_bnd) - 1 and ci < len(col_bnd) - 1:
                cx, cy = _cell_center(ri, ci)
                r = _cell_radius(ri, ci)
                c = mpatches.Circle((cx, cy), r, fill=False, edgecolor='lime', linewidth=3, zorder=3)
                ax.add_patch(c)
                overlay_artists.append(c)

        # Auto GT — green lines above
        for (ri, ci) in gt_cells:
            if ri < len(row_bnd) - 1 and ci < len(col_bnd) - 1:
                tl, tr = pts[ri][ci], pts[ri][ci + 1]
                ln, = ax.plot([tl[0], tr[0]], [tl[1], tr[1]], color='lime', linewidth=4, zorder=3)
                overlay_artists.append(ln)

        # Manual MIC — pink circles
        for (ri, ci) in manual_mic_cells:
            if ri < len(row_bnd) - 1 and ci < len(col_bnd) - 1:
                cx, cy = _cell_center(ri, ci)
                r = _cell_radius(ri, ci)
                c = mpatches.Circle((cx, cy), r, fill=False, edgecolor='hotpink', linewidth=3, zorder=4)
                ax.add_patch(c)
                overlay_artists.append(c)

        # Manual GT — pink lines above
        for (ri, ci) in manual_gt_cells:
            if ri < len(row_bnd) - 1 and ci < len(col_bnd) - 1:
                tl, tr = pts[ri][ci], pts[ri][ci + 1]
                ln, = ax.plot([tl[0], tr[0]], [tl[1], tr[1]], color='hotpink', linewidth=4, zorder=4)
                overlay_artists.append(ln)

        n_manual = len(manual_mic_cells) + len(manual_gt_cells)
        ax.set_xlim(0, img_rgb.shape[1])
        ax.set_ylim(img_rgb.shape[0], 0)
        ax.set_title(
            f"Manual MIC Selection  |  Click: MIC circle  |  Shift+click: GT line  |  Right-click: remove  |  Enter: confirm"
            f"  ({n_manual} manual call{'s' if n_manual != 1 else ''} so far)\n"
            "Green = auto MIC  |  Pink circle = manual MIC  |  Pink line = manual GT (highest MIC)"
        )
        fig.canvas.draw_idle()

    def hit_test(px, py):
        """Return (row_idx, col_idx) for display coords (px, py), or None if outside grid."""
        ux, uy = rotate_point(px, py, grid_cx, grid_cy, -angle_rad)
        ri = next((i for i in range(len(row_bnd) - 1) if row_bnd[i] <= uy < row_bnd[i + 1]), None)
        ci = next((j for j in range(len(col_bnd) - 1) if col_bnd[j] <= ux < col_bnd[j + 1]), None)
        if ri is not None and ci is not None:
            return (ri, ci)
        return None

    def on_click(event):
        if event.xdata is None or event.ydata is None:
            return
        cell = hit_test(event.xdata, event.ydata)
        if cell is None:
            return
        ri, ci = cell
        if event.button == 1:
            shift = event.key in ('shift', 'shift+left', 'shift+right')
            if shift:  # Shift+click — GT line
                manual_mic_cells.discard(cell)
                manual_gt_cells.add(cell)
                print(f"  Manual highest MIC (line) added: row {ri}, col {ci}")
            else:  # Plain click — MIC circle
                manual_gt_cells.discard(cell)
                manual_mic_cells.add(cell)
                print(f"  Manual MIC (circle) added: row {ri}, col {ci}")
        elif event.button == 3:  # Right-click — remove
            if cell in manual_mic_cells or cell in manual_gt_cells:
                manual_mic_cells.discard(cell)
                manual_gt_cells.discard(cell)
                print(f"  Manual MIC removed: row {ri}, col {ci}")
        draw_overlay()

    def on_key(event):
        if event.key == 'enter':
            plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    draw_overlay()
    plt.tight_layout()
    plt.show()

    for km, val in _saved_keymap.items():
        plt.rcParams[km] = val

    print(f"Manual MIC selection done: {len(manual_mic_cells)} circles, {len(manual_gt_cells)} lines")
    return manual_mic_cells, manual_gt_cells


def grid_points(img_pil, row_positions, col_positions, col_spacing, offset_x, offset_y, angle_deg):
    """Grid geometry as drawn: (points[row_boundary][col_boundary] rotated,
    row boundaries, column boundaries, row centres, column centres). The offset
    is constrained so the grid stays inside the plate's non-black area."""
    cb = get_content_bounds(img_pil)
    offset_x, offset_y = constrain_grid_offset(
        row_positions, col_positions, col_spacing, offset_x, offset_y, cb)
    row_pos = [r + offset_y for r in row_positions]
    col_pos = [c + offset_x for c in col_positions]
    half = col_spacing / 2          # square cells: row spacing = column spacing
    rows_b = [row_pos[0] - half] + [(row_pos[i] + row_pos[i + 1]) / 2
                                     for i in range(len(row_pos) - 1)] + [row_pos[-1] + half]
    cols_b = [col_pos[0] - half] + [(col_pos[i] + col_pos[i + 1]) / 2
                                     for i in range(len(col_pos) - 1)] + [col_pos[-1] + half]
    gcx = (cols_b[0] + cols_b[-1]) / 2
    gcy = (rows_b[0] + rows_b[-1]) / 2
    a = np.radians(angle_deg)
    points = [[rotate_point(x, y, gcx, gcy, a) for x in cols_b] for y in rows_b]
    return points, rows_b, cols_b, row_pos, col_pos


def draw_grid_and_labels(img_pil, row_positions, col_positions, row_spacing, col_spacing,
                         offset_x, offset_y, input_path, line_color, line_width, expected_cols,
                         mic_cells=None, angle_deg=0.0, gt_cells=None, metadata=None,
                         manual_mic_cells=None, manual_gt_cells=None):
    """
    Draw the grid lines, labels, and overlays on the PIL image.
    Supports rotation of the grid by angle_deg degrees.
    Returns the modified PIL image.
    """
    draw = ImageDraw.Draw(img_pil)
    height, width = img_pil.height, img_pil.width
    row_spacing = col_spacing       # square cells
    points, grid_row_boundaries, grid_col_boundaries, row_pos, col_pos = grid_points(
        img_pil, row_positions, col_positions, col_spacing, offset_x, offset_y, angle_deg)

    # Draw horizontal grid lines
    for i in range(len(grid_row_boundaries)):
        p1 = points[i][0]
        p2 = points[i][-1]
        draw.line([p1, p2], fill=line_color, width=line_width)

    # Draw vertical grid lines
    for j in range(len(grid_col_boundaries)):
        p1 = points[0][j]
        p2 = points[-1][j]
        draw.line([p1, p2], fill=line_color, width=line_width)

    # Draw green outlines on MIC call cells
    if mic_cells:
        draw = ImageDraw.Draw(img_pil)
        mic_outline_color = (0, 255, 0)  # Green
        mic_outline_width = 6
        for (row_idx, col_idx) in mic_cells:
            if row_idx < len(grid_row_boundaries) - 1 and col_idx < len(grid_col_boundaries) - 1:
                # Use rotated corners to find cell center
                tl = points[row_idx][col_idx]
                tr = points[row_idx][col_idx + 1]
                bl = points[row_idx + 1][col_idx]
                br = points[row_idx + 1][col_idx + 1]
                cx = (tl[0] + tr[0] + bl[0] + br[0]) / 4
                cy = (tl[1] + tr[1] + bl[1] + br[1]) / 4
                # Cell dimensions from unrotated boundaries (rotation preserves size)
                cell_w = grid_col_boundaries[col_idx + 1] - grid_col_boundaries[col_idx]
                cell_h = grid_row_boundaries[row_idx + 1] - grid_row_boundaries[row_idx]
                diameter = min(cell_w, cell_h)
                r = diameter / 2
                safe_w = min(mic_outline_width, max(0, int(r) - 1))
                for w in range(safe_w):
                    draw.ellipse(
                        [cx - r + w, cy - r + w, cx + r - w, cy + r - w],
                        outline=mic_outline_color
                    )

    # Draw darker green outlines on manual MIC call cells
    if manual_mic_cells:
        draw = ImageDraw.Draw(img_pil)
        manual_outline_color = (0, 240, 0)  # Darker green
        manual_outline_width = 6
        for (row_idx, col_idx) in manual_mic_cells:
            if row_idx < len(grid_row_boundaries) - 1 and col_idx < len(grid_col_boundaries) - 1:
                tl = points[row_idx][col_idx]
                tr = points[row_idx][col_idx + 1]
                bl = points[row_idx + 1][col_idx]
                br = points[row_idx + 1][col_idx + 1]
                cx = (tl[0] + tr[0] + bl[0] + br[0]) / 4
                cy = (tl[1] + tr[1] + bl[1] + br[1]) / 4
                cell_w = grid_col_boundaries[col_idx + 1] - grid_col_boundaries[col_idx]
                cell_h = grid_row_boundaries[row_idx + 1] - grid_row_boundaries[row_idx]
                diameter = min(cell_w, cell_h)
                r = diameter / 2
                safe_w = min(manual_outline_width, max(0, int(r) - 1))
                for w in range(safe_w):
                    draw.ellipse(
                        [cx - r + w, cy - r + w, cx + r - w, cy + r - w],
                        outline=manual_outline_color
                    )

    # Add labels if filename contains "Ent Panel 2_v3" or "ENT Panel 2_v4"
    filename = os.path.basename(input_path)
    is_qc = "ATCC" in filename or "NCTC" in filename
    if "Ent Panel 2_v3" in filename or "ENT Panel 2_v4" in filename:
        print("Adding antibiotic labels to grid...")

        ent_panel_2_key = "ENT Panel 2_v4" if "ENT Panel 2_v4" in filename else "Ent Panel 2_v3"
        column_labels = (ENT_PANEL_Phase2_2V4_LABELS if ent_panel_2_key == "ENT Panel 2_v4"
                          else ENT_PANEL_2V3_LABELS)

        try:
            font = ImageFont.truetype("arialbd.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

        overlay = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        cells_with_labels = set()
        actual_rows = len(row_pos)
        actual_cols = len(col_pos)

        # Draw label backgrounds
        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                cells_with_labels.add((row_idx, col_idx))

                bbox = overlay_draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding

                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Gray mask for cells without labels
        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    tl = points[row_idx][col_idx]
                    tr = points[row_idx][col_idx + 1]
                    bl = points[row_idx + 1][col_idx]
                    br = points[row_idx + 1][col_idx + 1]
                    overlay_draw.polygon(
                        [tl, tr, br, bl],
                        fill=(128, 128, 128, 180)
                    )

        # Position label backgrounds
        row_labels_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        try:
            position_font = ImageFont.truetype("arialbd.ttf", 14)
        except:
            try:
                position_font = ImageFont.truetype("arial.ttf", 14)
            except:
                position_font = ImageFont.load_default()

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = overlay_draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Composite overlay
        img_pil = img_pil.convert('RGBA')
        img_pil = Image.alpha_composite(img_pil, overlay)
        img_pil = img_pil.convert('RGB')

        # Draw text on top
        draw = ImageDraw.Draw(img_pil)

        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding
                draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                draw.text((text_x, text_y), position_label, fill=(255, 255, 255), font=position_font)

        # Draw thick borders around antibiotic groups
        # Build a map of (row_idx, col_idx) -> antibiotic name
        cell_to_antibiotic = {}
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text in ('GC', 'NC'):
                    continue
                # Extract antibiotic name (everything before the first number/operator)
                match = re.match(r'^(.+?)\s+[\d<>=]', label_text)
                if match:
                    cell_to_antibiotic[(row_idx, col_idx)] = match.group(1)

        group_border_color = (0, 0, 255)  
        group_border_width = 10

        for (row_idx, col_idx), antibiotic in cell_to_antibiotic.items():
            # Get rotated corners of this cell
            tl = points[row_idx][col_idx]
            tr = points[row_idx][col_idx + 1]
            bl = points[row_idx + 1][col_idx]
            br = points[row_idx + 1][col_idx + 1]

            # Check each edge - draw thick border if neighbor is different group
            # Top edge
            neighbor_above = cell_to_antibiotic.get((row_idx - 1, col_idx))
            if neighbor_above != antibiotic:
                draw.line([tl, tr], fill=group_border_color, width=group_border_width)

            # Bottom edge
            neighbor_below = cell_to_antibiotic.get((row_idx + 1, col_idx))
            if neighbor_below != antibiotic:
                draw.line([bl, br], fill=group_border_color, width=group_border_width)

            # Left edge
            neighbor_left = cell_to_antibiotic.get((row_idx, col_idx - 1))
            if neighbor_left != antibiotic:
                draw.line([tl, bl], fill=group_border_color, width=group_border_width)

            # Right edge
            neighbor_right = cell_to_antibiotic.get((row_idx, col_idx + 1))
            if neighbor_right != antibiotic:
                draw.line([tr, br], fill=group_border_color, width=group_border_width)

        organism = (metadata or {}).get('ORGANISM', '')
        draw_panel_breakpoints(draw, points, column_labels, ent_panel_2_key, organism, is_qc)

    # Add labels if filename contains "PSEU Panel"
    filename = os.path.basename(input_path)
    if "PSEU Panel" in filename:
        print("Adding antibiotic labels to grid...")
    
        column_labels = PSEU_PANEL_LABELS

        try:
            font = ImageFont.truetype("arialbd.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

        overlay = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        cells_with_labels = set()
        actual_rows = len(row_pos)
        actual_cols = len(col_pos)

        # Draw label backgrounds
        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                cells_with_labels.add((row_idx, col_idx))

                bbox = overlay_draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding

                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Gray mask for cells without labels
        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    tl = points[row_idx][col_idx]
                    tr = points[row_idx][col_idx + 1]
                    bl = points[row_idx + 1][col_idx]
                    br = points[row_idx + 1][col_idx + 1]
                    overlay_draw.polygon(
                        [tl, tr, br, bl],
                        fill=(128, 128, 128, 180)
                    )

        # Position label backgrounds
        row_labels_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        try:
            position_font = ImageFont.truetype("arialbd.ttf", 14)
        except:
            try:
                position_font = ImageFont.truetype("arial.ttf", 14)
            except:
                position_font = ImageFont.load_default()

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = overlay_draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Composite overlay
        img_pil = img_pil.convert('RGBA')
        img_pil = Image.alpha_composite(img_pil, overlay)
        img_pil = img_pil.convert('RGB')

        # Draw text on top
        draw = ImageDraw.Draw(img_pil)

        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding
                draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                draw.text((text_x, text_y), position_label, fill=(255, 255, 255), font=position_font)

        # Draw thick borders around antibiotic groups
        # Build a map of (row_idx, col_idx) -> antibiotic name
        cell_to_antibiotic = {}
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text in ('GC', 'NC'):
                    continue
                # Extract antibiotic name (everything before the first number/operator)
                match = re.match(r'^(.+?)\s+[\d<>=]', label_text)
                if match:
                    cell_to_antibiotic[(row_idx, col_idx)] = match.group(1)

        group_border_color = (0, 0, 255)  
        group_border_width = 10

        for (row_idx, col_idx), antibiotic in cell_to_antibiotic.items():
            # Get rotated corners of this cell
            tl = points[row_idx][col_idx]
            tr = points[row_idx][col_idx + 1]
            bl = points[row_idx + 1][col_idx]
            br = points[row_idx + 1][col_idx + 1]

            # Check each edge - draw thick border if neighbor is different group
            # Top edge
            neighbor_above = cell_to_antibiotic.get((row_idx - 1, col_idx))
            if neighbor_above != antibiotic:
                draw.line([tl, tr], fill=group_border_color, width=group_border_width)

            # Bottom edge
            neighbor_below = cell_to_antibiotic.get((row_idx + 1, col_idx))
            if neighbor_below != antibiotic:
                draw.line([bl, br], fill=group_border_color, width=group_border_width)

            # Left edge
            neighbor_left = cell_to_antibiotic.get((row_idx, col_idx - 1))
            if neighbor_left != antibiotic:
                draw.line([tl, bl], fill=group_border_color, width=group_border_width)

            # Right edge
            neighbor_right = cell_to_antibiotic.get((row_idx, col_idx + 1))
            if neighbor_right != antibiotic:
                draw.line([tr, br], fill=group_border_color, width=group_border_width)


        organism = (metadata or {}).get('ORGANISM', '')
        draw_panel_breakpoints(draw, points, column_labels, "PSEU Panel", organism, is_qc)

# Add labels if filename contains "STA Panel"
    filename = os.path.basename(input_path)
    if "STA_" in filename:
        print("Adding antibiotic labels to grid...")
    
        column_labels = STA_v2_PANEL_LABELS

        try:
            font = ImageFont.truetype("arialbd.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

        overlay = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        cells_with_labels = set()
        actual_rows = len(row_pos)
        actual_cols = len(col_pos)

        # Draw label backgrounds
        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                cells_with_labels.add((row_idx, col_idx))

                bbox = overlay_draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding

                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Gray mask for cells without labels
        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    tl = points[row_idx][col_idx]
                    tr = points[row_idx][col_idx + 1]
                    bl = points[row_idx + 1][col_idx]
                    br = points[row_idx + 1][col_idx + 1]
                    overlay_draw.polygon(
                        [tl, tr, br, bl],
                        fill=(128, 128, 128, 180)
                    )

        # Position label backgrounds
        row_labels_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        try:
            position_font = ImageFont.truetype("arialbd.ttf", 14)
        except:
            try:
                position_font = ImageFont.truetype("arial.ttf", 14)
            except:
                position_font = ImageFont.load_default()

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = overlay_draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Composite overlay
        img_pil = img_pil.convert('RGBA')
        img_pil = Image.alpha_composite(img_pil, overlay)
        img_pil = img_pil.convert('RGB')

        # Draw text on top
        draw = ImageDraw.Draw(img_pil)

        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding
                draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                draw.text((text_x, text_y), position_label, fill=(255, 255, 255), font=position_font)

        # Draw thick borders around antibiotic groups
        # Build a map of (row_idx, col_idx) -> antibiotic name
        cell_to_antibiotic = {}
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text in ('GC', 'NC'):
                    continue
                # Extract antibiotic name (everything before the first number/operator)
                match = re.match(r'^(.+?)\s+[\d<>=]', label_text)
                if match:
                    cell_to_antibiotic[(row_idx, col_idx)] = match.group(1)

        group_border_color = (0, 0, 255)  
        group_border_width = 10

        for (row_idx, col_idx), antibiotic in cell_to_antibiotic.items():
            # Get rotated corners of this cell
            tl = points[row_idx][col_idx]
            tr = points[row_idx][col_idx + 1]
            bl = points[row_idx + 1][col_idx]
            br = points[row_idx + 1][col_idx + 1]

            # Check each edge - draw thick border if neighbor is different group
            # Top edge
            neighbor_above = cell_to_antibiotic.get((row_idx - 1, col_idx))
            if neighbor_above != antibiotic:
                draw.line([tl, tr], fill=group_border_color, width=group_border_width)

            # Bottom edge
            neighbor_below = cell_to_antibiotic.get((row_idx + 1, col_idx))
            if neighbor_below != antibiotic:
                draw.line([bl, br], fill=group_border_color, width=group_border_width)

            # Left edge
            neighbor_left = cell_to_antibiotic.get((row_idx, col_idx - 1))
            if neighbor_left != antibiotic:
                draw.line([tl, bl], fill=group_border_color, width=group_border_width)

            # Right edge
            neighbor_right = cell_to_antibiotic.get((row_idx, col_idx + 1))
            if neighbor_right != antibiotic:
                draw.line([tr, br], fill=group_border_color, width=group_border_width)


        organism = (metadata or {}).get('ORGANISM', '')
        draw_panel_breakpoints(draw, points, column_labels, "STA_", organism, is_qc)

    # Add labels if filename contains "ENT Supp"
    filename = os.path.basename(input_path)
    if "ENT Supp" in filename:
        print("Adding antibiotic labels to grid...")

        column_labels = ENT_SUPP_PANEL_LABELS

        try:
            font = ImageFont.truetype("arialbd.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

        overlay = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        cells_with_labels = set()
        actual_rows = len(row_pos)
        actual_cols = len(col_pos)

        # Draw label backgrounds
        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                cells_with_labels.add((row_idx, col_idx))

                bbox = overlay_draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding

                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Gray mask for cells without labels
        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    tl = points[row_idx][col_idx]
                    tr = points[row_idx][col_idx + 1]
                    bl = points[row_idx + 1][col_idx]
                    br = points[row_idx + 1][col_idx + 1]
                    overlay_draw.polygon(
                        [tl, tr, br, bl],
                        fill=(128, 128, 128, 180)
                    )

        # Position label backgrounds
        row_labels_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        try:
            position_font = ImageFont.truetype("arialbd.ttf", 14)
        except:
            try:
                position_font = ImageFont.truetype("arial.ttf", 14)
            except:
                position_font = ImageFont.load_default()

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = overlay_draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Composite overlay
        img_pil = img_pil.convert('RGBA')
        img_pil = Image.alpha_composite(img_pil, overlay)
        img_pil = img_pil.convert('RGB')

        # Draw text on top
        draw = ImageDraw.Draw(img_pil)

        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding
                draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                draw.text((text_x, text_y), position_label, fill=(255, 255, 255), font=position_font)

        # Draw thick borders around antibiotic groups
        # Build a map of (row_idx, col_idx) -> antibiotic name
        cell_to_antibiotic = {}
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text in ('GC', 'NC'):
                    continue
                # Extract antibiotic name (everything before the first number/operator)
                match = re.match(r'^(.+?)\s+[\d<>=]', label_text)
                if match:
                    cell_to_antibiotic[(row_idx, col_idx)] = match.group(1)

        group_border_color = (0, 0, 255)
        group_border_width = 10

        for (row_idx, col_idx), antibiotic in cell_to_antibiotic.items():
            # Get rotated corners of this cell
            tl = points[row_idx][col_idx]
            tr = points[row_idx][col_idx + 1]
            bl = points[row_idx + 1][col_idx]
            br = points[row_idx + 1][col_idx + 1]

            # Check each edge - draw thick border if neighbor is different group
            # Top edge
            neighbor_above = cell_to_antibiotic.get((row_idx - 1, col_idx))
            if neighbor_above != antibiotic:
                draw.line([tl, tr], fill=group_border_color, width=group_border_width)

            # Bottom edge
            neighbor_below = cell_to_antibiotic.get((row_idx + 1, col_idx))
            if neighbor_below != antibiotic:
                draw.line([bl, br], fill=group_border_color, width=group_border_width)

            # Left edge
            neighbor_left = cell_to_antibiotic.get((row_idx, col_idx - 1))
            if neighbor_left != antibiotic:
                draw.line([tl, bl], fill=group_border_color, width=group_border_width)

            # Right edge
            neighbor_right = cell_to_antibiotic.get((row_idx, col_idx + 1))
            if neighbor_right != antibiotic:
                draw.line([tr, br], fill=group_border_color, width=group_border_width)

        organism = (metadata or {}).get('ORGANISM', '')
        draw_panel_breakpoints(draw, points, column_labels, "ENT Supp", organism, is_qc)

    # Add labels if filename contains "ENT Panel 1_v2", "Entero Panel 1", or "Ent_1_Phase_2"
    if ("ENT Panel 1_v2" in filename or "Entero Panel 1" in filename
            or "Ent_1_Phase_2" in filename):
        print("Adding antibiotic labels to grid...")

        ent_panel_1_key = "ENT Panel 1_v2" if "ENT Panel 1_v2" in filename else "ENT Panel 1 Phase 2"
        column_labels = (ENT_PANEL_1v2_LABELS if ent_panel_1_key == "ENT Panel 1_v2"
                          else ENT_PANEL_Phase2_1_LABELS)

        try:
            font = ImageFont.truetype("arialbd.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

        overlay = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        cells_with_labels = set()
        actual_rows = len(row_pos)
        actual_cols = len(col_pos)

        # Draw label backgrounds
        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                cells_with_labels.add((row_idx, col_idx))

                bbox = overlay_draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding

                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Gray mask for cells without labels
        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    tl = points[row_idx][col_idx]
                    tr = points[row_idx][col_idx + 1]
                    bl = points[row_idx + 1][col_idx]
                    br = points[row_idx + 1][col_idx + 1]
                    overlay_draw.polygon(
                        [tl, tr, br, bl],
                        fill=(128, 128, 128, 180)
                    )

        # Position label backgrounds
        row_labels_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        try:
            position_font = ImageFont.truetype("arialbd.ttf", 14)
        except:
            try:
                position_font = ImageFont.truetype("arial.ttf", 14)
            except:
                position_font = ImageFont.load_default()

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = overlay_draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Composite overlay
        img_pil = img_pil.convert('RGBA')
        img_pil = Image.alpha_composite(img_pil, overlay)
        img_pil = img_pil.convert('RGB')

        # Draw text on top
        draw = ImageDraw.Draw(img_pil)

        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding
                draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                draw.text((text_x, text_y), position_label, fill=(255, 255, 255), font=position_font)

        # Draw thick borders around antibiotic groups
        # Build a map of (row_idx, col_idx) -> antibiotic name
        cell_to_antibiotic = {}
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text in ('GC', 'NC'):
                    continue
                # Extract antibiotic name (everything before the first number/operator)
                match = re.match(r'^(.+?)\s+[\d<>=]', label_text)
                if match:
                    cell_to_antibiotic[(row_idx, col_idx)] = match.group(1)

        group_border_color = (0, 0, 255)
        group_border_width = 10

        for (row_idx, col_idx), antibiotic in cell_to_antibiotic.items():
            # Get rotated corners of this cell
            tl = points[row_idx][col_idx]
            tr = points[row_idx][col_idx + 1]
            bl = points[row_idx + 1][col_idx]
            br = points[row_idx + 1][col_idx + 1]

            # Check each edge - draw thick border if neighbor is different group
            # Top edge
            neighbor_above = cell_to_antibiotic.get((row_idx - 1, col_idx))
            if neighbor_above != antibiotic:
                draw.line([tl, tr], fill=group_border_color, width=group_border_width)

            # Bottom edge
            neighbor_below = cell_to_antibiotic.get((row_idx + 1, col_idx))
            if neighbor_below != antibiotic:
                draw.line([bl, br], fill=group_border_color, width=group_border_width)

            # Left edge
            neighbor_left = cell_to_antibiotic.get((row_idx, col_idx - 1))
            if neighbor_left != antibiotic:
                draw.line([tl, bl], fill=group_border_color, width=group_border_width)

            # Right edge
            neighbor_right = cell_to_antibiotic.get((row_idx, col_idx + 1))
            if neighbor_right != antibiotic:
                draw.line([tr, br], fill=group_border_color, width=group_border_width)

        organism = (metadata or {}).get('ORGANISM', '')
        draw_panel_breakpoints(draw, points, column_labels, ent_panel_1_key, organism, is_qc)

    # Add labels if filename contains "ACIN Supp Panel"
    if "ACIN Supp Panel" in filename:
        print("Adding antibiotic labels to grid...")

        column_labels = ACIN_SUPP_PANEL_LABELS 

        try:
            font = ImageFont.truetype("arialbd.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

        overlay = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        cells_with_labels = set()
        actual_rows = len(row_pos)
        actual_cols = len(col_pos)

        # Draw label backgrounds
        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                cells_with_labels.add((row_idx, col_idx))

                bbox = overlay_draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding

                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Gray mask for cells without labels
        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    tl = points[row_idx][col_idx]
                    tr = points[row_idx][col_idx + 1]
                    bl = points[row_idx + 1][col_idx]
                    br = points[row_idx + 1][col_idx + 1]
                    overlay_draw.polygon(
                        [tl, tr, br, bl],
                        fill=(128, 128, 128, 180)
                    )

        # Position label backgrounds
        row_labels_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        try:
            position_font = ImageFont.truetype("arialbd.ttf", 14)
        except:
            try:
                position_font = ImageFont.truetype("arial.ttf", 14)
            except:
                position_font = ImageFont.load_default()

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = overlay_draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Composite overlay
        img_pil = img_pil.convert('RGBA')
        img_pil = Image.alpha_composite(img_pil, overlay)
        img_pil = img_pil.convert('RGB')

        # Draw text on top
        draw = ImageDraw.Draw(img_pil)

        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding
                draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                draw.text((text_x, text_y), position_label, fill=(255, 255, 255), font=position_font)

        # Draw thick borders around antibiotic groups
        # Build a map of (row_idx, col_idx) -> antibiotic name
        cell_to_antibiotic = {}
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text in ('GC', 'NC'):
                    continue
                # Extract antibiotic name (everything before the first number/operator)
                match = re.match(r'^(.+?)\s+[\d<>=]', label_text)
                if match:
                    cell_to_antibiotic[(row_idx, col_idx)] = match.group(1)

        group_border_color = (0, 0, 255)
        group_border_width = 10

        for (row_idx, col_idx), antibiotic in cell_to_antibiotic.items():
            tl = points[row_idx][col_idx]
            tr = points[row_idx][col_idx + 1]
            bl = points[row_idx + 1][col_idx]
            br = points[row_idx + 1][col_idx + 1]

            neighbor_above = cell_to_antibiotic.get((row_idx - 1, col_idx))
            if neighbor_above != antibiotic:
                draw.line([tl, tr], fill=group_border_color, width=group_border_width)

            neighbor_below = cell_to_antibiotic.get((row_idx + 1, col_idx))
            if neighbor_below != antibiotic:
                draw.line([bl, br], fill=group_border_color, width=group_border_width)

            neighbor_left = cell_to_antibiotic.get((row_idx, col_idx - 1))
            if neighbor_left != antibiotic:
                draw.line([tl, bl], fill=group_border_color, width=group_border_width)

            neighbor_right = cell_to_antibiotic.get((row_idx, col_idx + 1))
            if neighbor_right != antibiotic:
                draw.line([tr, br], fill=group_border_color, width=group_border_width)

        organism = (metadata or {}).get('ORGANISM', '')
        draw_panel_breakpoints(draw, points, column_labels, "ACIN Supp Panel", organism, is_qc)

    # Add labels if filename contains "ACIN Panel" (but not Supp)
    if "ACIN Panel" in filename and "ACIN Supp" not in filename:
        print("Adding antibiotic labels to grid...")

        column_labels = ACIN_PANEL_LABELS

        try:
            font = ImageFont.truetype("arialbd.ttf", 16)
        except:
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except:
                font = ImageFont.load_default()

        overlay = Image.new('RGBA', img_pil.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        cells_with_labels = set()
        actual_rows = len(row_pos)
        actual_cols = len(col_pos)

        # Draw label backgrounds
        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                cells_with_labels.add((row_idx, col_idx))

                bbox = overlay_draw.textbbox((0, 0), label_text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding

                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Gray mask for cells without labels
        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    tl = points[row_idx][col_idx]
                    tr = points[row_idx][col_idx + 1]
                    bl = points[row_idx + 1][col_idx]
                    br = points[row_idx + 1][col_idx + 1]
                    overlay_draw.polygon(
                        [tl, tr, br, bl],
                        fill=(128, 128, 128, 180)
                    )

        # Position label backgrounds
        row_labels_list = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        try:
            position_font = ImageFont.truetype("arialbd.ttf", 14)
        except:
            try:
                position_font = ImageFont.truetype("arial.ttf", 14)
            except:
                position_font = ImageFont.load_default()

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = overlay_draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                bg_padding = 2
                overlay_draw.rectangle(
                    [text_x - bg_padding, text_y - bg_padding,
                     text_x + text_width + bg_padding, text_y + text_height + bg_padding],
                    fill=(0, 0, 0, 200)
                )

        # Composite overlay
        img_pil = img_pil.convert('RGBA')
        img_pil = Image.alpha_composite(img_pil, overlay)
        img_pil = img_pil.convert('RGB')

        # Draw text on top
        draw = ImageDraw.Draw(img_pil)

        for col_idx, labels in column_labels.items():
            if col_idx >= actual_cols:
                continue
            for row_idx in range(min(actual_rows, len(labels))):
                label_text = labels[row_idx]
                if not label_text:
                    continue

                # Use rotated top-left corner of cell
                tl = points[row_idx][col_idx]
                padding = 3
                text_x = tl[0] + padding
                text_y = tl[1] + padding
                draw.text((text_x, text_y), label_text, fill=(255, 255, 255), font=font)

        for row_idx in range(actual_rows):
            for col_idx in range(actual_cols):
                if (row_idx, col_idx) not in cells_with_labels:
                    continue
                position_label = f"{row_labels_list[row_idx]}{col_idx + 1}"
                bbox = draw.textbbox((0, 0), position_label, font=position_font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                # Use rotated bottom-right corner of cell
                br = points[row_idx + 1][col_idx + 1]
                padding = 3
                text_x = br[0] - text_width - padding
                text_y = br[1] - text_height - padding
                draw.text((text_x, text_y), position_label, fill=(255, 255, 255), font=position_font)

        # Draw thick borders around antibiotic groups
        # Build a map of (row_idx, col_idx) -> antibiotic name
        cell_to_antibiotic = {}
        for col_idx, labels in column_labels.items():
            for row_idx, label_text in enumerate(labels):
                if not label_text or label_text in ('GC', 'NC'):
                    continue
                # Extract antibiotic name (everything before the first number/operator)
                match = re.match(r'^(.+?)\s+[\d<>=]', label_text)
                if match:
                    cell_to_antibiotic[(row_idx, col_idx)] = match.group(1)

        group_border_color = (0, 0, 255)
        group_border_width = 10

        for (row_idx, col_idx), antibiotic in cell_to_antibiotic.items():
            tl = points[row_idx][col_idx]
            tr = points[row_idx][col_idx + 1]
            bl = points[row_idx + 1][col_idx]
            br = points[row_idx + 1][col_idx + 1]

            neighbor_above = cell_to_antibiotic.get((row_idx - 1, col_idx))
            if neighbor_above != antibiotic:
                draw.line([tl, tr], fill=group_border_color, width=group_border_width)

            neighbor_below = cell_to_antibiotic.get((row_idx + 1, col_idx))
            if neighbor_below != antibiotic:
                draw.line([bl, br], fill=group_border_color, width=group_border_width)

            neighbor_left = cell_to_antibiotic.get((row_idx, col_idx - 1))
            if neighbor_left != antibiotic:
                draw.line([tl, bl], fill=group_border_color, width=group_border_width)

            neighbor_right = cell_to_antibiotic.get((row_idx, col_idx + 1))
            if neighbor_right != antibiotic:
                draw.line([tr, br], fill=group_border_color, width=group_border_width)

        organism = (metadata or {}).get('ORGANISM', '')
        draw_panel_breakpoints(draw, points, column_labels, "ACIN Panel", organism, is_qc)

    # Draw QC range lines (orange dashed) for ATCC/NCTC quality-control images
    if is_qc:
        qc_strain = extract_qc_strain(filename)
        if qc_strain:
            if "Ent Panel 2_v3" in filename:
                qc_labels, qc_panel_key = ENT_PANEL_2V3_LABELS, "Ent Panel 2_v3"
            elif "ENT Panel 2_v4" in filename:
                qc_labels, qc_panel_key = ENT_PANEL_Phase2_2V4_LABELS, "ENT Panel 2_v4"
            elif "PSEU Panel" in filename:
                qc_labels, qc_panel_key = PSEU_PANEL_LABELS, "PSEU Panel"
            elif "STA_" in filename:
                qc_labels, qc_panel_key = STA_v2_PANEL_LABELS, "STA_"
            elif "ENT Supp" in filename:
                qc_labels, qc_panel_key = ENT_SUPP_PANEL_LABELS, "ENT Supp"
            elif "ENT Panel 1_v2" in filename:
                qc_labels, qc_panel_key = ENT_PANEL_1v2_LABELS, "ENT Panel 1_v2"
            elif "Entero Panel 1" in filename or "Ent_1_Phase_2" in filename:
                qc_labels, qc_panel_key = ENT_PANEL_Phase2_1_LABELS, "ENT Panel 1 Phase 2"
            elif "ACIN Supp Panel" in filename:
                qc_labels, qc_panel_key = ACIN_SUPP_PANEL_LABELS, "ACIN Supp Panel"
            elif "ACIN Panel" in filename:
                qc_labels, qc_panel_key = ACIN_PANEL_LABELS, "ACIN Panel"
            else:
                qc_labels, qc_panel_key = None, None
            if qc_labels:
                print(f"Drawing QC range lines for strain: {qc_strain}")
                draw_qc_ranges(draw, points, qc_labels, qc_strain, qc_panel_key)
        else:
            print("Warning: ATCC/NCTC image but could not identify strain from filename")

    # MOVED TO AFTER GRID SO ON TOP Draw Green line above cells where testrslt contained ">"
    if gt_cells:
        gt_line_color = (0, 255, 0)  # Green
        gt_line_width = 6
        for (row_idx, col_idx) in gt_cells:
            if row_idx < len(grid_row_boundaries) - 1 and col_idx < len(grid_col_boundaries) - 1:
                # Top edge of the cell
                tl = points[row_idx][col_idx]
                tr = points[row_idx][col_idx + 1]
                draw.line([tl, tr], fill=gt_line_color, width=gt_line_width)
                print(f"  GT line drawn above row {row_idx}, col {col_idx}")

    # Draw pink line above cells from manual highest-MIC selection
    if manual_gt_cells:
        manual_gt_color = (0, 240, 0)  # Hot pink
        manual_gt_width = 6
        for (row_idx, col_idx) in manual_gt_cells:
            if row_idx < len(grid_row_boundaries) - 1 and col_idx < len(grid_col_boundaries) - 1:
                tl = points[row_idx][col_idx]
                tr = points[row_idx][col_idx + 1]
                draw.line([tl, tr], fill=manual_gt_color, width=manual_gt_width)
                print(f"  Manual GT (pink) line drawn above row {row_idx}, col {col_idx}")

    return img_pil


def detect_and_grid_circles(input_path, output_path, expected_rows=8, expected_cols=12,
                           line_color=(0, 0, 255), line_width=2, csv_path=None):
    """
    Detect circles in an image and draw a grid around them.
    Shows an interactive window for the user to adjust grid alignment before saving.

    Args:
        input_path: Path to the input image
        output_path: Path to save the output image
        expected_rows: Expected number of rows of circles (default: 8)
        expected_cols: Expected number of columns of circles (default: 12)
        line_color: RGB color tuple for grid lines (default: red)
        line_width: Width of grid lines in pixels (default: 2)
        csv_path: Path to BMD import CSV file for MIC call highlighting (optional)
    """
    # Read image with OpenCV (np.fromfile handles Unicode paths on Windows)
    raw = np.fromfile(input_path, dtype=np.uint8)
    img_cv = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img_cv is None:
        print(f"Error: Could not load image at '{input_path}'. Check that the file exists and is a valid image.")
        return

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    was_flipped = False

    # # Apply EXIF orientation to OpenCV image
    # pil_tmp = Image.open(input_path)
    # exif_orientation = None
    # try:
    #     exif = pil_tmp.getexif()
    #     exif_orientation = exif.get(0x0112)
    # except Exception:
    #     pass
    # pil_tmp.close()

    # if exif_orientation is not None and exif_orientation != 1:
    #     print(f"Applying EXIF orientation: {exif_orientation}")
    #     if exif_orientation == 2:
    #         img_cv = cv2.flip(img_cv, 1)
    #     elif exif_orientation == 3:
    #         img_cv = cv2.rotate(img_cv, cv2.ROTATE_180)
    #     elif exif_orientation == 4:
    #         img_cv = cv2.flip(img_cv, 0)
    #     elif exif_orientation == 6:
    #         img_cv = cv2.rotate(img_cv, cv2.ROTATE_90_CLOCKWISE)
    #     elif exif_orientation == 8:
    #         img_cv = cv2.rotate(img_cv, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # Preprocessing
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    # Detect circles
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1,
        minDist=50, param1=50, param2=28,
        minRadius=25, maxRadius=55
    )

    if circles is None:
        print("No circles detected! Try adjusting detection parameters.")
        return

    circles = np.uint16(np.around(circles))
    circle_data = []
    for circle in circles[0, :]:
        x, y, r = circle
        circle_data.append({'x': x, 'y': y, 'radius': r})

    print(f"Detected {len(circle_data)} circles (before filtering)")

    # Filter circles whose diameter deviates more than 25% from the median
    if circle_data:
        radii = [c['radius'] for c in circle_data]
        median_radius = float(np.median(radii))
        low_r  = median_radius * 0.75
        high_r = median_radius * 1.25
        before = len(circle_data)
        circle_data = [c for c in circle_data if low_r <= c['radius'] <= high_r]
        removed = before - len(circle_data)
        print(f"Median radius: {median_radius:.1f}px  |  kept {len(circle_data)}/{before} circles "
              f"(removed {removed} outliers outside [{low_r:.1f}, {high_r:.1f}]px)")

    # Group circles into rows
    circle_data.sort(key=lambda c: c['y'])
    img_height = img_cv.shape[0]
    expected_row_spacing = img_height / (expected_rows + 1)
    y_tol = expected_row_spacing * 0.4

    row_groups = []
    for circle in circle_data:
        found_group = None
        for group in row_groups:
            if abs(circle['y'] - group['avg_y']) < y_tol:
                found_group = group
                break
        if found_group is not None:
            found_group['circles'].append(circle)
            n = len(found_group['circles'])
            found_group['avg_y'] = sum(c['y'] for c in found_group['circles']) / n
        else:
            row_groups.append({'circles': [circle], 'avg_y': float(circle['y'])})

    y_groups = {int(g['avg_y']): g['circles'] for g in row_groups}

    # Keep valid rows
    valid_rows = []
    for y, circs in y_groups.items():
        if len(circs) >= expected_cols * 0.65:
            valid_rows.append((y, circs, len(circs)))

    valid_rows.sort(key=lambda x: x[2], reverse=True)
    valid_rows = valid_rows[:expected_rows]
    valid_rows.sort(key=lambda x: x[0])

    rows = []
    total_circles = 0
    for y, circs, count in valid_rows:
        circs.sort(key=lambda c: c['x'])
        if len(circs) > expected_cols:
            step = len(circs) / expected_cols
            selected = [circs[int(i * step)] for i in range(expected_cols)]
            rows.append(selected)
            total_circles += len(selected)
        else:
            rows.append(circs)
            total_circles += len(circs)

    print(f"Final grid: {total_circles} circles in {len(rows)} rows")

    if len(rows) == 0:
        print("No valid rows detected!")
        return

    # Compute grid positions
    row_positions = []
    for row in rows:
        avg_y = sum(c['y'] for c in row) / len(row)
        row_positions.append(avg_y)

    all_circles = [c for row in rows for c in row]
    avg_radius = sum(c['radius'] for c in all_circles) / len(all_circles)

    # Save first detected row y; row_positions regenerated after col_spacing is finalized
    first_row_y = row_positions[0]

    # Column spacing from circle gaps (robust median across ALL rows)
    all_col_gaps = []
    for row in rows:
        sorted_row = sorted(row, key=lambda c: c['x'])
        for i in range(len(sorted_row) - 1):
            gap = sorted_row[i + 1]['x'] - sorted_row[i]['x']
            if avg_radius * 1.2 < gap < avg_radius * 4:
                all_col_gaps.append(gap)
    col_spacing = float(np.median(all_col_gaps))

    # Check for sparse first column and remove stray circles before fitting
    longest_row = max(rows, key=len)
    longest_sorted = sorted(longest_row, key=lambda c: c['x'])
    ref_start_x = longest_sorted[0]['x']
    col0_circles = []  # (row_idx, circle)
    for row_idx, row in enumerate(rows):
        for c in row:
            col_idx = round((float(c['x']) - float(ref_start_x)) / col_spacing)
            if col_idx <= 0:
                col0_circles.append((row_idx, c))
    if 0 < len(col0_circles) < 5:
        for row_idx, c in col0_circles:
            rows[row_idx] = [ci for ci in rows[row_idx] if ci is not c]
        rows = [r for r in rows if len(r) > 0]
        # Recompute col_spacing from cleaned rows
        all_col_gaps = []
        for row in rows:
            sorted_row = sorted(row, key=lambda c: c['x'])
            for i in range(len(sorted_row) - 1):
                gap = sorted_row[i + 1]['x'] - sorted_row[i]['x']
                if avg_radius * 1.2 < gap < avg_radius * 4:
                    all_col_gaps.append(gap)
        col_spacing = float(np.median(all_col_gaps))

    # Row positions: use col_spacing (wells are square-pitched; column spacing is more reliable)
    row_positions = [first_row_y + i * col_spacing for i in range(expected_rows)]
    print(f"Row spacing (= column spacing): {col_spacing:.1f}, start: {first_row_y:.1f}")

    # Column positions: assign column indices to circles, then fit
    longest_row = max(rows, key=len)
    longest_sorted = sorted(longest_row, key=lambda c: c['x'])
    ref_start_x = longest_sorted[0]['x']

    all_col_data = []
    for row in rows:
        sorted_row = sorted(row, key=lambda c: c['x'])
        for c in sorted_row:
            col_idx = round((float(c['x']) - float(ref_start_x)) / col_spacing)
            col_idx = max(0, min(expected_cols - 1, col_idx))
            all_col_data.append((col_idx, float(c['x'])))

    col_indices_all = np.array([d[0] for d in all_col_data])
    col_xs_all = np.array([d[1] for d in all_col_data])
    col_fit = np.polyfit(col_indices_all, col_xs_all, 1)
    col_start_fit = col_fit[1]

    # Column positions: align to first detected column, space by median inter-circle gap
    col_positions = [col_start_fit + i * col_spacing for i in range(expected_cols)]

    print(f"Column spacing (median gap): {col_spacing:.1f}, fit start: {col_start_fit:.1f}")
    print(f"avg_radius={avg_radius:.1f}")

    # --- Interactive grid adjustment ---
    # Convert OpenCV BGR to RGB for matplotlib display
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

    print("\n*** Opening interactive grid adjustment window ***")
    print("  Arrow keys / Shift+Arrow : move grid (2 / 10 px)")
    print("  , / .  |  < / >         : rotate grid (0.1 / 0.5 deg)")
    print("  [ / ]                   : decrease / increase column width")
    print("  { / }                   : decrease / increase row height")
    print("  = / -                   : add / remove rightmost column")
    print("  + / _                   : add / remove bottom row")
    print("  R                       : reset to original")
    print("  Enter or close window   : confirm\n")

    # Auto-detect tilt from top-band reference line
    tilt_info = detect_horizon_tilt(img_cv)
    initial_angle = tilt_info['angle_deg'] if tilt_info else 0.0
    if tilt_info:
        print(f"Auto-tilt detected: {initial_angle:+.2f} deg")
    else:
        print("No tilt line detected - starting at 0 deg")

    offset_x, offset_y, angle_deg, row_positions, col_positions, row_spacing, col_spacing = \
        interactive_grid_adjust(img_rgb, row_positions, col_positions, col_spacing, col_spacing,
                                initial_angle=initial_angle)

    # --- Draw final grid on PIL image ---
    img_pil = Image.open(input_path)
    if "STA_24hr" not in os.path.basename(input_path):
        img_pil = ImageOps.exif_transpose(img_pil)
    if img_pil.mode != 'RGB':
        img_pil = img_pil.convert('RGB')
    if was_flipped:
        img_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT)

    # --- Load MIC calls from CSV if provided ---
    mic_cells = set()
    csv_metadata = {}
    gt_cells = set()
    column_labels = None
    if csv_path:
        filename = os.path.basename(input_path)
        is_qc_load = "ATCC" in filename or "NCTC" in filename
        if "Ent Panel 2_v3" in filename:
            column_labels = ENT_PANEL_2V3_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "ENT Panel 2_v4" in filename:
            column_labels = ENT_PANEL_Phase2_2V4_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "PSEU Panel" in filename:
            column_labels = PSEU_PANEL_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "STA_" in filename:
            column_labels = STA_v2_PANEL_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "ENT Supp" in filename:
            column_labels = ENT_SUPP_PANEL_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "ENT Panel 1_v2" in filename:
            column_labels = ENT_PANEL_1v2_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "Entero Panel 1" in filename or "Ent_1_Phase_2" in filename:
            column_labels = ENT_PANEL_Phase2_1_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "ACIN Supp Panel" in filename:
            column_labels = ACIN_SUPP_PANEL_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls_acin_supp(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        elif "ACIN Panel" in filename:
            column_labels = ACIN_PANEL_LABELS
            mic_cells, csv_metadata, gt_cells = load_mic_calls(
                csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
        else:
            print(f"Warning: No panel label mapping defined for this image filename")

    # --- Interactive manual MIC selection ---
    print("\n*** Opening manual MIC selection window ***")
    print("  Left-click a grid cell to add a manual MIC interpretation (pink).")
    print("  Right-click a selected cell to remove it.  Enter or close window to confirm.\n")
    manual_mic_cells, manual_gt_cells = interactive_mic_selection(
        img_rgb, row_positions, col_positions, row_spacing, col_spacing,
        offset_x, offset_y, angle_deg, mic_cells, gt_cells,
        column_labels=column_labels
    )

    img_pil = draw_grid_and_labels(
        img_pil, row_positions, col_positions, row_spacing, col_spacing,
        offset_x, offset_y, input_path, line_color, line_width, len(col_positions),
        mic_cells=mic_cells, angle_deg=angle_deg, gt_cells=gt_cells, metadata=csv_metadata,
        manual_mic_cells=manual_mic_cells, manual_gt_cells=manual_gt_cells
    )

    # Draw header with metadata from CSV
    if csv_metadata:
        header_draw = ImageDraw.Draw(img_pil)
        try:
            header_font = ImageFont.truetype("arialbd.ttf", 24)
        except Exception:
            try:
                header_font = ImageFont.truetype("arial.ttf", 24)
            except Exception:
                header_font = ImageFont.load_default()

        header_text = build_header_text(csv_metadata)
        bbox = header_draw.textbbox((0, 0), header_text, font=header_font)
        text_height = bbox[3] - bbox[1]
        bar_height = text_height + 16
        header_draw.rectangle([0, 0, img_pil.width, bar_height], fill=(0, 0, 0))
        header_draw.text((10, 8), header_text, fill=(255, 255, 255), font=header_font)
        print(f"Header drawn: {header_text}")

    # Save the result
    img_pil.save(output_path)
    print(f"\nSmart grid added successfully! Output saved to: {output_path}")
    print(f"Grid dimensions: {len(rows)} rows x {expected_cols} columns")
    if offset_x != 0 or offset_y != 0 or angle_deg != 0:
        print(f"Manual adjustment applied: x={offset_x:+.0f}, y={offset_y:+.0f}, rotation={angle_deg:+.1f}\u00b0")

    # Output brightness grid — sampled from final adjusted grid cell centers
    row_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    sample_radius = int(col_spacing / 2 * 0.5)
    print("\n" + "=" * 80)
    print(f"BRIGHTNESS GRID (0=dark, 255=bright)  sample_radius={sample_radius}px")
    print("=" * 80)
    header = "   |"
    for col in range(1, len(col_positions) + 1):
        header += f"  {col:2d}  |"
    print(header)
    print("-" * len(header))
    for row_idx, row_y in enumerate(row_positions):
        if row_idx >= len(row_labels):
            break
        row_str = f" {row_labels[row_idx]} |"
        for col_x in col_positions:
            cx = int(col_x + offset_x)
            cy = int(row_y + offset_y)
            brightness = check_brightness(gray, cx, cy, int(col_spacing / 2))
            row_str += f" {brightness:5.1f}|"
        print(row_str)
    print("=" * 80)


def detect_horizon_tilt(img_cv):
    """
    Detect image tilt from the upper content border.

    Finds the y-position of the top non-black edge separately in a left strip
    (10%-30% of image width) and a right strip (70%-90% of image width) using
    per-column median first-nonblack-row — the same fraction-based logic as
    get_content_bounds, but applied independently to each side.

    The tilt angle is arctan((y_right - y_left) / (x_right - x_left)).

    Returns a dict with keys: angle_deg, band_x1, band_x2, band_y1, band_y2,
                              line_x1, line_y1, line_x2, line_y2
    or None if the edge cannot be found in either strip.
    """
    h, w = img_cv.shape[:2]
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY) if img_cv.ndim == 3 else img_cv.copy()

    black_threshold = 20

    left_x1,  left_x2  = int(w * 0.10), int(w * 0.30)
    right_x1, right_x2 = int(w * 0.70), int(w * 0.90)

    def top_edge_y(x1, x2):
        """Median first-nonblack row across all columns in the strip."""
        strip   = gray[:, x1:x2]            # (h, strip_w)
        above   = strip > black_threshold    # (h, strip_w) bool
        has_any = above.any(axis=0)          # which columns have any non-black
        if not has_any.any():
            return None
        first_rows = np.argmax(above, axis=0)   # first non-black row per column
        return int(np.median(first_rows[has_any]))

    y_left  = top_edge_y(left_x1,  left_x2)
    y_right = top_edge_y(right_x1, right_x2)

    if y_left is None or y_right is None:
        print("Tilt detection: could not find content border in one or both strips - using 0 deg")
        return None

    x_left  = (left_x1  + left_x2)  // 2
    x_right = (right_x1 + right_x2) // 2

    angle_deg = float(np.degrees(np.arctan2(y_right - y_left, x_right - x_left)))

    print(f"Tilt detection: left top-edge y={y_left} @ x={x_left},  "
          f"right top-edge y={y_right} @ x={x_right},  angle={angle_deg:+.4f}°")

    return {
        'angle_deg': angle_deg,
        'band_x1': left_x1,              'band_x2': right_x2,
        'band_y1': min(y_left, y_right) - 5,
        'band_y2': max(y_left, y_right) + 5,
        'line_x1': x_left,  'line_y1': y_left,
        'line_x2': x_right, 'line_y2': y_right,
    }


def compute_grid(input_path, expected_rows=8, expected_cols=12, flip=False):
    """
    Run circle detection and compute grid positions.
    Returns a dict with all intermediate data needed for grid adjustment and rendering.
    Returns None if detection fails.
    If flip=True, the image is horizontally flipped before processing.
    """
    raw = np.fromfile(input_path, dtype=np.uint8)
    img_cv = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img_cv is None:
        print(f"Error: Could not load image at '{input_path}'.")
        return None

    if flip:
        img_cv = cv2.flip(img_cv, 1)
        print("Image flipped horizontally (user request)")

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    # --- Derive expected well region from calibration data (if available) ---
    well_roi = None     # (wx0, wy0, wx1, wy1) in full-image pixel coords
    if _GRID_CALIBRATION:
        _mask = np.any(img_cv > 20, axis=2)
        _h, _w = _mask.shape[:2]
        _row_c = _mask.sum(axis=1) / _w >= 0.05
        _col_c = _mask.sum(axis=0) / _h >= 0.05
        if _row_c.any():
            _cxmin = int(np.argmax(_col_c))
            _cymin = int(np.argmax(_row_c))
            _cxmax = int(_w - np.argmax(_col_c[::-1]) - 1)
            _cymax = int(_h - np.argmax(_row_c[::-1]) - 1)
            _cw = _cxmax - _cxmin
            _ch = _cymax - _cymin
            cal = _GRID_CALIBRATION
            well_roi = (
                int(_cxmin + cal['avg_left_frac']   * _cw),
                int(_cymin + cal['avg_top_frac']    * _ch),
                int(_cxmax - cal['avg_right_frac']  * _cw),
                int(_cymax - cal['avg_bottom_frac'] * _ch),
            )
            print(f"[calibration] Well ROI: {well_roi}")

    # --- Circle detection: try calibration ROI first, fall back to full image ---
    circles = None
    roi_offset_x = roi_offset_y = 0

    if well_roi is not None:
        wx0, wy0, wx1, wy1 = well_roi
        roi_circles = cv2.HoughCircles(
            blurred[wy0:wy1, wx0:wx1], cv2.HOUGH_GRADIENT, dp=1,
            minDist=50, param1=50, param2=28,
            minRadius=25, maxRadius=55
        )
        if roi_circles is not None:
            circles = roi_circles
            roi_offset_x, roi_offset_y = wx0, wy0
            print(f"[calibration] Circles detected in ROI: {len(circles[0])}")
        else:
            print("[calibration] ROI detection found nothing - falling back to full image")

    if circles is None:
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1,
            minDist=50, param1=50, param2=28,
            minRadius=25, maxRadius=55
        )

    if circles is None:
        # Last resort: if calibration is available build a synthetic grid from it
        if well_roi is not None:
            wx0, wy0, wx1, wy1 = well_roi
            col_spacing_est = (wx1 - wx0) / (expected_cols - 1)
            row_spacing_est = (wy1 - wy0) / (expected_rows - 1)
            spacing_est = (col_spacing_est + row_spacing_est) / 2
            col_positions = [wx0 + i * spacing_est for i in range(expected_cols)]
            row_positions = [wy0 + i * spacing_est for i in range(expected_rows)]
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            tilt_info = detect_horizon_tilt(img_cv)
            print("[calibration] No circles at all - using synthetic grid from calibration")
            return {
                'img_rgb':             img_rgb,
                'row_positions':       row_positions,
                'col_positions':       col_positions,
                'row_spacing':         spacing_est,
                'col_spacing':         spacing_est,
                'rows':                [],
                'gray':                gray,
                'expected_rows':       expected_rows,
                'expected_cols':       expected_cols,
                'all_detected_circles': [],
                'tilt_info':           tilt_info,
            }
        print("No circles detected!")
        return None

    circles = np.uint16(np.around(circles))
    # Shift ROI-local coordinates back to full-image space
    circle_data = [{'x': int(c[0]) + roi_offset_x,
                    'y': int(c[1]) + roi_offset_y,
                    'radius': int(c[2])} for c in circles[0, :]]
    all_detected_circles = list(circle_data)  # snapshot before filtering
    print(f"Detected {len(circle_data)} circles (before filtering)")

    circle_data.sort(key=lambda c: c['y'])
    img_height = img_cv.shape[0]
    expected_row_spacing = img_height / (expected_rows + 1)
    y_tol = expected_row_spacing * 0.4

    row_groups = []
    for circle in circle_data:
        found_group = None
        for group in row_groups:
            if abs(circle['y'] - group['avg_y']) < y_tol:
                found_group = group
                break
        if found_group is not None:
            found_group['circles'].append(circle)
            n = len(found_group['circles'])
            found_group['avg_y'] = sum(c['y'] for c in found_group['circles']) / n
        else:
            row_groups.append({'circles': [circle], 'avg_y': float(circle['y'])})

    y_groups = {int(g['avg_y']): g['circles'] for g in row_groups}
    valid_rows = []
    for y, circs in y_groups.items():
        if len(circs) >= expected_cols * 0.65:
            valid_rows.append((y, circs, len(circs)))
    valid_rows.sort(key=lambda x: x[2], reverse=True)
    valid_rows = valid_rows[:expected_rows]
    valid_rows.sort(key=lambda x: x[0])

    rows = []
    total_circles = 0
    for y, circs, count in valid_rows:
        circs.sort(key=lambda c: c['x'])
        if len(circs) > expected_cols:
            step = len(circs) / expected_cols
            selected = [circs[int(i * step)] for i in range(expected_cols)]
            rows.append(selected)
            total_circles += len(selected)
        else:
            rows.append(circs)
            total_circles += len(circs)

    print(f"Final grid: {total_circles} circles in {len(rows)} rows")
    if len(rows) == 0:
        print("No valid rows detected!")
        return None

    row_positions = [sum(c['y'] for c in row) / len(row) for row in rows]
    all_circles = [c for row in rows for c in row]
    avg_radius = sum(c['radius'] for c in all_circles) / len(all_circles)

    row_indices = np.arange(len(row_positions))
    row_fit = np.polyfit(row_indices, row_positions, 1)
    row_start_fit = row_fit[1]
    # row_spacing_fit set after col_spacing is computed so cells are always square

    all_col_gaps = []
    for row in rows:
        sorted_row = sorted(row, key=lambda c: c['x'])
        for i in range(len(sorted_row) - 1):
            gap = sorted_row[i + 1]['x'] - sorted_row[i]['x']
            if avg_radius * 1.2 < gap < avg_radius * 4:
                all_col_gaps.append(gap)
    col_spacing = float(np.median(all_col_gaps))

    # Check for sparse first column and remove stray circles before fitting
    longest_row = max(rows, key=len)
    longest_sorted = sorted(longest_row, key=lambda c: c['x'])
    ref_start_x = longest_sorted[0]['x']
    col0_circles = []  # (row_idx, circle)
    for row_idx, row in enumerate(rows):
        for c in row:
            col_idx = round((float(c['x']) - float(ref_start_x)) / col_spacing)
            if col_idx <= 0:
                col0_circles.append((row_idx, c))
    if 0 < len(col0_circles) < 5:
        col0_max_x = float(ref_start_x) + col_spacing / 2
        for row_idx, c in col0_circles:
            rows[row_idx] = [ci for ci in rows[row_idx] if ci is not c]
        rows = [r for r in rows if len(r) > 0]
        all_detected_circles = [c for c in all_detected_circles
                                if float(c['x']) >= col0_max_x]
        # Recompute col_spacing from cleaned rows
        all_col_gaps = []
        for row in rows:
            sorted_row = sorted(row, key=lambda c: c['x'])
            for i in range(len(sorted_row) - 1):
                gap = sorted_row[i + 1]['x'] - sorted_row[i]['x']
                if avg_radius * 1.2 < gap < avg_radius * 4:
                    all_col_gaps.append(gap)
        col_spacing = float(np.median(all_col_gaps))

    # Column positions: assign column indices to circles, then fit
    longest_row = max(rows, key=len)
    longest_sorted = sorted(longest_row, key=lambda c: c['x'])
    ref_start_x = longest_sorted[0]['x']
    all_col_data = []
    for row in rows:
        sorted_row = sorted(row, key=lambda c: c['x'])
        for c in sorted_row:
            col_idx = round((float(c['x']) - float(ref_start_x)) / col_spacing)
            col_idx = max(0, min(expected_cols - 1, col_idx))
            all_col_data.append((col_idx, float(c['x'])))

    col_indices_all = np.array([d[0] for d in all_col_data])
    col_xs_all = np.array([d[1] for d in all_col_data])
    col_fit = np.polyfit(col_indices_all, col_xs_all, 1)
    col_start_fit = col_fit[1]
    col_positions = [col_start_fit + i * col_spacing for i in range(expected_cols)]

    # Enforce square cells: use col_spacing for row spacing and recompute row positions
    row_spacing_fit = col_spacing
    row_positions = [row_start_fit + i * col_spacing for i in range(expected_rows)]

    # --- Anchor grid to calibration ROI ---
    # Spacing comes from circle detection (accurate); start position is re-derived
    # from the ROI center so the full grid stays within the calibration bounds.
    if well_roi is not None:
        wx0, wy0, wx1, wy1 = well_roi
        grid_width  = (expected_cols - 1) * col_spacing
        grid_height = (expected_rows - 1) * col_spacing
        roi_cx = (wx0 + wx1) / 2
        roi_cy = (wy0 + wy1) / 2
        col_start_cal = roi_cx - grid_width  / 2
        row_start_cal = roi_cy - grid_height / 2
        col_positions = [col_start_cal + i * col_spacing for i in range(expected_cols)]
        row_positions = [row_start_cal + i * col_spacing for i in range(expected_rows)]
        print(f"[calibration] Grid anchored to ROI centre: "
              f"col_start={col_start_cal:.0f}  row_start={row_start_cal:.0f}")

    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

    # Detect tilt from top-band horizontal reference line
    tilt_info = detect_horizon_tilt(img_cv)

    return {
        'img_rgb': img_rgb,
        'row_positions': row_positions,
        'col_positions': col_positions,
        'row_spacing': row_spacing_fit,
        'col_spacing': col_spacing,
        'rows': rows,
        'gray': gray,
        'expected_rows': expected_rows,
        'expected_cols': expected_cols,
        'all_detected_circles': all_detected_circles,
        'tilt_info': tilt_info,
        'well_roi': well_roi,
    }


def snap_grid_to_circles(row_positions, col_positions, row_spacing, col_spacing,
                         circles, angle_deg=0.0):
    """
    Compute (offset_x, offset_y) that best aligns the grid over the detected well circles.

    For each detected circle, un-rotate its centre into grid space, find the nearest
    grid cell, and record the delta.  The median delta across all inlier circles gives
    a robust shift that snaps the grid onto the actual wells.

    Returns (offset_x, offset_y) in image pixels.
    """
    if not circles or not row_positions or not col_positions:
        return 0.0, 0.0

    angle_rad = np.radians(angle_deg)
    cos_a = np.cos(-angle_rad)
    sin_a = np.sin(-angle_rad)
    grid_cx = (col_positions[0] + col_positions[-1]) / 2.0
    grid_cy = (row_positions[0] + row_positions[-1]) / 2.0
    # Accept deltas up to 60 % of one cell — beyond that the circle likely belongs
    # to a different cell than the one snap-logic would assign.
    threshold = min(row_spacing, col_spacing) * 0.6

    deltas_x, deltas_y = [], []
    for c in circles:
        cx, cy = float(c['x']), float(c['y'])
        # Rotate circle centre into (unrotated) grid coordinate space
        if abs(angle_deg) > 1e-3:
            dx_r = cx - grid_cx
            dy_r = cy - grid_cy
            cx = cos_a * dx_r - sin_a * dy_r + grid_cx
            cy = sin_a * dx_r + cos_a * dy_r + grid_cy
        # Nearest grid cell
        col_i = int(round((cx - col_positions[0]) / col_spacing))
        row_i = int(round((cy - row_positions[0]) / row_spacing))
        col_i = max(0, min(len(col_positions) - 1, col_i))
        row_i = max(0, min(len(row_positions) - 1, row_i))
        dx = cx - col_positions[col_i]
        dy = cy - row_positions[row_i]
        if abs(dx) <= threshold and abs(dy) <= threshold:
            deltas_x.append(dx)
            deltas_y.append(dy)

    if not deltas_x:
        return 0.0, 0.0

    snap_x = float(np.median(deltas_x))
    snap_y = float(np.median(deltas_y))
    print(f"[snap] {len(deltas_x)}/{len(circles)} circles used  "
          f"ox={snap_x:+.1f}  oy={snap_y:+.1f}")
    return snap_x, snap_y


def compute_highest_mic_cells(column_labels):
    """Return the set of (row_idx, col_idx) that represent the highest MIC for each antibiotic."""
    if not column_labels:
        return set()
    highest = set()
    seen = set()
    for col_idx, labels in column_labels.items():
        for row_idx, label_text in enumerate(labels):
            if not label_text or label_text.strip() in ('GC', 'NC', ''):
                continue
            normalized = normalize_mic_value(label_text.strip())
            m = re.match(r'^(.+?)\s+[<>=]*(\d+\.?\d*)$', normalized)
            if m:
                ab = m.group(1).strip()
                if ab not in seen:
                    seen.add(ab)
                    cell = find_highest_mic_cell(ab, column_labels)
                    if cell:
                        highest.add(cell)
    return highest


def load_mic_data(csv_path, input_path):
    """
    Load MIC cells, GT cells, column labels, and CSV metadata for the given image.
    Returns (mic_cells, gt_cells, column_labels, csv_metadata).
    """
    mic_cells = set()
    gt_cells = set()
    column_labels = None
    csv_metadata = {}
    if not csv_path:
        return mic_cells, gt_cells, column_labels, csv_metadata
    filename = os.path.basename(input_path)
    is_qc_load = "ATCC" in filename or "NCTC" in filename
    if "Ent Panel 2_v3" in filename:
        column_labels = ENT_PANEL_2V3_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "ENT Panel 2_v4" in filename:
        column_labels = ENT_PANEL_Phase2_2V4_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "PSEU Panel" in filename:
        column_labels = PSEU_PANEL_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "STA_" in filename:
        column_labels = STA_v2_PANEL_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "ENT Supp" in filename:
        column_labels = ENT_SUPP_PANEL_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "ENT Panel 1_v2" in filename:
        column_labels = ENT_PANEL_1v2_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "Entero Panel 1" in filename or "Ent_1_Phase_2" in filename:
        column_labels = ENT_PANEL_Phase2_1_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "ACIN Supp Panel" in filename:
        column_labels = ACIN_SUPP_PANEL_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls_acin_supp(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    elif "ACIN Panel" in filename:
        column_labels = ACIN_PANEL_LABELS
        mic_cells, csv_metadata, gt_cells = load_mic_calls(
            csv_path, input_path, column_labels, skip_testgrp_filter=is_qc_load)
    else:
        print(f"Warning: No panel label mapping defined for: {filename}")
    return mic_cells, gt_cells, column_labels, csv_metadata


def render_final(input_path, output_path, grid_data, offset_x, offset_y, angle_deg,
                 line_color=(0, 0, 255), line_width=2, csv_path=None, was_flipped=False,
                 manual_mic_cells=None, manual_gt_cells=None, override_metadata=None,
                 qc_results=None, sheet_issues=None, issues_out=None):
    """
    Render the final gridded image given computed grid data and user adjustments.
    Returns (img_pil, csv_metadata) — img_pil is also saved to output_path.
    qc_results (from analyze_mic_brightness_qc, may be {}) adds the issue corner
    markers; None leaves the plate unannotated. sheet_issues: [{'drug', 'value'}]
    worksheet items to mark (see annotate_qc_issues). issues_out: a set that
    receives the issue numbers marked, for the composite's legend.
    """
    row_positions = grid_data['row_positions']
    col_positions = grid_data['col_positions']
    row_spacing_fit = grid_data['row_spacing']
    col_spacing = grid_data['col_spacing']
    rows = grid_data['rows']
    gray = grid_data['gray']
    expected_cols = grid_data['expected_cols']

    img_pil = Image.open(input_path)
    if "STA_24hr" not in os.path.basename(input_path):
        img_pil = ImageOps.exif_transpose(img_pil)
    if img_pil.mode != 'RGB':
        img_pil = img_pil.convert('RGB')
    if was_flipped:
        img_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT)

    mic_cells, gt_cells, column_labels, csv_metadata = load_mic_data(csv_path, input_path)
    if override_metadata is not None:
        csv_metadata = override_metadata

    # Inject the isolate number from the file name into metadata for header display
    if csv_metadata is not None:
        isolate_m = re.search(r'Isolate\s+(\d+)', os.path.basename(input_path), re.IGNORECASE)
        if isolate_m:
            csv_metadata['ISOLATE#'] = isolate_m.group(1)

    img_pil = draw_grid_and_labels(
        img_pil, row_positions, col_positions, row_spacing_fit, col_spacing,
        offset_x, offset_y, input_path, line_color, line_width, expected_cols,
        mic_cells=mic_cells, angle_deg=angle_deg, gt_cells=gt_cells, metadata=csv_metadata,
        manual_mic_cells=manual_mic_cells, manual_gt_cells=manual_gt_cells
    )

    if csv_metadata:
        header_draw = ImageDraw.Draw(img_pil)
        try:
            header_font = ImageFont.truetype("arialbd.ttf", 24)
        except Exception:
            try:
                header_font = ImageFont.truetype("arial.ttf", 24)
            except Exception:
                header_font = ImageFont.load_default()
        header_text = build_header_text(csv_metadata)
        bbox = header_draw.textbbox((0, 0), header_text, font=header_font)
        text_height = bbox[3] - bbox[1]
        bar_height = text_height + 16
        header_draw.rectangle([0, 0, img_pil.width, bar_height], fill=(0, 0, 0))
        header_draw.text((10, 8), header_text, fill=(255, 255, 255), font=header_font)

    if qc_results is not None or sheet_issues:
        try:
            geometry = grid_points(img_pil, row_positions, col_positions, col_spacing,
                                   offset_x, offset_y, angle_deg)
            found = annotate_qc_issues(img_pil, geometry, qc_results or {}, sheet_issues,
                                       column_labels)
            if issues_out is not None:
                issues_out.update(found)
        except Exception as e:
            print(f"  ! Could not draw QC issue markers: {e}")

    img_pil.save(output_path)
    print(f"\nSmart grid added successfully! Output saved to: {output_path}")

    # Output brightness grid — sampled from final adjusted grid cell centers
    row_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    sample_radius = int(col_spacing / 2 * 0.3)
    _ = row_labels  # used below
    print("\n" + "=" * 80)
    print(f"BRIGHTNESS GRID (0=dark, 255=bright)  sample_radius={sample_radius}px")
    print("=" * 80)
    header = "   |"
    for col in range(1, len(col_positions) + 1):
        header += f"  {col:2d}  |"
    print(header)
    print("-" * len(header))
    for row_idx, row_y in enumerate(row_positions):
        if row_idx >= len(row_labels):
            break
        row_str = f" {row_labels[row_idx]} |"
        for col_x in col_positions:
            cx = int(col_x + offset_x)
            cy = int(row_y + offset_y)
            brightness = check_brightness(gray, cx, cy, int(col_spacing / 2))
            row_str += f" {brightness:5.1f}|"
        print(row_str)
    print("=" * 80)

    return img_pil, csv_metadata


if __name__ == "__main__":
    input_image = "input.jpg"
    output_image = "output_smart_grid.jpg"
    detect_and_grid_circles(input_image, output_image)
