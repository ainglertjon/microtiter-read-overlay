import csv
import os
import re
import shutil
import tempfile
import threading
import numpy as np
import tkinter as tk
import tkinter.scrolledtext as scrolledtext
from tkinter import filedialog, messagebox
from tkinterdnd2 import TkinterDnD, DND_FILES
from PIL import Image, ImageTk, ImageOps

import panels

try:
    from add_smart_grid import (compute_grid, render_final, rotate_point,
                                 detect_flip_by_brightness,
                                 load_csv_df, get_csv_match,
                                 load_mic_data, compute_highest_mic_cells,
                                 draw_grid_and_labels, snap_grid_to_circles,
                                 reformat_mic_csv, analyze_mic_brightness_qc,
                                 mic_call_text, draw_issue_legend)
except panels.PanelError as e:
    # Started by double-click there is no console to show the reason
    _root = tk.Tk()
    _root.withdraw()
    messagebox.showerror("Panel file problem", f"{e}\n\nFix the file in the 'panels' folder, then start again.")
    raise SystemExit(1)
import worksheet_reader
import worksheet_review

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
# Purity-plate photo names: "Run010 Isolate 114 - PP.JPG", "ATCC 25922 - PP - ACB.JPG",
# "...-0004-1-PP.jpg", "... - PP (2).JPG"
_PP_NAME_RE = re.compile(r'(?:^|[\s_-])PP(?:[\s_.(-]|$)', re.IGNORECASE)


# ---------------------------------------------------------------------------
# Module-level helper: build the output filename
# Format: SPECID_Run###_Pos###[-###]_PanelName.jpg
# Strips a leading study-code prefix (e.g. "ABC-01 " or "12-XYZ-01_") from the panel name.
# ---------------------------------------------------------------------------
def _safe(s):
    return re.sub(r'[\/:*?"<>|]', '_', str(s))


def build_output_fname(specid, run_num, positions, panel_name, specids=None, isolate=None):
    positions = sorted(positions)
    if len(positions) == 1:
        pos_str = f"Pos{positions[0]:03d}"
    else:
        pos_str = f"Pos{positions[0]:03d}-{positions[-1]:03d}"
    # Strip a leading study-code prefix: "<code>_PanelName" or "<code> PanelName"
    clean_panel = worksheet_reader.strip_study_code(panel_name)
    if not clean_panel:
        clean_panel = panel_name
    # Use all unique SPECIDs when multiple are present (e.g. ACIN Supp multi-MEM images)
    if specids:
        seen = set()
        unique = [s for s in specids if not (s in seen or seen.add(s))]
        specid_str = "_".join(_safe(s) for s in unique)
    else:
        specid_str = _safe(specid)
    iso_part = f"_Isolate{isolate}" if isolate is not None else ""
    name = f"{specid_str}{iso_part}_Run{run_num:03d}_{pos_str}_{_safe(clean_panel)}.jpg"
    return name.lstrip("_")     # de-identified sheets have no SPECID


def build_output_fname_from_metadata(csv_metadata, isolate=None):
    """
    Build the output filename directly from the csv_metadata dict returned by
    load_mic_calls / load_mic_calls_acin_supp.

    Handles ACIN Supp panels (SPECID_LIST present) with multiple unique SPECIDs.
    `isolate` is passed through so the single-image/file-mode pathway produces
    the same "..._Isolate###_..." naming as the folder/batch pathway.
    """
    run_num = int(csv_metadata.get('RUNNUMBER', 0))
    panel_name = csv_metadata.get('PANELNAME', 'Panel')
    run_pos = csv_metadata.get('RUNPOSITION', '0')

    # Parse positions — stored as "16" or "16-18"
    pos_parts = [int(p) for p in str(run_pos).split('-') if p.strip().isdigit()]
    positions = pos_parts if pos_parts else [0]

    if 'SPECID_LIST' in csv_metadata:
        # ACIN Supp: extract unique SPECIDs in order
        seen = set()
        unique_specids = [
            s for _, s in csv_metadata['SPECID_LIST']
            if not (s in seen or seen.add(s))
        ]
    else:
        unique_specids = [csv_metadata.get('SPECID', '')]

    return build_output_fname(
        unique_specids[0],
        run_num,
        positions,
        panel_name,
        specids=unique_specids,
        isolate=isolate,
    )


# ---------------------------------------------------------------------------
# Module-level helper: stitch 1-4 rendered images into one composite PIL Image
# ---------------------------------------------------------------------------
def _fit(img, w, h, bg=(0, 0, 0)):
    """img scaled to fit w x h without distortion, centred on a padded canvas."""
    img = img.convert("RGB")
    s = min(w / img.width, h / img.height)
    img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (w, h), bg)
    out.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return out


def make_composite(rendered_paths):
    images = [ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in rendered_paths]
    # Plate overlays are landscape; purity photos are often portrait. Turn a portrait
    # photo 90 degrees so it fills a landscape slot instead of being squeezed into it.
    if images and images[0].width > images[0].height:
        images = [im.rotate(90, expand=True) if im.height > im.width else im for im in images]
    n = len(images)
    if n == 1:
        return images[0].copy()
    elif n == 2:
        h = max(img.height for img in images)
        resized = [img.resize((int(img.width * h / img.height), h), Image.LANCZOS)
                   for img in images]
        out = Image.new("RGB", (sum(i.width for i in resized), h), (255, 255, 255))
        x = 0
        for img in resized:
            out.paste(img, (x, 0)); x += img.width
        return out
    elif n == 3:
        top_h = max(images[0].height, images[1].height)
        top_imgs = [img.resize((int(img.width * top_h / img.height), top_h), Image.LANCZOS)
                    for img in images[:2]]
        top_w = sum(i.width for i in top_imgs)
        bot = images[2].resize((int(images[2].width * top_h / images[2].height), top_h),
                               Image.LANCZOS)
        total_w = max(top_w, bot.width)
        out = Image.new("RGB", (total_w, top_h * 2), (255, 255, 255))
        x = 0
        for img in top_imgs:
            out.paste(img, (x, 0)); x += img.width
        out.paste(bot, ((total_w - bot.width) // 2, top_h))
        return out
    else:
        import math
        ref_w, ref_h = images[0].width, images[0].height
        resized = [img if img.size == (ref_w, ref_h) else _fit(img, ref_w, ref_h) for img in images]
        n_rows = math.ceil(n / 2)
        out = Image.new("RGB", (ref_w * 2, ref_h * n_rows), (255, 255, 255))
        for i, img in enumerate(resized):
            out.paste(img, ((i % 2) * ref_w, (i // 2) * ref_h))
        return out


# ---------------------------------------------------------------------------
# FlipPreviewWindow
# ---------------------------------------------------------------------------
class FlipPreviewWindow(tk.Toplevel):
    """Shows the image; Tab flips horizontally, Enter confirms."""

    def __init__(self, master, image_path, callback, title_prefix="",
                 initial_flipped=False, brightness_data=None):
        super().__init__(master)
        title_text = "Flip Check"
        if title_prefix:
            title_text = f"{title_prefix} — {title_text}"
        title_text += "  —  Tab: flip | Enter: confirm"
        self.title(title_text)
        self.protocol("WM_DELETE_WINDOW", self._confirm)

        self.callback = callback
        self.flipped = initial_flipped
        self.brightness_data = brightness_data

        self.pil_img = Image.open(image_path)
        self.pil_img = ImageOps.exif_transpose(self.pil_img)
        if self.pil_img.mode != 'RGB':
            self.pil_img = self.pil_img.convert('RGB')
        orig_w, orig_h = self.pil_img.size

        max_w = min(1400, self.winfo_screenwidth() - 80)
        max_h = min(900, self.winfo_screenheight() - 160)
        self.scale = min(max_w / orig_w, max_h / orig_h, 1.0)
        self.disp_w = int(orig_w * self.scale)
        self.disp_h = int(orig_h * self.scale)

        self.canvas = tk.Canvas(self, width=self.disp_w, height=self.disp_h,
                                bg="black", highlightthickness=0)
        self.canvas.pack()

        self.status_var = tk.StringVar()
        tk.Label(self, textvariable=self.status_var, font=("Consolas", 11),
                 anchor="w").pack(fill="x", padx=8, pady=(2, 0))

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="Flip (Tab)", command=self._flip).pack(side="left", padx=4)
        tk.Button(btn_frame, text="Confirm (Enter)", font=("Arial", 11, "bold"),
                  bg="#4CAF50", fg="white", command=self._confirm).pack(side="left", padx=4)

        self.bind("<Key>", self._on_key)
        self.focus_set()
        self.grab_set()
        self._update_display()

    def _get_display_img(self):
        img = self.pil_img
        if self.flipped:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return img.resize((self.disp_w, self.disp_h), Image.LANCZOS)

    def _update_display(self):
        disp = self._get_display_img()
        self._tk_img = ImageTk.PhotoImage(disp)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk_img)
        self._draw_regions()
        state = "FLIPPED" if self.flipped else "Original"
        brightness_note = ""
        if self.brightness_data:
            l = self.brightness_data['left_avg']
            r = self.brightness_data['right_avg']
            auto = "FLIP" if l > r else "no flip"
            brightness_note = f"  |  Auto: L={l:.0f}  R={r:.0f}  → {auto}"
        self.status_var.set(f"  {state}{brightness_note}   |   Tab: flip   Enter: confirm")

    def _draw_regions(self):
        if not self.brightness_data or 'regions' not in self.brightness_data:
            return
        y1f, y2f, lx1f, lx2f, rx1f, rx2f = self.brightness_data['regions']
        dw, dh = self.disp_w, self.disp_h
        if not self.flipped:
            l_x1 = int(lx1f * dw); l_x2 = int(lx2f * dw)
            r_x1 = int(rx1f * dw); r_x2 = int(rx2f * dw)
        else:
            l_x1 = int((1 - lx2f) * dw); l_x2 = int((1 - lx1f) * dw)
            r_x1 = int((1 - rx2f) * dw); r_x2 = int((1 - rx1f) * dw)
        y1 = int(y1f * dh); y2 = int(y2f * dh)
        l = self.brightness_data['left_avg']
        r = self.brightness_data['right_avg']
        l_color = "#00dd00" if l >= r else "#dd0000"
        r_color = "#00dd00" if r >= l else "#dd0000"
        self.canvas.create_rectangle(l_x1, y1, l_x2, y2, outline=l_color, width=3, tags="regions")
        self.canvas.create_rectangle(r_x1, y1, r_x2, y2, outline=r_color, width=3, tags="regions")
        font_spec = ("Consolas", 9, "bold")
        self.canvas.create_text((l_x1 + l_x2) // 2, (y1 + y2) // 2,
                                text=f"L\n{l:.0f}", fill=l_color, font=font_spec, tags="regions")
        self.canvas.create_text((r_x1 + r_x2) // 2, (y1 + y2) // 2,
                                text=f"R\n{r:.0f}", fill=r_color, font=font_spec, tags="regions")

    def _flip(self):
        self.flipped = not self.flipped
        self._update_display()

    def _on_key(self, event):
        if event.keysym == "Tab":
            self._flip(); return "break"
        elif event.keysym == "Return":
            self._confirm()

    def _confirm(self):
        result = self.flipped
        self.grab_release()
        self.destroy()
        self.callback(result)


# ---------------------------------------------------------------------------
# GridAdjustWindow
# ---------------------------------------------------------------------------
class GridAdjustWindow(tk.Toplevel):
    """Canvas-based grid overlay with keyboard nudge/rotate controls."""

    def __init__(self, master, img_rgb, row_positions, col_positions,
                 row_spacing, col_spacing, callback, detected_circles=None,
                 title_prefix="", tilt_info=None, well_roi=None,
                 initial_ox=0.0, initial_oy=0.0):
        super().__init__(master)
        title_text = "Adjust Grid"
        if title_prefix:
            title_text = f"{title_prefix} — {title_text}"
        title_text += (
            "  —  Arrows: move | ,/.: rotate | [/]: col w | {/}: row h"
            " | =/- col | +/_ row | R: reset | Enter: confirm"
        )
        self.title(title_text)
        self.protocol("WM_DELETE_WINDOW", self._confirm)

        self.callback = callback
        self.row_positions = list(row_positions)
        self.col_positions = list(col_positions)
        self.row_spacing = float(row_spacing)
        self.col_spacing = float(col_spacing)
        # Originals for reset
        self._orig_row_positions = list(row_positions)
        self._orig_col_positions = list(col_positions)
        self._orig_row_spacing = float(row_spacing)
        self._orig_col_spacing = float(col_spacing)
        self.detected_circles = detected_circles or []
        self.show_circles = True
        self.tilt_info = tilt_info
        self._auto_angle = float(tilt_info['angle_deg']) if tilt_info else 0.0
        self.well_roi = well_roi  # (wx0, wy0, wx1, wy1) or None
        self._initial_ox = float(initial_ox)
        self._initial_oy = float(initial_oy)
        self.ox = self._initial_ox
        self.oy = self._initial_oy
        self.angle = self._auto_angle

        self.full_img = Image.fromarray(img_rgb)
        orig_w, orig_h = self.full_img.size
        max_w = min(1400, self.winfo_screenwidth() - 80)
        max_h = min(900, self.winfo_screenheight() - 160)
        self.scale = min(max_w / orig_w, max_h / orig_h, 1.0)
        self.disp_w = int(orig_w * self.scale)
        self.disp_h = int(orig_h * self.scale)

        self.canvas = tk.Canvas(self, width=self.disp_w, height=self.disp_h,
                                bg="black", highlightthickness=0)
        self.canvas.pack()

        self.status_var = tk.StringVar()
        tk.Label(self, textvariable=self.status_var, font=("Consolas", 11),
                 anchor="w").pack(fill="x", padx=8, pady=(2, 0))

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="Reset (R)", command=self._reset).pack(side="left", padx=4)
        tk.Button(btn_frame, text="Toggle Circles (C)",
                  command=self._toggle_circles).pack(side="left", padx=4)
        tk.Button(btn_frame, text="Confirm (Enter)", font=("Arial", 11, "bold"),
                  bg="#4CAF50", fg="white", command=self._confirm).pack(side="left", padx=4)

        disp_img = self.full_img.resize((self.disp_w, self.disp_h), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(disp_img)
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk_img)

        # Draw detected content border (non-black area) as a static cyan rectangle
        _arr = img_rgb
        _mask = np.any(_arr > 20, axis=2)
        _h_cb, _w_cb = _mask.shape[:2]
        _row_any = _mask.sum(axis=1) / _w_cb >= 0.05
        _col_any = _mask.sum(axis=0) / _h_cb >= 0.05
        if _row_any.any():
            s = self.scale
            _xmin = int(np.argmax(_col_any)) * s
            _ymin = int(np.argmax(_row_any)) * s
            _xmax = int(len(_col_any) - np.argmax(_col_any[::-1]) - 1) * s
            _ymax = int(len(_row_any) - np.argmax(_row_any[::-1]) - 1) * s
            self.canvas.create_rectangle(
                _xmin, _ymin, _xmax, _ymax,
                outline="cyan", width=2, dash=(10, 5), tags="content_border"
            )
            self.canvas.create_text(
                _xmin + 4, _ymin + 4, anchor="nw",
                text=f"content border  ({int(_xmin/s)},{int(_ymin/s)})→({int(_xmax/s)},{int(_ymax/s)})",
                fill="cyan", font=("Consolas", 8), tags="content_border"
            )

        self.bind("<Key>", self._on_key)
        self.focus_set()
        self.grab_set()
        self._draw_circles()
        self._draw_grid()

    def _draw_circles(self):
        self.canvas.delete("circles")
        if not self.show_circles or not self.detected_circles:
            return
        s = self.scale
        for c in self.detected_circles:
            cx = int(c['x']) * s; cy = int(c['y']) * s; r = int(c['radius']) * s
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                    outline="#00ff00", width=1, tags="circles")

    def _toggle_circles(self):
        self.show_circles = not self.show_circles
        self._draw_circles()

    def _draw_grid(self):
        self.canvas.delete("grid")
        s = self.scale
        ox, oy = self.ox, self.oy
        angle_rad = np.radians(self.angle)
        row_pos = self.row_positions; col_pos = self.col_positions
        half_row = self.row_spacing / 2; half_col = self.col_spacing / 2

        row_ys = [row_pos[0] - half_row]
        for i in range(len(row_pos) - 1):
            row_ys.append((row_pos[i] + row_pos[i + 1]) / 2)
        row_ys.append(row_pos[-1] + half_row)

        col_xs = [col_pos[0] - half_col]
        for i in range(len(col_pos) - 1):
            col_xs.append((col_pos[i] + col_pos[i + 1]) / 2)
        col_xs.append(col_pos[-1] + half_col)

        cx = (col_xs[0] + col_xs[-1]) / 2 + ox
        cy = (row_ys[0] + row_ys[-1]) / 2 + oy

        def rot(x, y):
            rx, ry = rotate_point(x, y, cx, cy, angle_rad)
            return rx * s, ry * s

        for ry in row_ys:
            x1, y1 = rot(col_xs[0] + ox, ry + oy)
            x2, y2 = rot(col_xs[-1] + ox, ry + oy)
            self.canvas.create_line(x1, y1, x2, y2, fill="red", width=1, tags="grid")
        for cx_val in col_xs:
            x1, y1 = rot(cx_val + ox, row_ys[0] + oy)
            x2, y2 = rot(cx_val + ox, row_ys[-1] + oy)
            self.canvas.create_line(x1, y1, x2, y2, fill="red", width=1, tags="grid")

        # Brightness sampling box at each well centre: the exact square the QC
        # averages (mean and 99th percentile; compute_well_stats_grid), axis-aligned.
        half_px = int(int(self.col_spacing / 2) * 0.5)
        for row_y in self.row_positions:
            for col_x in self.col_positions:
                sx, sy = rot(col_x + ox, row_y + oy)
                self.canvas.create_rectangle(
                    sx - half_px * s, sy - half_px * s, sx + half_px * s, sy + half_px * s,
                    outline="yellow", width=2, tags="grid"
                )
        self.canvas.create_text(
            8, self.disp_h - 8, anchor="sw", fill="yellow", font=("Arial", 10, "bold"),
            text=f"Yellow squares: brightness sampling area ({2 * half_px}x{2 * half_px} px, "
                 f"mean + 99th percentile vs GC/NC). Keep each square inside its well.",
            tags="grid")

        # Draw calibration well ROI (lime dashed rectangle)
        if self.well_roi:
            wx0, wy0, wx1, wy1 = self.well_roi
            self.canvas.create_rectangle(
                wx0 * s, wy0 * s, wx1 * s, wy1 * s,
                outline="#00ff88", width=2, dash=(8, 4), tags="grid"
            )
            self.canvas.create_text(
                wx0 * s + 4, wy0 * s + 4, anchor="nw",
                text="calibration ROI", fill="#00ff88",
                font=("Consolas", 8), tags="grid"
            )

        # Draw tilt detection band and detected line (image-space coordinates, just scaled)
        if self.tilt_info:
            ti = self.tilt_info
            bx1, bx2 = ti['band_x1'] * s, ti['band_x2'] * s
            by1, by2 = ti['band_y1'] * s, ti['band_y2'] * s
            # Band rectangle (cyan dashed outline)
            self.canvas.create_rectangle(bx1, by1, bx2, by2,
                                         outline="cyan", width=1, dash=(6, 4), tags="grid")
            # Detected reference line (cyan)
            self.canvas.create_line(ti['line_x1'] * s, ti['line_y1'] * s,
                                    ti['line_x2'] * s, ti['line_y2'] * s,
                                    fill="cyan", width=2, tags="grid")
            # Label
            self.canvas.create_text(bx1 + 4, by1 - 2, anchor="sw",
                                    text=f"auto-tilt {self._auto_angle:+.4f}\u00b0",
                                    fill="cyan", font=("Consolas", 9), tags="grid")

        sample_px = 2 * int(int(self.col_spacing / 2) * 0.5)
        tilt_str = (f"auto-tilt={self._auto_angle:+.4f}\u00b0"
                    if self.tilt_info else "no tilt detected")
        self.status_var.set(
            f"  x={ox:+.0f}  y={oy:+.0f}  rot={self.angle:+.1f}\u00b0  {tilt_str}  |  "
            f"rows={len(self.row_positions)}  cols={len(self.col_positions)}  "
            f"row h={self.row_spacing:.0f}  col w={self.col_spacing:.0f}  "
            f"sample box={sample_px}px  |  "
            f"Arrows: move (Shift=10px)   ,/.: rotate   [/]: col w   {{/}}: row h   "
            f"=/- col   +/_ row"
        )

    def _on_key(self, event):
        k = event.keysym
        shift = (event.state & 0x0001) != 0
        step = 10 if shift else 2
        if k == "Return":       self._confirm()
        elif k == "r":          self._reset()
        elif k == "c":          self._toggle_circles()
        elif k == "Right":      self.ox += step;  self._draw_grid()
        elif k == "Left":       self.ox -= step;  self._draw_grid()
        elif k == "Down":       self.oy += step;  self._draw_grid()
        elif k == "Up":         self.oy -= step;  self._draw_grid()
        elif k == "comma":      self.angle -= 0.5 if shift else 0.1; self._draw_grid()
        elif k == "period":     self.angle += 0.5 if shift else 0.1; self._draw_grid()
        # Column width:  [  /  ]
        elif k == "bracketleft":
            self.col_spacing = max(10, self.col_spacing - 2)
            start = self.col_positions[0]
            self.col_positions = [start + i * self.col_spacing for i in range(len(self.col_positions))]
            self._draw_grid()
        elif k == "bracketright":
            self.col_spacing += 2
            start = self.col_positions[0]
            self.col_positions = [start + i * self.col_spacing for i in range(len(self.col_positions))]
            self._draw_grid()
        # Row height:  {  /  }  (Shift+[ / Shift+])
        elif k == "braceleft":
            self.row_spacing = max(10, self.row_spacing - 2)
            start = self.row_positions[0]
            self.row_positions = [start + i * self.row_spacing for i in range(len(self.row_positions))]
            self._draw_grid()
        elif k == "braceright":
            self.row_spacing += 2
            start = self.row_positions[0]
            self.row_positions = [start + i * self.row_spacing for i in range(len(self.row_positions))]
            self._draw_grid()
        # Add / remove column:  =  /  -
        elif k == "equal":
            self.col_positions.append(self.col_positions[-1] + self.col_spacing)
            self._draw_grid()
        elif k == "minus":
            if len(self.col_positions) > 1:
                self.col_positions.pop()
                self._draw_grid()
        # Add / remove row:  +  /  _  (Shift+= / Shift+-)
        elif k == "plus":
            self.row_positions.append(self.row_positions[-1] + self.row_spacing)
            self._draw_grid()
        elif k == "underscore":
            if len(self.row_positions) > 1:
                self.row_positions.pop()
                self._draw_grid()

    def _reset(self):
        self.ox = self._initial_ox
        self.oy = self._initial_oy
        self.angle = self._auto_angle
        self.row_positions = list(self._orig_row_positions)
        self.col_positions = list(self._orig_col_positions)
        self.row_spacing = self._orig_row_spacing
        self.col_spacing = self._orig_col_spacing
        self._draw_grid()

    def _confirm(self):
        self.grab_release()
        self.destroy()
        self.callback((self.ox, self.oy, self.angle,
                       self.row_positions, self.col_positions,
                       self.row_spacing, self.col_spacing))


# ---------------------------------------------------------------------------
# MICSelectionWindow
# ---------------------------------------------------------------------------
class MICSelectionWindow(tk.Toplevel):
    """Canvas showing image + grid overlay; left-click adds manual MIC, right-click removes."""

    def __init__(self, master, img_rgb, row_positions, col_positions,
                 row_spacing, col_spacing, offset_x, offset_y, angle_deg,
                 mic_cells, gt_cells, highest_mic_cells,
                 callback, title_prefix="", input_path=""):
        super().__init__(master)
        title_text = "Manual MIC Selection"
        if title_prefix:
            title_text = f"{title_prefix} — {title_text}"
        title_text += "  —  Click: MIC circle  |  Shift+click: GT line  |  Right-click: remove  |  Enter: confirm"
        self.title(title_text)
        self.protocol("WM_DELETE_WINDOW", self._confirm)

        self.callback = callback
        self.row_positions = list(row_positions)
        self.col_positions = list(col_positions)
        self.row_spacing = float(row_spacing)
        self.col_spacing = float(col_spacing)
        self.offset_x = float(offset_x)
        self.offset_y = float(offset_y)
        self.angle_deg = float(angle_deg)
        self.mic_cells = set(mic_cells)
        self.gt_cells = set(gt_cells)
        self.highest_mic_cells = set(highest_mic_cells)
        self.manual_mic_cells = set()
        self.manual_gt_cells = set()

        # Render base image: grid lines + panel labels (no MIC circles yet)
        base_pil = draw_grid_and_labels(
            Image.fromarray(img_rgb),
            row_positions, col_positions, row_spacing, col_spacing,
            offset_x, offset_y, input_path,
            (255, 0, 0), 1, len(col_positions),
            mic_cells=set(), angle_deg=angle_deg, gt_cells=set(),
        )

        orig_w, orig_h = base_pil.size
        max_w = min(1400, self.winfo_screenwidth() - 80)
        max_h = min(900, self.winfo_screenheight() - 200)
        self.scale = min(max_w / orig_w, max_h / orig_h, 1.0)
        self.disp_w = int(orig_w * self.scale)
        self.disp_h = int(orig_h * self.scale)

        self.canvas = tk.Canvas(self, width=self.disp_w, height=self.disp_h,
                                bg="black", highlightthickness=0)
        self.canvas.pack()

        self.status_var = tk.StringVar()
        tk.Label(self, textvariable=self.status_var, font=("Consolas", 11),
                 anchor="w").pack(fill="x", padx=8, pady=(2, 0))

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="Confirm (Enter)", font=("Arial", 11, "bold"),
                  bg="#4CAF50", fg="white", command=self._confirm).pack(side="left", padx=4)
        tk.Button(btn_frame, text="Clear All Manual",
                  command=self._clear_all).pack(side="left", padx=4)

        disp_img = base_pil.resize((self.disp_w, self.disp_h), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(disp_img)
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk_img)

        self._build_grid_geometry()
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.bind("<Key>", self._on_key)
        self.focus_set()
        self.grab_set()
        self._draw_overlays()

    def _build_grid_geometry(self):
        ox, oy = self.offset_x, self.offset_y
        row_pos = [r + oy for r in self.row_positions]
        col_pos = [c + ox for c in self.col_positions]
        half = self.col_spacing / 2

        self.row_bnd = [row_pos[0] - half]
        for i in range(len(row_pos) - 1):
            self.row_bnd.append((row_pos[i] + row_pos[i + 1]) / 2)
        self.row_bnd.append(row_pos[-1] + half)

        self.col_bnd = [col_pos[0] - half]
        for i in range(len(col_pos) - 1):
            self.col_bnd.append((col_pos[i] + col_pos[i + 1]) / 2)
        self.col_bnd.append(col_pos[-1] + half)

        angle_rad = np.radians(self.angle_deg)
        self.grid_cx = (self.col_bnd[0] + self.col_bnd[-1]) / 2
        self.grid_cy = (self.row_bnd[0] + self.row_bnd[-1]) / 2
        s = self.scale

        self.pts = []
        for ry in self.row_bnd:
            row_pts = []
            for cx_val in self.col_bnd:
                rx, ry2 = rotate_point(cx_val, ry, self.grid_cx, self.grid_cy, angle_rad)
                row_pts.append((rx * s, ry2 * s))
            self.pts.append(row_pts)

    def _hit_test(self, canvas_x, canvas_y):
        ix = canvas_x / self.scale
        iy = canvas_y / self.scale
        ux, uy = rotate_point(ix, iy, self.grid_cx, self.grid_cy,
                               -np.radians(self.angle_deg))
        ri = next((i for i in range(len(self.row_bnd) - 1)
                   if self.row_bnd[i] <= uy < self.row_bnd[i + 1]), None)
        ci = next((j for j in range(len(self.col_bnd) - 1)
                   if self.col_bnd[j] <= ux < self.col_bnd[j + 1]), None)
        if ri is not None and ci is not None:
            return (ri, ci)
        return None

    def _draw_overlays(self):
        self.canvas.delete("overlay")
        pts = self.pts
        s = self.scale

        # Brightness sampling area (where growth/no-growth is measured for the
        # QC check): the exact square compute_well_stats_grid averages, at each
        # well's centre. Lines up with the wells only if the previous step's
        # grid alignment was accurate.
        angle_rad = np.radians(self.angle_deg)
        half_px = int(int(self.col_spacing / 2) * 0.5) * s
        for ry in self.row_positions:
            for cx_val in self.col_positions:
                sx, sy = rotate_point(cx_val + self.offset_x, ry + self.offset_y,
                                      self.grid_cx, self.grid_cy, angle_rad)
                sx *= s; sy *= s
                self.canvas.create_rectangle(
                    sx - half_px, sy - half_px, sx + half_px, sy + half_px,
                    outline="yellow", width=1, tags="overlay")

        def cell_center_r(ri, ci):
            tl, tr = pts[ri][ci], pts[ri][ci + 1]
            bl, br = pts[ri + 1][ci], pts[ri + 1][ci + 1]
            cx = (tl[0] + tr[0] + bl[0] + br[0]) / 4
            cy = (tl[1] + tr[1] + bl[1] + br[1]) / 4
            cw = self.col_bnd[ci + 1] - self.col_bnd[ci]
            ch = self.row_bnd[ri + 1] - self.row_bnd[ri]
            r = min(cw, ch) / 2 * s
            return cx, cy, r

        # Auto MIC — green circles
        for (ri, ci) in self.mic_cells:
            if ri < len(self.row_bnd) - 1 and ci < len(self.col_bnd) - 1:
                cx, cy, r = cell_center_r(ri, ci)
                self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                        outline="#00ff00", width=3, tags="overlay")

        # Auto GT — green lines above
        for (ri, ci) in self.gt_cells:
            if ri < len(self.row_bnd) - 1 and ci < len(self.col_bnd) - 1:
                tl, tr = pts[ri][ci], pts[ri][ci + 1]
                self.canvas.create_line(tl[0], tl[1], tr[0], tr[1],
                                        fill="#00ff00", width=4, tags="overlay")

        # Manual MIC — pink circles
        for (ri, ci) in self.manual_mic_cells:
            if ri < len(self.row_bnd) - 1 and ci < len(self.col_bnd) - 1:
                cx, cy, r = cell_center_r(ri, ci)
                self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r,
                                        outline="#00cc00", width=3, tags="overlay")

        # Manual GT — pink lines above
        for (ri, ci) in self.manual_gt_cells:
            if ri < len(self.row_bnd) - 1 and ci < len(self.col_bnd) - 1:
                tl, tr = pts[ri][ci], pts[ri][ci + 1]
                self.canvas.create_line(tl[0], tl[1], tr[0], tr[1],
                                        fill="#00cc00", width=4, tags="overlay")

        n = len(self.manual_mic_cells) + len(self.manual_gt_cells)
        self.status_var.set(
            f"  {n} manual call{'s' if n != 1 else ''}  |  "
            "Click: MIC circle  |  Shift+click: GT line  |  Right-click: remove  |  Enter: confirm"
            "  |  Yellow squares: brightness sampling area"
        )

    def _on_left_click(self, event):
        cell = self._hit_test(event.x, event.y)
        if cell is None:
            return
        ri, ci = cell
        shift = bool(event.state & 0x0001)
        if shift:
            self.manual_mic_cells.discard(cell)
            self.manual_gt_cells.add(cell)
            print(f"  Manual highest MIC (line) added: row {ri}, col {ci}")
        else:
            self.manual_gt_cells.discard(cell)
            self.manual_mic_cells.add(cell)
            print(f"  Manual MIC (circle) added: row {ri}, col {ci}")
        self._draw_overlays()

    def _on_right_click(self, event):
        cell = self._hit_test(event.x, event.y)
        if cell is None:
            return
        ri, ci = cell
        if cell in self.manual_mic_cells or cell in self.manual_gt_cells:
            self.manual_mic_cells.discard(cell)
            self.manual_gt_cells.discard(cell)
            print(f"  Manual MIC removed: row {ri}, col {ci}")
            self._draw_overlays()

    def _clear_all(self):
        self.manual_mic_cells.clear()
        self.manual_gt_cells.clear()
        self._draw_overlays()

    def _on_key(self, event):
        if event.keysym == "Return":
            self._confirm()

    def _confirm(self):
        self.grab_release()
        self.destroy()
        self.callback((self.manual_mic_cells, self.manual_gt_cells))


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
class SmartGridApp:
    CSV_EXTS = {'.csv', '.xlsx', '.xls', '.xlsm', '.pdf'}   # .pdf = lab worksheet

    def __init__(self):
        self.root = TkinterDnD.Tk()
        self.root.title("Smart Grid Tool")
        self.root.geometry("720x620")
        self.root.resizable(True, True)
        self.root.minsize(640, 480)

        # ---- File-mode state ----
        self.image_paths = []
        self.csv_path = None
        self.current_idx = 0
        self.flip_flags = []
        self.grid_data_list = []
        self.rendered_paths = []
        self.csv_metadata_list = []
        self.qc_results_list = []
        self.issue_set = set()          # issue numbers marked on this composite's plates
        self.output_path = None
        # (run, position) -> [{'drug', 'value'}] worksheet items marked on the plate
        self.sheet_issues = {}

        # ---- Folder/batch state ----
        self.folder_mode = False
        self.folder_path = None
        self.folder_paths = []
        self.csv_paths = []
        self.batch_groups = []
        self.batch_idx = 0
        self.batch_output_dir = None
        self.output_folder = None
        self.ws_summaries = []      # per run: worksheet CSVs, review/colony files (summary window)

        # ---- Multi-run / multi-CSV pipeline state ----
        # One "task" = (run folder, one of its BMD image folders, one CSV/Excel file).
        # Populated by scanning the dropped folder for run folder(s), BMD image
        # folder(s), and a purity-plate folder, then cross-producing with every
        # CSV/Excel file that was dropped/selected.
        self.pipeline_tasks = []
        self.pipeline_task_idx = 0
        self.pipeline_output_dirs = set()
        self._current_csv_path = None
        self._current_purity_folder = None
        self._current_task_label = ""
        self.qc_report_rows = []

        # ---- Purity plate folder state ----
        self.purity_folder = None

        self._build_ui()

    # -----------------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------------
    def _build_ui(self):
        # --- Drop zone ---
        self.drop_frame = tk.LabelFrame(
            self.root, text="Drop BMD Images or Folder Here", padx=10, pady=10)
        self.drop_frame.pack(fill="x", padx=15, pady=(15, 5))

        self.drop_label = tk.Label(
            self.drop_frame,
            text="Drag & drop 1\u20134 images  OR  one or more run folders\n"
                 "(optionally with CSV/Excel files)  OR  a folder of run folders\n"
                 "or click Browse",
            bg="#e8e8e8", fg="#555", font=("Arial", 12),
            width=60, height=4, relief="groove"
        )
        self.drop_label.pack(fill="x")
        self.drop_label.drop_target_register(DND_FILES)
        self.drop_label.dnd_bind("<<Drop>>", self._on_drop)

        btn_row = tk.Frame(self.drop_frame)
        btn_row.pack(fill="x", pady=(8, 0))
        tk.Button(btn_row, text="Browse Images...",
                  command=self._browse_image).pack(side="left")
        tk.Button(btn_row, text="Browse Folder...",
                  command=self._browse_folder).pack(side="left", padx=(8, 0))
        tk.Button(btn_row, text="Clear",
                  command=self._clear_input).pack(side="left", padx=(8, 0))

        # --- CSV/Excel ---
        self.csv_lf = tk.LabelFrame(self.root, text="CSV/Excel File(s) (optional)", padx=10, pady=5)
        self.csv_lf.pack(fill="x", padx=15, pady=5)

        self.csv_label = tk.Label(self.csv_lf, text="Drag & drop CSV/Excel file(s) here  or  click Browse",
                                  anchor="w", fg="#888")
        self.csv_label.pack(side="left", fill="x", expand=True)
        for w in (self.csv_lf, self.csv_label):
            w.drop_target_register(DND_FILES)
            w.dnd_bind("<<Drop>>", self._on_csv_drop)

        csv_btns = tk.Frame(self.csv_lf)
        csv_btns.pack(side="right")
        tk.Button(csv_btns, text="Browse CSV/Excel...", command=self._browse_csv).pack(side="left")
        tk.Button(csv_btns, text="Clear", command=self._clear_csv).pack(side="left", padx=(5, 0))
        tk.Button(csv_btns, text="Reformat CSV...", command=self._reformat_csv,
                  bg="#FF9800", fg="white", activebackground="#e68900"
                  ).pack(side="left", padx=(10, 0))

        # --- Worksheet PDFs (folder mode) ---
        self.ws_lf = tk.LabelFrame(self.root, text="Worksheets (folder mode)", padx=10, pady=4)
        self.ws_lf.pack(fill="x", padx=15, pady=5)
        self.use_worksheets = tk.BooleanVar(value=False)
        self.use_claude = tk.BooleanVar(value=True)
        tk.Checkbutton(self.ws_lf, variable=self.use_worksheets, command=self._on_worksheet_toggle,
                       text="Read MICs from the worksheet PDFs in each run folder "
                            "(newest file wins)").pack(anchor="w")
        tk.Checkbutton(self.ws_lf, variable=self.use_claude,
                       text="Ask Claude about cells the local reader can't settle "
                            "(needs ANTHROPIC_API_KEY; otherwise listed for review)").pack(anchor="w")

        # --- Purity Plate Images folder ---
        self.purity_lf = tk.LabelFrame(
            self.root, text="Purity Plate Images (optional)", padx=10, pady=5)
        self.purity_lf.pack(fill="x", padx=15, pady=5)

        self.purity_label = tk.Label(
            self.purity_lf,
            text="Drag & drop purity plate folder here  or  click Browse",
            bg="#e8e8e8", fg="#555", font=("Arial", 10),
            height=2, relief="groove", anchor="w", padx=6)
        self.purity_label.pack(side="left", fill="x", expand=True)
        self.purity_label.drop_target_register(DND_FILES)
        self.purity_label.dnd_bind("<<Drop>>", self._on_purity_drop)

        purity_btns = tk.Frame(self.purity_lf)
        purity_btns.pack(side="right")
        tk.Button(purity_btns, text="Browse Folder...",
                  command=self._browse_purity_folder).pack(side="left")
        tk.Button(purity_btns, text="Clear",
                  command=self._clear_purity_folder).pack(side="left", padx=(5, 0))

        # --- Output folder (folder mode only — hidden initially) ---
        self.output_lf = tk.LabelFrame(
            self.root, text="Output Folder (optional — defaults to a subfolder of the input folder)",
            padx=10, pady=5)

        self.output_label = tk.Label(
            self.output_lf, text="Default (subfolder of input folder)", anchor="w", fg="#888")
        self.output_label.pack(side="left", fill="x", expand=True)

        output_btns = tk.Frame(self.output_lf)
        output_btns.pack(side="right")
        tk.Button(output_btns, text="Browse Folder...",
                  command=self._browse_output_folder).pack(side="left")
        tk.Button(output_btns, text="Clear",
                  command=self._clear_output_folder).pack(side="left", padx=(5, 0))

        # --- Run button ---
        self.run_btn = tk.Button(
            self.root, text="Run Smart Grid", font=("Arial", 14, "bold"),
            bg="#4CAF50", fg="white", activebackground="#45a049",
            command=self._on_run, state="disabled", height=2
        )
        self.run_btn.pack(fill="x", padx=15, pady=10)

        # --- Status ---
        self.status_var = tk.StringVar(value="Ready. Drop images or a folder to begin.")
        tk.Label(self.root, textvariable=self.status_var, anchor="w", fg="#333",
                 font=("Arial", 10)).pack(fill="x", padx=15, pady=(0, 4))

        # --- Batch log (folder mode only — hidden initially) ---
        self.log_frame = tk.LabelFrame(self.root, text="Batch Log", padx=6, pady=4)
        self.log_text = scrolledtext.ScrolledText(
            self.log_frame, height=10, state="disabled",
            font=("Consolas", 9), bg="#1e1e1e", fg="#d4d4d4",
            insertbackground="white", wrap="word"
        )
        self.log_text.pack(fill="both", expand=True)

        # --- Save (file mode only — hidden until result ready) ---
        self.review_frame = tk.Frame(self.root)
        tk.Button(self.review_frame, text="Save", font=("Arial", 13, "bold"),
                  bg="#2196F3", fg="white", width=20,
                  command=self._save_result).pack()

    # -----------------------------------------------------------------------
    # Drop / Browse / Clear
    # -----------------------------------------------------------------------
    def _on_drop(self, event):
        raw = event.data.strip()
        entries = [m.group(1) or m.group(2)
                   for m in re.finditer(r'\{([^}]+)\}|(\S+)', raw)]
        dirs = [e for e in entries if os.path.isdir(e)]
        files = [e for e in entries if os.path.isfile(e)]
        csv_files = [f for f in files if os.path.splitext(f)[1].lower() in self.CSV_EXTS]
        other_files = [f for f in files if f not in csv_files]

        # One or more folders, optionally dropped together with CSV/Excel file(s).
        # Each folder is scanned and processed independently (see _discover_run_groups).
        if dirs and not other_files:
            self._set_folders(dirs)
            if csv_files:
                self._set_csv_paths(csv_files)
            return
        if dirs:
            messagebox.showwarning(
                "Invalid drop",
                "Please drop folder(s) on their own (optionally with CSV/Excel files), "
                "not mixed with image files.")
            return
        # No folder — CSV/Excel file(s) only (e.g. adding/replacing CSVs after a folder is loaded)
        if csv_files and not other_files:
            self._set_csv_paths(csv_files)
            return
        # Otherwise treat as images
        if not other_files:
            messagebox.showwarning("Invalid drop", "No valid image files found in drop.")
            return
        if len(other_files) > 4:
            messagebox.showwarning("Too many files", "Please drop at most 4 images.")
            return
        self._set_images(other_files)
        if csv_files:               # images dropped together with their MIC CSV
            self._set_csv_paths(csv_files)

    def _on_csv_drop(self, event):
        entries = [m.group(1) or m.group(2)
                   for m in re.finditer(r'\{([^}]+)\}|(\S+)', event.data.strip())]
        files = [e for e in entries if os.path.isfile(e)
                 and os.path.splitext(e)[1].lower() in self.CSV_EXTS]
        if files:
            self._set_csv_paths(files)
        else:
            messagebox.showwarning("Invalid drop", "Please drop CSV or Excel file(s) here.")

    def _browse_image(self):
        paths = filedialog.askopenfilenames(
            title="Select 1\u20134 Images",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("All files", "*.*")]
        )
        if paths:
            paths = list(paths)[:4]
            self._set_images(paths)

    def _browse_folder(self):
        path = filedialog.askdirectory(title="Select Folder to Process")
        if path:
            self._set_folder(path)

    def _set_images(self, paths):
        self.folder_mode = False
        self.folder_path = None
        self.image_paths = paths
        n = len(paths)
        names = [os.path.basename(p) for p in paths]
        display = "\n".join(names[:3]) + (f"\n+{n - 3} more" if n > 3 else "")
        self.drop_label.config(text=f"{n} image(s):\n{display}", fg="#000", bg="#d4edda")
        self.csv_lf.config(text="CSV/Excel File(s) (optional)")
        self.run_btn.config(text="Run Smart Grid", state="normal")
        self.review_frame.pack_forget()
        self.log_frame.pack_forget()
        self.status_var.set(f"{n} image(s) loaded.")

    def _set_folder(self, path):
        self._set_folders([path])

    def _set_folders(self, paths):
        """Load one or more dropped folders. Each is scanned and processed
        independently (see _discover_run_groups) — this is what lets you drop
        several run folders at once."""
        self.folder_mode = True
        self.folder_paths = list(paths)
        self.folder_path = self.folder_paths[0]
        self.image_paths = []
        n = len(self.folder_paths)
        if n == 1:
            label = f"Folder: {os.path.basename(self.folder_paths[0])}"
        else:
            names = ", ".join(os.path.basename(p) for p in self.folder_paths)
            label = f"{n} folders: {names}"
        self.drop_label.config(
            text=f"{label}\n(will be scanned for run folder(s), BMD images, "
                 f"and a purity folder)",
            fg="#000", bg="#fff3cd"
        )
        self.csv_lf.config(text="CSV/Excel File(s) (folder mode: these and/or the worksheets below)")
        can_run = bool(self.csv_paths) or self.use_worksheets.get()
        self.run_btn.config(text="Process Folder",
                            state="normal" if can_run else "disabled")
        self.review_frame.pack_forget()
        # Show the output folder picker and batch log
        self.output_lf.pack(fill="x", padx=15, pady=5, before=self.run_btn)
        self.log_frame.pack(fill="both", expand=True, padx=15, pady=(0, 8))
        self._batch_log_clear()
        if not can_run:
            self.status_var.set("Folder(s) loaded. Select CSV/Excel file(s) or tick "
                                "'Read MICs from the worksheet PDFs' to continue.")
        else:
            self.status_var.set(f"{n} folder(s) loaded. Click 'Process Folder' to start.")

    def _clear_input(self):
        self.folder_mode = False
        self.folder_path = None
        self.folder_paths = []
        self.image_paths = []
        self.drop_label.config(
            text="Drag & drop 1\u20134 images  OR  one or more run folders\n"
                 "(optionally with CSV/Excel files)  OR  a folder of run folders\n"
                 "or click Browse",
            fg="#555", bg="#e8e8e8"
        )
        self.csv_lf.config(text="CSV/Excel File(s) (optional)")
        self.run_btn.config(text="Run Smart Grid", state="disabled")
        self.review_frame.pack_forget()
        self.log_frame.pack_forget()
        self.output_lf.pack_forget()
        self._clear_output_folder()
        self.status_var.set("Ready. Drop images or a folder to begin.")

    def _browse_output_folder(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.output_folder = path
            self.output_label.config(text=path, fg="#000")

    def _clear_output_folder(self):
        self.output_folder = None
        self.output_label.config(text="Default (subfolder of input folder)", fg="#888")

    def _browse_csv(self):
        paths = filedialog.askopenfilenames(
            title="Select CSV/Excel File(s) (e.g. a QC export and a Samples export)",
            filetypes=[("CSV/Excel files", "*.csv *.xlsx *.xls *.xlsm"),
                       ("CSV files", "*.csv"),
                       ("Excel files", "*.xlsx *.xls *.xlsm"),
                       ("All files", "*.*")]
        )
        if paths:
            self._set_csv_paths(list(paths))

    def _set_csv_paths(self, paths):
        """Set the active CSV/Excel file(s). In folder mode, every one of these
        is tried against every discovered BMD image folder (e.g. a QC export and
        a Samples export each get a pass over the data)."""
        self.csv_paths = list(paths)
        # single-image mode reads MICs from a CSV/Excel file only (not a worksheet PDF)
        self.csv_path = next((p for p in self.csv_paths if not p.lower().endswith('.pdf')), None)
        if not self.csv_paths:
            self.csv_label.config(text="Drag & drop CSV/Excel file(s) here  or  click Browse", fg="#888")
        elif len(self.csv_paths) == 1:
            self.csv_label.config(text=os.path.basename(self.csv_paths[0]), fg="#000")
        else:
            names = ", ".join(os.path.basename(p) for p in self.csv_paths)
            self.csv_label.config(text=f"{len(self.csv_paths)} files: {names}", fg="#000")
        # Enable run button if folder is already loaded
        if self.folder_mode:
            self._refresh_run_button()
            if self.csv_paths:
                self.status_var.set("Data file(s) loaded. Click 'Process Folder' to start.")

    def _clear_csv(self):
        self._set_csv_paths([])
        if self.folder_mode:
            self._refresh_run_button()

    def _worksheets_wanted(self):
        return self.use_worksheets.get() or any(p.lower().endswith('.pdf') for p in self.csv_paths)

    def _refresh_run_button(self):
        if self.folder_mode:
            ok = bool(self.csv_paths) or self.use_worksheets.get()
            self.run_btn.config(state="normal" if ok else "disabled")

    def _on_worksheet_toggle(self):
        self._refresh_run_button()
        if self.folder_mode and self.use_worksheets.get():
            self.status_var.set("Worksheet PDFs in each run folder will be read for MIC values.")

    def _reformat_csv(self):
        if self.csv_path:
            input_path = self.csv_path
        else:
            input_path = filedialog.askopenfilename(
                title="Select CSV or Excel File to Reformat",
                filetypes=[("CSV/Excel files", "*.csv *.xlsx *.xls *.xlsm"),
                           ("CSV files", "*.csv"),
                           ("Excel files", "*.xlsx *.xls *.xlsm"),
                           ("All files", "*.*")]
            )
            if not input_path:
                return

        base = os.path.splitext(input_path)[0]
        default_output = base + "_reformatted.csv"
        output_path = filedialog.asksaveasfilename(
            title="Save Reformatted CSV As",
            initialfile=os.path.basename(default_output),
            initialdir=os.path.dirname(input_path),
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not output_path:
            return

        try:
            reformat_mic_csv(input_path, output_path)
            messagebox.showinfo(
                "Reformat Complete",
                f"Reformatted CSV saved to:\n{output_path}"
            )
            self.status_var.set(f"Reformatted CSV saved: {os.path.basename(output_path)}")
        except Exception as e:
            messagebox.showerror("Reformat Error", str(e))

    def _on_purity_drop(self, event):
        raw = event.data.strip()
        entries = [m.group(1) or m.group(2)
                   for m in re.finditer(r'\{([^}]+)\}|(\S+)', raw)]
        if len(entries) == 1 and os.path.isdir(entries[0]):
            self._set_purity_folder(entries[0])
        else:
            messagebox.showwarning("Invalid drop",
                                   "Please drop a single folder for purity plate images.")

    def _browse_purity_folder(self):
        path = filedialog.askdirectory(title="Select Purity Plate Images Folder")
        if path:
            self._set_purity_folder(path)

    def _set_purity_folder(self, path):
        self.purity_folder = path
        name = os.path.basename(path)
        img_count = sum(1 for f in os.listdir(path)
                        if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
        self.purity_label.config(
            text=f"{name}  ({img_count} image(s))", fg="#000", bg="#d4edda")

    def _clear_purity_folder(self):
        self.purity_folder = None
        self.purity_label.config(
            text="Drag & drop purity plate folder here  or  click Browse",
            fg="#555", bg="#e8e8e8")

    def _find_purity_images(self, specid, purity_folder=None, isolate=None, pp_only=False):
        """Search purity_folder for all images whose filename contains the SPECID.

        `purity_folder` defaults to the manually-selected self.purity_folder;
        pass one explicitly to use a folder auto-discovered for a given run
        (see _find_bmd_and_purity / _discover_run_groups).

        For ATCC BAA-style IDs (e.g. "ATCC BAA 1705"), also matches filenames
        that contain the abbreviated form without the BAA designator (e.g. "ATCC 1705"),
        and the hyphenated form (e.g. "ATCC BAA-1705").
        `isolate` (the isolate number from the BMD image name) also matches photos
        named "Run010 Isolate 114 - PP.JPG"; de-identified folders have no SPECID
        in the photo names.
        `pp_only`: accept only purity-named files ('- PP'), for a folder that also
        holds the plate photos.
        Returns a list of matching file paths (may be empty).
        """
        purity_folder = purity_folder if purity_folder is not None else self.purity_folder
        if not purity_folder:
            return []

        def is_image(f):
            # never a plate photo ('Run126 Pos012 ... Isolate 3114.jpg'), which can sit
            # in the same folder and carries the same isolate number
            return (os.path.splitext(f)[1].lower() in IMAGE_EXTS
                    and not re.search(r'Run\s*\d+\W*Pos\s*\d+', f, re.IGNORECASE)
                    and (not pp_only or _PP_NAME_RE.search(os.path.splitext(f)[0])))
        if isolate is not None and str(isolate).strip():
            pat = re.compile(rf'isolate\s*0*{re.escape(str(isolate).strip())}(?!\d)', re.IGNORECASE)
            by_iso = sorted(os.path.join(purity_folder, f) for f in os.listdir(purity_folder)
                            if is_image(f) and pat.search(f))
            if by_iso or not specid:
                return by_iso
        if not specid:
            return []
        specid_str = str(specid).strip()
        candidates = [specid_str.lower()]
        # Build abbreviated form: "ATCC BAA 1705" -> "ATCC 1705"
        abbrev = re.sub(r'(?i)\s*BAA\s+', ' ', specid_str).strip()
        if abbrev.lower() != candidates[0]:
            candidates.append(abbrev.lower())
        # Build hyphenated form: "ATCC BAA 1705" -> "ATCC BAA-1705"
        hyphenated = re.sub(r'(?i)(BAA)\s+', r'\1-', specid_str).strip()
        if hyphenated.lower() not in candidates:
            candidates.append(hyphenated.lower())
        image_files = [(f, os.path.join(purity_folder, f))
                       for f in os.listdir(purity_folder) if is_image(f)]
        matches = []
        seen = set()
        for candidate in candidates:
            for fname, fpath in image_files:
                if candidate in fname.lower() and fpath not in seen:
                    matches.append(fpath)
                    seen.add(fpath)
        return matches

    # -----------------------------------------------------------------------
    # Dispatch
    # -----------------------------------------------------------------------
    def _on_run(self):
        if self.folder_mode:
            self._run_folder_pipeline()
        else:
            self._run_file_pipeline()

    # -----------------------------------------------------------------------
    # File-mode pipeline
    # -----------------------------------------------------------------------
    def _run_file_pipeline(self):
        if not self.image_paths:
            return
        self.run_btn.config(state="disabled")
        self.review_frame.pack_forget()
        self.current_idx = 0
        self.flip_flags = []
        self.grid_data_list = []
        self.rendered_paths = []
        self.csv_metadata_list = []
        self.qc_results_list = []
        self.issue_set = set()
        self._show_flip_preview()

    def _show_flip_preview(self):
        idx = self.current_idx
        n = len(self.image_paths)
        name = os.path.basename(self.image_paths[idx])
        self.status_var.set(f"[{idx + 1}/{n}] Analyzing brightness: {name}")
        img_path = self.image_paths[idx]

        def work():
            try:
                import cv2
                raw = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                should_flip, l_avg, r_avg, regions = detect_flip_by_brightness(raw)
                if "STA_24hr" in os.path.basename(img_path):
                    should_flip = False
                bdata = {'left_avg': l_avg, 'right_avg': r_avg, 'regions': regions}
                self.root.after(0, lambda: self._open_flip_window(should_flip, bdata))
            except Exception as e:
                print(f"Brightness detection error: {e}")
                self.root.after(0, lambda: self._open_flip_window(False, None))

        threading.Thread(target=work, daemon=True).start()

    def _open_flip_window(self, suggested_flip, brightness_data):
        idx = self.current_idx
        n = len(self.image_paths)
        name = os.path.basename(self.image_paths[idx])
        self.status_var.set(f"[{idx + 1}/{n}] Flip check: {name}")
        FlipPreviewWindow(
            self.root, self.image_paths[idx],
            callback=self._on_flip_confirmed,
            title_prefix=f"[{idx + 1}/{n}] {name}",
            initial_flipped=suggested_flip,
            brightness_data=brightness_data,
        )

    def _on_flip_confirmed(self, was_flipped):
        self.flip_flags.append(was_flipped)
        self._run_detection()

    def _run_detection(self):
        idx = self.current_idx
        n = len(self.image_paths)
        name = os.path.basename(self.image_paths[idx])
        flip = self.flip_flags[idx]
        self.status_var.set(f"[{idx + 1}/{n}] Detecting circles: {name}")

        def work():
            try:
                data = compute_grid(self.image_paths[idx], flip=flip)
                self.root.after(0, lambda: self._on_detection_done(data))
            except Exception as e:
                self.root.after(0, lambda e=e: self._on_error(str(e)))

        threading.Thread(target=work, daemon=True).start()

    def _on_detection_done(self, data):
        idx = self.current_idx
        n = len(self.image_paths)
        name = os.path.basename(self.image_paths[idx])
        if data is None:
            self._on_error(f"Circle detection failed for {name}.")
            return
        self.grid_data_list.append(data)
        # Snap grid to detected circles for a better initial alignment
        tilt_angle = data['tilt_info']['angle_deg'] if data.get('tilt_info') else 0.0
        snap_ox, snap_oy = snap_grid_to_circles(
            data['row_positions'], data['col_positions'],
            data['row_spacing'], data['col_spacing'],
            data.get('all_detected_circles', []),
            angle_deg=tilt_angle,
        )
        self.status_var.set(f"[{idx + 1}/{n}] Adjust grid for: {name}")
        GridAdjustWindow(
            self.root, data['img_rgb'],
            data['row_positions'], data['col_positions'],
            data['row_spacing'], data['col_spacing'],
            callback=self._on_grid_confirmed,
            detected_circles=data.get('all_detected_circles', []),
            title_prefix=f"[{idx + 1}/{n}] {name}",
            tilt_info=data.get('tilt_info'),
            well_roi=data.get('well_roi'),
            initial_ox=snap_ox,
            initial_oy=snap_oy,
        )

    def _on_grid_confirmed(self, result):
        offset_x, offset_y, angle_deg, row_positions, col_positions, row_spacing, col_spacing = result
        idx = self.current_idx
        n = len(self.image_paths)
        name = os.path.basename(self.image_paths[idx])

        # Persist any user modifications to positions/spacing into grid_data
        self.grid_data_list[idx]['row_positions'] = row_positions
        self.grid_data_list[idx]['col_positions'] = col_positions
        self.grid_data_list[idx]['row_spacing'] = row_spacing
        self.grid_data_list[idx]['col_spacing'] = col_spacing

        # Stash grid result so _on_mic_confirmed can use it
        self._pending_grid_result = result

        # Load MIC data (fast CSV read) for the overlay
        mic_cells, gt_cells, column_labels, _ = load_mic_data(
            self.csv_path, self.image_paths[idx])
        highest_mic_cells = compute_highest_mic_cells(column_labels)

        self.status_var.set(f"[{idx + 1}/{n}] Manual MIC selection: {name}")
        MICSelectionWindow(
            self.root,
            self.grid_data_list[idx]['img_rgb'],
            row_positions, col_positions,
            row_spacing, col_spacing,
            offset_x, offset_y, angle_deg,
            mic_cells, gt_cells, highest_mic_cells,
            callback=self._on_mic_confirmed,
            title_prefix=f"[{idx + 1}/{n}] {name}",
            input_path=self.image_paths[idx],
        )

    def _on_mic_confirmed(self, mic_result):
        manual_mic_cells, manual_gt_cells = mic_result
        offset_x, offset_y, angle_deg, *_ = self._pending_grid_result
        idx = self.current_idx
        n = len(self.image_paths)
        name = os.path.basename(self.image_paths[idx])
        self.status_var.set(f"[{idx + 1}/{n}] Rendering: {name}")
        base, ext = os.path.splitext(name)
        out_path = os.path.join(tempfile.gettempdir(), f"{base}_gridded_{idx}{ext}")
        was_flipped = self.flip_flags[idx]

        def work():
            try:
                # Brightness-based QC: does each antibiotic's called MIC well
                # actually look like "no growth" relative to GC/NC, and does
                # the growth pattern across its concentration series look
                # right? Uses the manually-confirmed MIC calls when present,
                # since those are what actually got rendered. Run first so the
                # issues can be marked on the rendered plate.
                qc_results = {}
                try:
                    mic_cells, gt_cells, column_labels, _ = load_mic_data(
                        self.csv_path, self.image_paths[idx])
                    effective_mic_cells = manual_mic_cells if manual_mic_cells else mic_cells
                    effective_gt_cells = manual_gt_cells if manual_mic_cells else gt_cells
                    if column_labels and effective_mic_cells is not None:
                        data = self.grid_data_list[idx]
                        qc_results = analyze_mic_brightness_qc(
                            data['gray'], data['row_positions'], data['col_positions'],
                            data['col_spacing'], offset_x, offset_y, angle_deg,
                            column_labels, effective_mic_cells,
                            gt_cells=effective_gt_cells, panel_name=name)
                except Exception as e:
                    print(f"Brightness QC error for {name}: {e}")
                _, csv_metadata = render_final(
                    self.image_paths[idx], out_path, self.grid_data_list[idx],
                    offset_x, offset_y, angle_deg,
                    csv_path=self.csv_path, was_flipped=was_flipped,
                    manual_mic_cells=manual_mic_cells,
                    manual_gt_cells=manual_gt_cells,
                    qc_results=qc_results, issues_out=self.issue_set)
                self.rendered_paths.append(out_path)
                self.csv_metadata_list.append(csv_metadata or {})
                self.qc_results_list.append(qc_results)
                for ab_name in sorted(qc_results):
                    r = qc_results[ab_name]
                    if r['status'] == 'NO CALL':
                        continue
                    print(f"  Brightness QC [{ab_name}]: {r['status']}  "
                          f"skips above/below={r['skips_above']}/{r['skips_below']}  "
                          + "; ".join(r['reasons'] + r['notes']))

                self.root.after(0, self._on_render_done)
            except Exception as e:
                self.root.after(0, lambda e=e: self._on_error(str(e)))

        threading.Thread(target=work, daemon=True).start()

    def _on_render_done(self):
        self.current_idx += 1
        if self.current_idx < len(self.image_paths):
            self._show_flip_preview()
            return
        self.status_var.set("Combining images...")
        composite_path = self._save_composite_to_temp()
        if composite_path is None:
            return
        self.output_path = composite_path
        self.status_var.set("Done! Review the image, then click Save.")
        self.run_btn.config(state="normal")
        Image.open(composite_path).show()
        self.review_frame.pack(pady=10)

    def _save_composite_to_temp(self):
        missing = [p for p in self.rendered_paths if not os.path.isfile(p)]
        if missing:
            self._on_error(f"Output file(s) not found: {missing[0]}")
            return None
        paths_for_composite = list(self.rendered_paths)
        # Add purity plate image(s) as quadrant slot(s) if SPECID matches. Without a
        # purity folder dropped, look next to the plate images (purity-named files only).
        folder = self.purity_folder or os.path.dirname(self.image_paths[0])
        pp_only = not self.purity_folder
        if folder and self.csv_metadata_list:
            meta = self.csv_metadata_list[0]
            if 'SPECID_LIST' in meta:
                seen = set()
                unique_specids = [
                    s for _, s in meta['SPECID_LIST']
                    if not (s in seen or seen.add(s))
                ]
            else:
                specid = meta.get('SPECID', '')
                unique_specids = [specid] if specid else []
            purity_paths = []
            seen_path = set()
            iso_m = re.search(r'Isolate\s+(\d+)', os.path.basename(self.image_paths[0]), re.IGNORECASE)
            for sid in (unique_specids or ['']):
                for p in self._find_purity_images(sid, folder, isolate=iso_m.group(1) if iso_m else None,
                                                  pp_only=pp_only):
                    if p not in seen_path:
                        purity_paths.append(p)
                        seen_path.add(p)
            if purity_paths:
                paths_for_composite = self.rendered_paths[:3] + purity_paths
        composite = make_composite(paths_for_composite)
        composite = draw_issue_legend(composite, self.issue_set,
                                      qc_ran=any(self.qc_results_list))
        base, ext = os.path.splitext(os.path.basename(self.image_paths[0]))
        tag = "_composite" if len(self.rendered_paths) > 1 else "_gridded"
        out = os.path.join(tempfile.gettempdir(), f"{base}{tag}{ext}")
        composite.save(out, quality=95)
        return out

    def _save_result(self):
        if not self.output_path or not os.path.isfile(self.output_path):
            messagebox.showwarning("No output", "No output image to save.")
            return
        desktop = os.path.join(os.path.expanduser("~"), "Desktop")

        # Build filename from CSV metadata captured during render — isolate #
        # (if present in the filename) is included to match the folder/batch
        # pathway's naming exactly.
        fname = None
        isolate_num = None
        if self.image_paths:
            isolate_m = re.search(r'Isolate\s+(\d+)', os.path.basename(self.image_paths[0]),
                                   re.IGNORECASE)
            isolate_num = int(isolate_m.group(1)) if isolate_m else None
        if self.csv_metadata_list and self.csv_metadata_list[0]:
            try:
                fname = build_output_fname_from_metadata(
                    self.csv_metadata_list[0], isolate=isolate_num)
            except Exception as e:
                import traceback
                print(f"[save] ERROR building filename: {e}\n{traceback.format_exc()}")

        if fname is None:
            # Fallback: use the first image's base name
            base = os.path.splitext(os.path.basename(self.image_paths[0]))[0]
            tag = "_composite" if len(self.image_paths) > 1 else ""
            fname = f"{_safe(base)}{tag}.jpg"

        save_path = os.path.join(desktop, fname)
        shutil.copy2(self.output_path, save_path)
        self.status_var.set(f"Saved to Desktop: {fname}")

        qc_lines = []
        orientation_warn = False
        for i, qc_results in enumerate(self.qc_results_list):
            for ab_name in sorted(qc_results):
                r = qc_results[ab_name]
                if r['status'] == 'NO CALL':
                    continue
                orientation_warn |= r['status'] == 'CHECK ORIENTATION'
                detail = "; ".join(r['reasons'] + r['notes'])
                qc_lines.append(f"  [{i + 1}] {ab_name}: {r['status']}  "
                                f"(skips above/below MIC: {r['skips_above']}/{r['skips_below']})"
                                + (f"\n        {detail}" if detail else ""))
        qc_note = ("\n\nBrightness QC:\n" + "\n".join(qc_lines)) if qc_lines else ""
        if orientation_warn:
            qc_note = ("\n\nCHECK ORIENTATION: GC is not clearly brighter than NC on at least one "
                       "plate. It may be flipped the wrong way; re-run and toggle the flip."
                       + qc_note)
        messagebox.showinfo("Saved", f"Image saved to:{save_path}{qc_note}")
        self.review_frame.pack_forget()
    # -----------------------------------------------------------------------
    # Folder / batch pipeline
    # -----------------------------------------------------------------------
    def _run_folder_pipeline(self):
        if not self.folder_paths or not (self.csv_paths or self._worksheets_wanted()):
            return
        self.run_btn.config(state="disabled")
        self.ws_summaries = []
        self._batch_log_clear()
        self._batch_log("=== Scanning dropped folder for run folder(s), "
                        "BMD image folder(s), and a purity folder ===")
        self.status_var.set("Scanning folder…")

        threading.Thread(target=self._scan_batch_worker, daemon=True).start()

    # -----------------------------------------------------------------------
    # Run-folder / BMD-folder / purity-folder discovery
    # -----------------------------------------------------------------------
    @staticmethod
    def _classify_subfolder(folder):
        """Classify a folder by its own direct contents: 'bmd' (has images,
        not a purity folder), 'purity' (has images, name contains "purity"),
        'skip' (looks like one of our own output folders), or None (neither —
        likely just a container for other folders)."""
        name_lower = os.path.basename(folder).lower()
        if "processed" in name_lower:
            return 'skip'
        try:
            images = [f for f in os.listdir(folder)
                      if os.path.isfile(os.path.join(folder, f))
                      and os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        except OSError:
            return 'skip'
        if not images:
            return None
        # Purity folders are named inconsistently ("Purity", "CC and PP"), so the
        # photos' own names count too: "Run010 Isolate 114 - PP.JPG", "...-PP.jpg".
        n_pp = sum(1 for f in images if _PP_NAME_RE.search(f))
        if 'purity' in name_lower or re.search(r'\bpp\b', name_lower) or n_pp > len(images) / 2:
            return 'purity'
        return 'bmd'

    @classmethod
    def _find_bmd_and_purity(cls, folder):
        """Look for BMD image folder(s) and a purity folder within `folder`,
        considering `folder` itself and its immediate subfolders (covers both
        "images directly in the run folder" and "run folder containing a BMD
        subfolder (+ a Purity subfolder, + separate 18hr/24hr subfolders for
        STA runs)"). Returns (bmd_folders, purity_folder)."""
        bmd_folders = []
        purity_folder = None

        self_kind = cls._classify_subfolder(folder)
        if self_kind == 'bmd':
            bmd_folders.append(folder)
        elif self_kind == 'purity':
            purity_folder = folder

        try:
            children = sorted(
                os.path.join(folder, c) for c in os.listdir(folder)
                if os.path.isdir(os.path.join(folder, c))
            )
        except OSError:
            children = []
        for child in children:
            kind = cls._classify_subfolder(child)
            if kind == 'bmd':
                bmd_folders.append(child)
            elif kind == 'purity' and purity_folder is None:
                purity_folder = child

        return bmd_folders, purity_folder

    @classmethod
    def _discover_run_groups(cls, root_path):
        """Return a list of {'run_folder', 'bmd_folders', 'purity_folder'} dicts.

        If `root_path` itself directly contains BMD images (or a BMD/purity
        subfolder), it is treated as a single run folder. Otherwise, each of
        its immediate subfolders is checked the same way and treated as its
        own run folder — this is what makes "drop a folder of run folders"
        work without relying on any particular run-folder naming convention.
        """
        bmd_folders, purity_folder = cls._find_bmd_and_purity(root_path)
        if bmd_folders:
            return [{'run_folder': root_path, 'bmd_folders': bmd_folders,
                      'purity_folder': purity_folder}]

        groups = []
        try:
            children = sorted(
                os.path.join(root_path, c) for c in os.listdir(root_path)
                if os.path.isdir(os.path.join(root_path, c))
            )
        except OSError:
            children = []
        for child in children:
            c_bmd, c_purity = cls._find_bmd_and_purity(child)
            if c_bmd:
                groups.append({'run_folder': child, 'bmd_folders': c_bmd,
                               'purity_folder': c_purity})
        return groups

    def _scan_batch_worker(self):
        """Background: discover run/BMD/purity folders, build one task per
        (BMD folder, CSV file) pair, and kick off processing of the first."""
        def log(msg):
            self.root.after(0, lambda m=msg: self._batch_log(m))

        run_groups = []
        for dropped_path in self.folder_paths:
            run_groups.extend(self._discover_run_groups(dropped_path))
        if not run_groups:
            self.root.after(0, lambda: self._on_error(
                "No folder(s) with BMD images were found in or under the dropped folder(s)."))
            return

        log(f"Found {len(run_groups)} run folder(s):")
        for g in run_groups:
            bmd_names = ", ".join(os.path.basename(b) for b in g['bmd_folders'])
            purity_note = os.path.basename(g['purity_folder']) if g['purity_folder'] else "none found"
            log(f"  - {os.path.basename(g['run_folder'])}:  BMD=[{bmd_names}]  Purity={purity_note}")

        data_files = [p for p in self.csv_paths if not p.lower().endswith('.pdf')]
        dropped_pdfs = [p for p in self.csv_paths if p.lower().endswith('.pdf')]
        tasks = []
        for g in run_groups:
            group_files = list(data_files)
            if self._worksheets_wanted():
                group_files += self._worksheet_csvs_for(g, dropped_pdfs, log)
            for bmd_folder in g['bmd_folders']:
                for csv_path in group_files:
                    tasks.append({
                        'run_folder': g['run_folder'],
                        'bmd_folder': bmd_folder,
                        'purity_folder': g['purity_folder'],
                        'csv_path': csv_path,
                    })
        log(f"\n{len(tasks)} folder × CSV combination(s) to process.\n")
        if not tasks:
            self.root.after(0, lambda: self._on_error(
                "Nothing to process: no CSV/Excel files and no worksheet results."))
            return

        self.root.after(0, lambda: self._on_batch_scan_complete(tasks))

    def _worksheet_csvs_for(self, group, dropped_pdfs, log):
        """Read the worksheet PDFs for one run folder and return the CSVs
        written ('RunNNN - Worksheet MICs.csv' and 'RunNNN - Worksheet QC
        MICs.csv', in the run's 'Run NNN' output folder). PDFs dropped with the
        folder are used for their run; otherwise PDFs inside the run folder."""
        images = [os.path.join(b, f) for b in group['bmd_folders'] for f in os.listdir(b)
                  if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        run_num = None
        for p in images:
            m = re.search(r'Run\s*0*(\d+)', os.path.basename(p), re.IGNORECASE)
            if m:
                run_num = int(m.group(1))
                break
        if run_num is None:
            run_num = worksheet_reader.run_number_from_path(group['run_folder'])
        if run_num is None:
            log(f"  ! Worksheets: can't tell the run number of {os.path.basename(group['run_folder'])}")
            return []
        pdfs = [p for p in dropped_pdfs
                if worksheet_reader.run_number_from_path(os.path.dirname(p)) == run_num
                or worksheet_reader.run_number_from_path(p) == run_num]
        if not pdfs:
            for dirpath, dirs, files in os.walk(group['run_folder']):
                dirs[:] = [d for d in dirs if 'processed' not in d.lower()]
                for f in files:
                    if f.lower().endswith('.pdf'):
                        fm = re.search(r'run\s*#?\s*0*(\d+)', f, re.IGNORECASE)
                        if fm is None or int(fm.group(1)) == run_num:
                            pdfs.append(os.path.join(dirpath, f))
        if not pdfs:
            log(f"  Worksheets: no PDFs found for Run {run_num}.")
            return []
        pdfs = worksheet_reader.order_pdfs(pdfs)
        log(f"\n=== Reading {len(pdfs)} worksheet PDF(s) for Run {run_num} (oldest -> newest) ===")
        out_dir = os.path.join(self.output_folder or os.path.dirname(group['run_folder']),
                               f"Run {run_num:03d}")
        def progress(msg):
            self.root.after(0, lambda m=msg: self.status_var.set(f"Run {run_num}: {m}"))

        try:
            pos_map = worksheet_reader.position_map_from_images(images, run_num)
            paths, n_q = worksheet_reader.build_worksheet_csvs(
                run_num, pdfs, out_dir, use_api=self.use_claude.get(), log=log,
                position_map=pos_map, progress=progress,
                review=lambda reader: self._worksheet_review_gate(reader, run_num, log, progress))
        except Exception as e:
            import traceback
            log(f"  ! Worksheet reading failed for Run {run_num}: {e}")
            log(traceback.format_exc())
            return []
        for p in paths:
            log(f"  + {p}")
        if n_q:
            log(f"  {n_q} item(s) need a look: Run{run_num:03d} - Worksheet Review.csv")
        tag = f"Run{run_num:03d}"
        self._load_sheet_issues(run_num, os.path.join(out_dir, f"{tag} - Worksheet Review.csv"))
        self.ws_summaries.append({
            'run': run_num, 'out_dir': out_dir, 'questions': n_q,
            'review_csv': os.path.join(out_dir, f"{tag} - Worksheet Review.csv"),
            'colony_csv': os.path.join(out_dir, f"{tag} - Colony Counts.csv"),
            'mic_csvs': paths})
        return paths

    def _load_sheet_issues(self, run_num, review_csv):
        """Worksheet review items worth showing on the plate: a replicate whose
        value is 2+ dilutions off the others (a testing or data-capture problem)."""
        if not os.path.isfile(review_csv):
            return
        try:
            with open(review_csv, newline='', encoding='utf-8') as fh:
                for row in csv.DictReader(fh):
                    if not (row.get('issue') or '').startswith('replicate differs'):
                        continue
                    try:
                        pos = int(row.get('position') or '')
                    except ValueError:
                        continue
                    self.sheet_issues.setdefault((run_num, pos), []).append(
                        {'drug': row.get('item', ''), 'value': row.get('ocr_text', '')})
        except (OSError, csv.Error):
            pass

    def _on_main(self, fn):
        """Run fn on the Tk main thread (dialogs) from a worker thread; wait and
        return its result."""
        done = threading.Event()
        box = {}

        def run():
            try:
                box['v'] = fn()
            finally:
                done.set()
        self.root.after(0, run)
        done.wait()
        return box.get('v')

    def _worksheet_review_gate(self, reader, run_num, log, progress):
        """After the worksheets are read (worker thread): show how many cells are
        held and what asking Claude would cost, then settle them as chosen. No
        Claude call is made without this choice."""
        qs = reader.resolvable()
        n_log = len(reader.runsheet_pages)
        claude_ok = bool(self.use_claude.get()) and worksheet_reader._make_client() is not None
        reader.colony_allowed = False
        log(f"  Worksheets read: {len(reader.rows())} result(s) kept, {len(qs)} cell(s) held "
            f"({len(reader.questions) - len(qs)} other item(s) for the review CSV).")
        if not qs and not n_log:
            return
        n_claude = sum(reader.claude_can_settle(q) for q in qs)
        choice, colony = self._on_main(lambda: worksheet_review.ask_decision(
            self.root, run_num, len(qs), n_claude, n_log, claude_ok))
        reader.colony_allowed = bool(colony)
        if choice == 'claude':
            asked = [q for q in qs if reader.claude_can_settle(q)]
            n = reader.resolve_with_claude(asked, progress=progress)
            log(f"  Claude settled {n} of {len(asked)} held cell(s).")
            qs = reader.resolvable()
            if qs:
                choice, _ = self._on_main(lambda: worksheet_review.ask_decision(
                    self.root, run_num, len(qs), 0, 0, claude_ok, after_claude=True))
        if choice == 'review' and qs:
            progress(f"reviewing {len(qs)} held cell(s)…")
            n = self._on_main(lambda: worksheet_review.review(self.root, reader, qs))
            log(f"  Reviewed: {n} of {len(qs)} held cell(s) settled by hand.")
        left = len(reader.resolvable())
        if left:
            log(f"  {left} cell(s) left held -> Run{run_num:03d} - Worksheet Review.csv")

    def _on_batch_scan_complete(self, tasks):
        self.pipeline_tasks = tasks
        self.pipeline_task_idx = 0
        self.pipeline_output_dirs = set()
        self.qc_report_rows = []
        self.status_var.set(f"Starting batch: {len(tasks)} combination(s)…")
        self._run_next_pipeline_task()

    def _run_next_pipeline_task(self):
        if self.pipeline_task_idx >= len(self.pipeline_tasks):
            self._on_all_pipeline_done()
            return
        task = self.pipeline_tasks[self.pipeline_task_idx]
        n = len(self.pipeline_tasks)
        i = self.pipeline_task_idx
        run_name = os.path.basename(task['run_folder'])
        bmd_name = os.path.basename(task['bmd_folder'])
        csv_name = os.path.basename(task['csv_path'])
        self._current_task_label = f"{run_name}/{bmd_name} + {csv_name}"
        self._current_csv_path = task['csv_path']
        # A manually-selected purity folder (dedicated drop zone) overrides the
        # one auto-discovered for this run folder.
        self._current_purity_folder = self.purity_folder or task['purity_folder']
        self._batch_log(f"[{i + 1}/{n}] Scanning {self._current_task_label} …")
        self.status_var.set(f"[{i + 1}/{n}] Scanning {self._current_task_label}…")
        threading.Thread(target=self._scan_folder_worker,
                         args=(task['bmd_folder'], task['csv_path'], task['run_folder']),
                         daemon=True).start()

    def _advance_pipeline_task(self):
        self.pipeline_task_idx += 1
        self._run_next_pipeline_task()

    def _on_all_pipeline_done(self):
        n = len(self.pipeline_tasks)
        self._batch_log(f"\n=== All {n} folder × CSV combination(s) processed. ===")
        if self.pipeline_output_dirs:
            self._batch_log("Output folder(s):")
            for d in sorted(self.pipeline_output_dirs):
                self._batch_log(f"  - {d}")

        if self.qc_report_rows:
            import csv
            fieldnames = ['run', 'isolate', 'specid', 'pos', 'panel', 'output_file', 'image',
                          'antibiotic', 'lab_result', 'status', 'flag_reasons', 'notes',
                          'skips_above_mic', 'skips_below_mic', 'weak_wells_below_mic',
                          'mic_score', 'mic_brightness', 'gc_brightness', 'nc_brightness']
            by_top_dir = {}
            for row in self.qc_report_rows:
                by_top_dir.setdefault(row['top_output_dir'], []).append(row)
            self._batch_log("\nQC report(s) (samples processed + brightness flags per antibiotic):")
            for top_dir, rows in sorted(by_top_dir.items()):
                report_path = os.path.join(top_dir, "QC_Summary.csv")
                try:
                    with open(report_path, 'w', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        for row in rows:
                            writer.writerow({k: row.get(k, '') for k in fieldnames})
                    self._batch_log(f"  - {report_path}")
                except Exception as e:
                    self._batch_log(f"  ! Failed to write {report_path}: {e}")
            calls = [r for r in self.qc_report_rows if r.get('antibiotic')]
            n_flags = sum(1 for r in calls if r.get('status') == 'FLAG')
            n_orient = sum(1 for r in calls if r.get('status') == 'CHECK ORIENTATION')
            pct = f" ({100 * n_flags / len(calls):.1f}%)" if calls else ""
            self._batch_log(f"  {len(calls)} replicate/antibiotic call(s) checked: "
                            f"{n_flags} flagged for review{pct}, {n_orient} need an orientation check.")

        self.status_var.set(f"Done! {n} combination(s) processed.")
        self.run_btn.config(state="normal")
        self._show_run_summary()

    def _show_run_summary(self):
        """End-of-batch window: what came out, and one click to each file."""
        import csv as _csv
        if not (self.pipeline_output_dirs or self.ws_summaries):
            return
        win = tk.Toplevel(self.root)
        win.title("Batch summary")
        win.transient(self.root)
        tk.Label(win, text="Batch finished", font=("Arial", 12, "bold")).pack(anchor="w", padx=14, pady=(12, 6))

        def opener(path):
            return lambda: os.startfile(path) if os.path.exists(path) else messagebox.showinfo(
                "Not found", f"{os.path.basename(path)} wasn't written in this run.")

        def row(parent, text, path=None, button="Open"):
            f = tk.Frame(parent)
            f.pack(fill="x", padx=14, pady=2)
            tk.Label(f, text=text, anchor="w", justify="left").pack(side="left", fill="x", expand=True)
            if path:
                b = tk.Button(f, text=button, width=10, command=opener(path))
                b.pack(side="right")
                if not os.path.exists(path):
                    b.config(state="disabled")

        calls = [r for r in self.qc_report_rows if r.get('antibiotic')]
        flags = sum(r.get('status') == 'FLAG' for r in calls)
        by_top = sorted({r['top_output_dir'] for r in self.qc_report_rows})
        for s in self.ws_summaries:
            kept = 0
            for p in s['mic_csvs']:
                try:
                    with open(p, encoding='utf-8') as fh:
                        kept += sum(1 for _ in _csv.DictReader(fh))
                except OSError:
                    pass
            lf = tk.LabelFrame(win, text=f"Run {s['run']} worksheets", padx=6, pady=4)
            lf.pack(fill="x", padx=14, pady=4)
            row(lf, f"{kept} MIC result(s) read from the worksheets", s['mic_csvs'][0] if s['mic_csvs'] else None)
            row(lf, f"{s['questions']} item(s) still need a look", s['review_csv'])
            col_txt = "Colony counts (run log)"
            if os.path.exists(s['colony_csv']):
                with open(s['colony_csv'], encoding='utf-8') as fh:
                    cr = list(_csv.DictReader(fh))
                bad = sum(r['log_check'] not in ('OK', 'ROUNDED') for r in cr)
                col_txt = f"{len(cr)} colony count(s); {bad} where the count isn't the mean of the plates"
            row(lf, col_txt, s['colony_csv'])
        lf = tk.LabelFrame(win, text="BMD overlays", padx=6, pady=4)
        lf.pack(fill="x", padx=14, pady=4)
        pct = f" ({100 * flags / len(calls):.0f}%)" if calls else ""
        for top in by_top:
            row(lf, f"{len(calls)} MIC call(s) checked against the plate images; {flags} flagged{pct}",
                os.path.join(top, "QC_Summary.csv"))
            row(lf, f"Composites (overlays + purity plates): {top}", top, button="Folder")
        btns = tk.Frame(win)
        btns.pack(pady=(8, 12))
        tk.Button(btns, text="Composite gallery", width=18, bg="#4CAF50", fg="white",
                  command=self._show_gallery).pack(side="left", padx=6)
        tk.Button(btns, text="Close", width=12, command=win.destroy).pack(side="left", padx=6)

    def _show_gallery(self):
        """Thumbnails of this batch's composites; a red badge counts the MIC calls
        the brightness QC flagged on that composite. Click to open full size."""
        flagged = {}
        for r in self.qc_report_rows:
            if r.get('status') == 'FLAG' and r.get('output_file'):
                flagged[os.path.basename(r['output_file'])] = flagged.get(os.path.basename(r['output_file']), 0) + 1
        files = sorted(os.path.join(d, f) for d in self.pipeline_output_dirs if os.path.isdir(d)
                       for f in os.listdir(d) if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
        if not files:
            messagebox.showinfo("Gallery", "No composites were written in this batch.")
            return
        win = tk.Toplevel(self.root)
        win.title(f"Composites ({len(files)}; {sum(1 for f in files if os.path.basename(f) in flagged)} with flags)")
        win.geometry("1180x760")
        canvas = tk.Canvas(win, bg="#f4f4f4")
        sb = tk.Scrollbar(win, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg="#f4f4f4")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        win._thumbs = []
        cols = 4
        # flagged first, then by name
        files.sort(key=lambda f: (-flagged.get(os.path.basename(f), 0), os.path.basename(f)))
        for i, f in enumerate(files):
            try:
                im = Image.open(f)
                im.thumbnail((270, 200))
            except OSError:
                continue
            ph = ImageTk.PhotoImage(im)
            win._thumbs.append(ph)
            cell = tk.Frame(inner, bg="#f4f4f4", padx=6, pady=6)
            cell.grid(row=i // cols, column=i % cols, sticky="n")
            b = tk.Button(cell, image=ph, command=lambda p=f: os.startfile(p), relief="flat")
            b.pack()
            n = flagged.get(os.path.basename(f), 0)
            tk.Label(cell, text=(f"{n} flagged  " if n else "") + os.path.basename(f)[:42], bg="#f4f4f4",
                     fg="#c00" if n else "#333", font=("Arial", 9, "bold" if n else "normal"),
                     wraplength=270).pack()

    def _scan_folder_worker(self, folder_path, csv_path, run_folder):
        """Background: load one CSV, scan one BMD folder, validate, group by
        isolate + panel name. Skips (rather than errors) when this CSV simply
        doesn't match anything in this folder — expected when cross-producing
        multiple BMD folders with multiple CSVs (e.g. a QC CSV against a
        samples-only BMD folder)."""
        def log(msg):
            self.root.after(0, lambda m=msg: self._batch_log(m))

        try:
            df = load_csv_df(csv_path)
        except Exception as e:
            log(f"    ERROR: Failed to load CSV {os.path.basename(csv_path)}: {e}")
            self.root.after(0, self._advance_pipeline_task)
            return

        all_files = sorted(
            os.path.join(folder_path, f) for f in os.listdir(folder_path)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        )
        log(f"    Found {len(all_files)} image file(s).")

        if not all_files:
            log("    No image files found — skipping.")
            self.root.after(0, self._advance_pipeline_task)
            return

        valid = []
        skipped = []
        no_mic = []   # images with Isolate # but no CSV match → overlay only, no circles
        staged_dir = None
        for img_path in all_files:
            meta = get_csv_match(df, img_path)
            isolate_m = re.search(r'Isolate\s+(\d+)', os.path.basename(img_path), re.IGNORECASE)
            isolate_num = int(isolate_m.group(1)) if isolate_m else None
            if meta is None:
                if isolate_num is not None:
                    no_mic.append({'path': img_path, 'isolate': isolate_num})
                else:
                    skipped.append(os.path.basename(img_path))
                continue
            if meta['panel_name'] not in os.path.basename(img_path):
                # Photo named without its panel ("Run010 Pos006 Isolate 114.jpg"); the
                # panel came from the MIC data. Plate layout, breakpoints and QC ranges
                # are chosen from the file name, so work on a copy named with it.
                # The original file is not touched.
                if staged_dir is None:
                    staged_dir = tempfile.mkdtemp(prefix="bmd_panel_named_")
                base = os.path.basename(img_path)
                named = re.sub(r'(?i)(\s*)(Isolate\s)', rf' Panel {meta["panel_name"]} \2', base, count=1)
                if named == base:
                    stem, ext = os.path.splitext(base)
                    named = f"{stem} Panel {meta['panel_name']}{ext}"
                staged = os.path.join(staged_dir, _safe(named))
                shutil.copy2(img_path, staged)
                img_path = staged
            valid.append({'path': img_path, 'meta': meta, 'isolate': isolate_num})
        if staged_dir:
            log(f"    Panel taken from the MIC data for images named without it "
                f"(working copies in {staged_dir}).")

        if not valid:
            log(f"    No images matched {os.path.basename(csv_path)} in this folder — skipping.")
            self.root.after(0, self._advance_pipeline_task)
            return

        if skipped:
            log(f"    Skipped {len(skipped)} image(s) with no CSV match and no Isolate #:")
            for name in skipped:
                log(f"      - {name}")

        # Build lookup: isolate_num → list of overlay-only images
        no_mic_by_isolate: dict = {}
        for item in no_mic:
            no_mic_by_isolate.setdefault(item['isolate'], []).append(item)

        # Group by (isolate, panel_name) — separate composite per panel layout per isolate
        groups_dict = {}
        for item in valid:
            isolate_key = item['isolate'] if item['isolate'] is not None else item['path']
            panel_key = item['meta']['panel_name']
            key = (isolate_key, panel_key)
            groups_dict.setdefault(key, []).append(item)

        # Sort: numeric isolate keys first (by isolate then panel), then path keys
        def sort_key(k):
            isolate_key, panel_key = k
            if isinstance(isolate_key, int):
                return (0, isolate_key, panel_key)
            return (1, str(isolate_key), panel_key)

        sorted_groups = []
        for key in sorted(groups_dict, key=sort_key):
            isolate_key, panel_key = key
            imgs = sorted(groups_dict[key], key=lambda x: x['meta']['pos'])[:4]
            if isinstance(isolate_key, int):
                overlay_only = [
                    i for i in no_mic_by_isolate.get(isolate_key, [])
                    if panel_key in os.path.basename(i['path'])
                ]
            else:
                overlay_only = []
            sorted_groups.append({
                'isolate': isolate_key if isinstance(isolate_key, int) else None,
                'panel_name': panel_key,
                'images': imgs,
                'overlay_only': overlay_only,
            })

        # Images with no row in this CSV are rendered overlay-only only when they
        # belong to an isolate + panel group that this CSV does have; the rest
        # are left for the other CSV's pass (e.g. patient images during the QC pass).
        attached = [i for g in sorted_groups for i in g['overlay_only']]
        if attached:
            log(f"    {len(attached)} image(s) with no row in this CSV will be rendered overlay-only "
                f"with their isolate's group:"
                + "".join(f"\n      - {os.path.basename(i['path'])}" for i in attached))
        if len(no_mic) > len(attached):
            log(f"    {len(no_mic) - len(attached)} image(s) are not in this CSV and have no group "
                f"here (left for the other CSV's pass).")

        run_num = valid[0]['meta']['run']
        csv_name = os.path.basename(csv_path)
        suffix = "QC Processed" if "QC" in csv_name.upper() else "Processed"
        # New run output folder ("Run 127") is created as a sibling of the
        # dropped run folder, not nested inside it — unless an explicit
        # Output Folder override is set, in which case that's used instead.
        # The subfolder inside it keeps the original "Run127 - Processed" style.
        run_output_base = self.output_folder or os.path.dirname(run_folder)
        output_dir = os.path.join(run_output_base, f"Run {run_num:03d}",
                                   f"Run{run_num:03d} - {suffix}")
        os.makedirs(output_dir, exist_ok=True)

        self.root.after(0, lambda: self._on_scan_complete(sorted_groups, output_dir))

    def _on_scan_complete(self, groups, output_dir):
        self.batch_groups = groups
        self.batch_idx = 0
        self.batch_output_dir = output_dir
        n = len(groups)
        self._batch_log(f"    Found {n} group(s) to process (grouped by isolate + panel).")
        self._batch_log(f"    Output directory: {output_dir}\n")
        self._process_next_batch_group()

    def _process_next_batch_group(self):
        if self.batch_idx >= len(self.batch_groups):
            self._on_task_complete()
            return
        group = self.batch_groups[self.batch_idx]
        idx = self.batch_idx
        n = len(self.batch_groups)
        isolate_label = f"Isolate {group['isolate']}" if group['isolate'] else "no isolate#"
        panel_name = group['panel_name']
        n_overlay = len(group.get('overlay_only', []))
        overlay_note = f" + {n_overlay} overlay-only" if n_overlay else ""
        self._batch_log(f"[{idx + 1}/{n}] {isolate_label} — {panel_name} "
                        f"({len(group['images'])} image(s){overlay_note})")
        self.status_var.set(f"[{idx + 1}/{n}] Processing {isolate_label} — {panel_name}…")
        threading.Thread(target=self._batch_group_worker,
                         args=(group,), daemon=True).start()

    def _batch_group_worker(self, group):
        """Background: auto-flip + detect + render each image in group, combine, save."""
        import cv2

        def log(msg):
            self.root.after(0, lambda m=msg: self._batch_log(m))

        rendered = []
        group_metadata = None   # csv_metadata from first successful valid render
        image_qc = []   # one entry per replicate image: its position + per-antibiotic QC
        group_issues = set()    # issue numbers marked on this group's plates (legend)
        for item in group['images']:
            img_path = item['path']
            name = os.path.basename(img_path)
            try:
                # Auto-flip
                raw = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                should_flip, *_ = detect_flip_by_brightness(raw)
                if "STA_24hr" in name:
                    should_flip = False

                def detect(flip):
                    d = compute_grid(img_path, flip=flip)
                    if d is None:
                        return None, 0, 0, 0.0
                    tilt = d['tilt_info']['angle_deg'] if d.get('tilt_info') else 0.0
                    ox, oy = snap_grid_to_circles(
                        d['row_positions'], d['col_positions'],
                        d['row_spacing'], d['col_spacing'],
                        d.get('all_detected_circles', []), angle_deg=tilt)
                    return d, ox, oy, tilt

                # Grid detection, snapped to detected circles
                data, snap_ox, snap_oy, tilt_angle = detect(should_flip)
                if data is None:
                    log(f"    ! Grid detection failed: {name}")
                    continue

                # Brightness-based QC: does each antibiotic's called MIC fit the
                # growth pattern across its concentration series, scored on the
                # plate's own GC/NC? Run before rendering so a wrong auto-flip
                # (GC/NC landing on the wrong wells) can be retried the other way.
                qc = {}
                mic_cells = gt_cells = column_labels = None
                try:
                    mic_cells, gt_cells, column_labels, _ = load_mic_data(self._current_csv_path, img_path)

                    def run_qc(d, ox, oy, tilt):
                        if not column_labels or mic_cells is None:
                            return {}
                        return analyze_mic_brightness_qc(
                            d['gray'], d['row_positions'], d['col_positions'],
                            d['col_spacing'], ox, oy, tilt, column_labels, mic_cells,
                            gt_cells=gt_cells, panel_name=group['panel_name'])

                    qc = run_qc(data, snap_ox, snap_oy, tilt_angle)
                    if qc and not any(r['orientation_ok'] for r in qc.values()) and "STA_24hr" not in name:
                        alt = detect(not should_flip)
                        alt_qc = run_qc(*alt) if alt[0] is not None else {}
                        if alt_qc and all(r['orientation_ok'] for r in alt_qc.values()):
                            log(f"    Auto-flip corrected: GC/NC only fit with flip="
                                f"{not should_flip} ({name})")
                            should_flip = not should_flip
                            data, snap_ox, snap_oy, tilt_angle = alt
                            qc = alt_qc
                        else:
                            log(f"    ! CHECK ORIENTATION: GC/NC don't look right either way ({name})")
                except Exception as e:
                    log(f"    ! Brightness QC error for {name}: {e}")

                # Render with snapped offset; capture metadata for overlay-only header use
                base, ext = os.path.splitext(name)
                tmp = os.path.join(tempfile.gettempdir(), f"batch_{base}{ext}")
                sheet_issues = self.sheet_issues.get((item['meta']['run'], item['meta']['pos']), [])
                _, meta_result = render_final(img_path, tmp, data, snap_ox, snap_oy, tilt_angle,
                                              csv_path=self._current_csv_path, was_flipped=should_flip,
                                              qc_results=qc, sheet_issues=sheet_issues,
                                              issues_out=group_issues)
                if meta_result and group_metadata is None:
                    group_metadata = meta_result
                rendered.append(tmp)

                calls = mic_call_text(column_labels, mic_cells, gt_cells) if column_labels else {}
                image_qc.append({'image': name, 'pos': item['meta']['pos'],
                                 'specid': item['meta'].get('specid', ''), 'qc': qc, 'calls': calls})
                for ab_name in sorted(qc):
                    r = qc[ab_name]
                    if r['status'] == 'NO CALL':
                        continue
                    why = "; ".join(r['reasons'] + r['notes'])
                    log(f"    QC Pos{item['meta']['pos']:03d} [{ab_name} {calls.get(ab_name, '')}]: "
                        f"{r['status']}  MIC score="
                        f"{'-' if r['mic_score'] is None else format(r['mic_score'], '.2f')}  "
                        f"skips above/below={r['skips_above']}/{r['skips_below']}"
                        + (f"  ({why})" if why else ""))
            except Exception as e:
                import traceback
                log(f"    ! Error processing {name}: {e}")
                log(traceback.format_exc())

        # Render overlay-only images (no CSV match → no MIC circles, header from group)
        for item in group.get('overlay_only', []):
            img_path = item['path']
            name = os.path.basename(img_path)
            try:
                raw = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                should_flip, *_ = detect_flip_by_brightness(raw)
                if "STA_24hr" in name:
                    should_flip = False

                data = compute_grid(img_path, flip=should_flip)
                if data is None:
                    log(f"    ! Grid detection failed (overlay-only): {name}")
                    continue

                tilt_angle = data['tilt_info']['angle_deg'] if data.get('tilt_info') else 0.0
                snap_ox, snap_oy = snap_grid_to_circles(
                    data['row_positions'], data['col_positions'],
                    data['row_spacing'], data['col_spacing'],
                    data.get('all_detected_circles', []),
                    angle_deg=tilt_angle,
                )

                # Build header metadata from the group, substituting this image's position
                overlay_meta = None
                if group_metadata:
                    overlay_meta = dict(group_metadata)
                    pos_m = re.search(r'Pos(\d+)', name, re.IGNORECASE)
                    if pos_m:
                        overlay_meta['RUNPOSITION'] = int(pos_m.group(1))

                base, ext = os.path.splitext(name)
                tmp = os.path.join(tempfile.gettempdir(), f"batch_overlay_{base}{ext}")
                render_final(img_path, tmp, data, snap_ox, snap_oy, tilt_angle,
                             csv_path=None, was_flipped=should_flip,
                             override_metadata=overlay_meta)
                rendered.append(tmp)
                log(f"    + Overlay-only: {name}")
            except Exception as e:
                import traceback
                log(f"    ! Error processing overlay-only {name}: {e}")
                log(traceback.format_exc())

        if not rendered:
            result = (None, "No images rendered successfully in this group")
        else:
            try:
                imgs = group['images']
                first_meta = imgs[0]['meta']

                # Collect all unique SPECIDs across all positions in this group
                # (handles ACIN Supp where one image spans multiple positions/isolates)
                all_specids_raw = first_meta.get('specids') or [first_meta['specid']]
                seen_s = set()
                unique_specids = [s for s in all_specids_raw
                                  if not (s in seen_s or seen_s.add(s))]

                # Collect positions from all images in group (valid + overlay-only)
                all_positions = list(first_meta.get('pos_numbers') or [
                    item['meta']['pos'] for item in imgs
                ])
                for item in group.get('overlay_only', []):
                    pos_m = re.search(r'Pos(\d+)', os.path.basename(item['path']), re.IGNORECASE)
                    if pos_m:
                        p = int(pos_m.group(1))
                        if p not in all_positions:
                            all_positions.append(p)

                # Add purity plate image(s) for all unique SPECIDs
                paths_for_composite = rendered
                if self._current_purity_folder:
                    purity_paths = []
                    seen_path = set()
                    for sid in (unique_specids or ['']):
                        for p in self._find_purity_images(sid, self._current_purity_folder,
                                                          isolate=group['isolate']):
                            if p not in seen_path:
                                purity_paths.append(p)
                                seen_path.add(p)
                    if purity_paths:
                        paths_for_composite = rendered[:3] + purity_paths
                        for pp in purity_paths:
                            log(f"    + Purity image: {os.path.basename(pp)}")
                composite = make_composite(paths_for_composite)
                composite = draw_issue_legend(composite, group_issues,
                                              qc_ran=any(iq['qc'] for iq in image_qc))
                # Build output filename with all unique SPECIDs
                fname = build_output_fname(
                    unique_specids[0],
                    first_meta['run'],
                    all_positions,
                    group['panel_name'],
                    specids=unique_specids,
                    isolate=group['isolate'],
                )
                out_path = os.path.join(self.batch_output_dir, fname)
                composite.save(out_path, quality=95)

                # Record this sample (and any per-antibiotic brightness QC
                # flags) in the batch report written out at the end of the run.
                top_output_dir = os.path.dirname(self.batch_output_dir)
                report_base = {
                    'run': first_meta['run'],
                    'isolate': group['isolate'] if group['isolate'] is not None else '',
                    'panel': group['panel_name'],
                    'output_file': fname,
                    'top_output_dir': top_output_dir,
                }
                # One row per replicate image x antibiotic (every replicate,
                # not just the last one processed).
                ab_rows = []
                for iq in image_qc:
                    for ab_name, r in sorted(iq['qc'].items()):
                        if r['status'] == 'NO CALL':
                            continue
                        ab_rows.append({
                            **report_base, 'pos': iq['pos'], 'specid': iq['specid'],
                            'image': iq['image'], 'antibiotic': ab_name,
                            'lab_result': iq['calls'].get(ab_name, ''),
                            'status': r['status'],
                            'flag_reasons': "; ".join(r['reasons']),
                            'notes': "; ".join(r['notes']),
                            'skips_above_mic': r['skips_above'],
                            'skips_below_mic': r['skips_below'],
                            'weak_wells_below_mic': r['weak_below'],
                            'mic_score': '' if r['mic_score'] is None else r['mic_score'],
                            'mic_brightness': '' if r['mic_brightness'] is None else round(r['mic_brightness'], 1),
                            'gc_brightness': round(r['gc_brightness'], 1),
                            'nc_brightness': round(r['nc_brightness'], 1),
                        })
                if ab_rows:
                    self.qc_report_rows.extend(ab_rows)
                else:
                    self.qc_report_rows.append({**report_base, 'antibiotic': '',
                                                'status': 'no brightness QC'})

                result = (out_path, None)
            except Exception as e:
                result = (None, str(e))

        self.root.after(0, lambda r=result: self._on_batch_group_done(r))

    def _on_batch_group_done(self, result):
        out_path, error = result
        if error:
            self._batch_log(f"    ERROR: {error}")
        else:
            self._batch_log(f"    \u2713 Saved: {os.path.basename(out_path)}")
            self.pipeline_output_dirs.add(self.batch_output_dir)
        self.batch_idx += 1
        self._process_next_batch_group()

    def _on_task_complete(self):
        n = len(self.batch_groups)
        self._batch_log(f"    {n}/{n} group(s) processed for this combination.\n")
        self._advance_pipeline_task()

    # -----------------------------------------------------------------------
    # Batch log helpers (must be called from main thread)
    # -----------------------------------------------------------------------
    def _batch_log(self, msg):
        self.log_text.config(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _batch_log_clear(self):
        self.log_text.config(state="normal")
        self.log_text.delete(1.0, "end")
        self.log_text.config(state="disabled")

    # -----------------------------------------------------------------------
    # Error handler
    # -----------------------------------------------------------------------
    def _on_error(self, msg):
        self.status_var.set(f"Error: {msg}")
        self.run_btn.config(state="normal")
        messagebox.showerror("Processing Error", msg)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = SmartGridApp()
    app.run()
