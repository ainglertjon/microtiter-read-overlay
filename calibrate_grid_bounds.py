"""
calibrate_grid_bounds.py
------------------------
Manually calibrate where the well grid sits relative to the content border
across a set of plate images.

Usage:
    python calibrate_grid_bounds.py
    # or pass the image folder as first argument:
    python calibrate_grid_bounds.py "C:/path/to/images"

Interaction
-----------
For each image you will be asked to click two corners of the well area:
  Click 1 — top-left corner of the outermost wells
  Click 2 — bottom-right corner of the outermost wells

The tool records the offsets from the detected content border to those corners
as fractions of content width/height, then averages them across all images.

Output
------
grid_calibration.json  (written next to this script)

    {
        "n_images":       <int>,
        "avg_left_frac":  <float>,   # wells_left   - content_left   / content_width
        "avg_top_frac":   <float>,   # wells_top    - content_top    / content_height
        "avg_right_frac": <float>,   # content_right - wells_right   / content_width
        "avg_bottom_frac":<float>,   # content_bottom - wells_bottom / content_height
        "std_*":          <float>,   # standard deviations
        "measurements":   [...]      # per-image details
    }
"""

import os
import sys
import json
import numpy as np
from PIL import Image, ImageOps
import tkinter as tk
from tkinter import messagebox

# ---------------------------------------------------------------------------
# Content-border detection (mirrors add_smart_grid.get_content_bounds)
# ---------------------------------------------------------------------------
BLACK_THRESHOLD    = 20
MIN_CONTENT_FRAC   = 0.05

def get_content_bounds(arr):
    """Return (xmin, ymin, xmax, ymax) of the non-black content area."""
    if arr.ndim == 3:
        mask = np.any(arr > BLACK_THRESHOLD, axis=2)
    else:
        mask = arr > BLACK_THRESHOLD
    h, w = mask.shape[:2]
    row_content = mask.sum(axis=1) / w >= MIN_CONTENT_FRAC
    col_content = mask.sum(axis=0) / h >= MIN_CONTENT_FRAC
    if not row_content.any():
        return 0, 0, w, h
    ymin = int(np.argmax(row_content))
    ymax = int(len(row_content) - np.argmax(row_content[::-1]) - 1)
    xmin = int(np.argmax(col_content))
    xmax = int(len(col_content) - np.argmax(col_content[::-1]) - 1)
    return xmin, ymin, xmax, ymax


# ---------------------------------------------------------------------------
# Helper: collect image paths from a folder
# ---------------------------------------------------------------------------
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

def collect_images(folder):
    paths = []
    for fname in sorted(os.listdir(folder)):
        if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
            paths.append(os.path.join(folder, fname))
    return paths


# ---------------------------------------------------------------------------
# Main calibration window
# ---------------------------------------------------------------------------
class CalibrationApp(tk.Tk):
    MAX_W = 1300
    MAX_H = 860

    def __init__(self, image_paths):
        super().__init__()
        self.title("Grid Bounds Calibration")
        self.resizable(False, False)

        self.image_paths = image_paths
        self.idx          = 0          # current image index
        self.measurements = []         # list of per-image dicts
        self.clicks       = []         # [(disp_x, disp_y), ...]  up to 2

        # ── toolbar ─────────────────────────────────────────────────────────
        tb = tk.Frame(self, bg="#2b2b2b")
        tb.pack(fill="x")

        self.lbl_progress = tk.Label(tb, text="", font=("Consolas", 10),
                                     bg="#2b2b2b", fg="white")
        self.lbl_progress.pack(side="left", padx=10)

        tk.Button(tb, text="Skip",    width=8,  command=self._skip).pack(side="right", padx=4, pady=4)
        tk.Button(tb, text="Redo",    width=8,  command=self._redo).pack(side="right", padx=4)
        self.btn_confirm = tk.Button(tb, text="Confirm", width=8,
                                     font=("Arial", 10, "bold"),
                                     bg="#4CAF50", fg="white",
                                     state="disabled", command=self._confirm)
        self.btn_confirm.pack(side="right", padx=4)
        tk.Button(tb, text="Done (finish early)", command=self._finish).pack(side="right", padx=12)

        # ── canvas ──────────────────────────────────────────────────────────
        self.canvas = tk.Canvas(self, bg="black",
                                highlightthickness=0,
                                width=self.MAX_W, height=self.MAX_H)
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_click)

        # ── status bar ──────────────────────────────────────────────────────
        self.lbl_status = tk.Label(self, text="", font=("Consolas", 10),
                                   anchor="w", bg="#1e1e1e", fg="#d4d4d4")
        self.lbl_status.pack(fill="x", padx=6, pady=(2, 4))

        self._load_image()

    # ── image loading ────────────────────────────────────────────────────────

    def _load_image(self):
        """Load and display the current image."""
        if self.idx >= len(self.image_paths):
            self._finish()
            return

        path = self.image_paths[self.idx]
        pil = Image.open(path)
        pil = ImageOps.exif_transpose(pil)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")

        self._arr       = np.array(pil)
        self._orig_size = pil.size          # (w, h)
        self._cb        = get_content_bounds(self._arr)  # (xmin,ymin,xmax,ymax)

        # Scale to fit canvas
        ow, oh   = pil.size
        self.scale = min(self.MAX_W / ow, self.MAX_H / oh, 1.0)
        dw = int(ow * self.scale)
        dh = int(oh * self.scale)
        self.canvas.config(width=dw, height=dh)

        disp = pil.resize((dw, dh), Image.LANCZOS)
        from PIL import ImageTk
        self._tk_img = ImageTk.PhotoImage(disp)

        self.clicks = []
        self.btn_confirm.config(state="disabled")
        self._redraw()

        name = os.path.basename(path)
        self.lbl_progress.config(
            text=f"Image {self.idx + 1} / {len(self.image_paths)}  —  {name}"
        )
        self._set_status("Click the TOP-LEFT corner of the outermost wells")

    # ── drawing ──────────────────────────────────────────────────────────────

    def _redraw(self):
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._tk_img)

        # Content border
        s = self.scale
        cx0, cy0, cx1, cy1 = self._cb
        self.canvas.create_rectangle(
            cx0 * s, cy0 * s, cx1 * s, cy1 * s,
            outline="cyan", width=2, dash=(10, 5), tags="overlay"
        )
        self.canvas.create_text(
            cx0 * s + 4, cy0 * s + 4, anchor="nw",
            text=f"content  ({cx0},{cy0})→({cx1},{cy1})",
            fill="cyan", font=("Consolas", 8), tags="overlay"
        )

        # Clicked points
        for i, (px, py) in enumerate(self.clicks):
            r = 5
            color = "#ff4444" if i == 0 else "#ff9900"
            self.canvas.create_oval(px - r, py - r, px + r, py + r,
                                    fill=color, outline="white", width=1,
                                    tags="overlay")
            label = "TL" if i == 0 else "BR"
            self.canvas.create_text(px + 8, py - 8, anchor="sw",
                                    text=label, fill=color,
                                    font=("Consolas", 9, "bold"), tags="overlay")

        # Well rectangle (after 2 clicks)
        if len(self.clicks) == 2:
            x0, y0 = self.clicks[0]
            x1, y1 = self.clicks[1]
            self.canvas.create_rectangle(
                min(x0, x1), min(y0, y1),
                max(x0, x1), max(y0, y1),
                outline="#ff9900", width=2, tags="overlay"
            )
            # Show measurements
            wx0 = min(x0, x1) / s;  wy0 = min(y0, y1) / s
            wx1 = max(x0, x1) / s;  wy1 = max(y0, y1) / s
            cxmin, cymin, cxmax, cymax = self._cb
            cw = cxmax - cxmin;  ch = cymax - cymin
            lf = (wx0 - cxmin) / cw
            tf = (wy0 - cymin) / ch
            rf = (cxmax - wx1)  / cw
            bf = (cymax - wy1)  / ch
            self.canvas.create_text(
                (min(x0,x1) + max(x0,x1)) / 2,
                min(y0, y1) - 6,
                text=f"L:{lf:.3f}  T:{tf:.3f}  R:{rf:.3f}  B:{bf:.3f}",
                fill="#ff9900", font=("Consolas", 9), tags="overlay"
            )

    # ── event handlers ───────────────────────────────────────────────────────

    def _on_click(self, event):
        if len(self.clicks) >= 2:
            return
        self.clicks.append((event.x, event.y))
        self._redraw()
        if len(self.clicks) == 1:
            self._set_status("Click the BOTTOM-RIGHT corner of the outermost wells")
        elif len(self.clicks) == 2:
            self.btn_confirm.config(state="normal")
            self._set_status(
                "Rectangle looks correct? Press Confirm to save, Redo to retry, Skip to skip this image."
            )

    def _confirm(self):
        """Store measurement and advance to next image."""
        if len(self.clicks) < 2:
            return
        s  = self.scale
        x0 = min(self.clicks[0][0], self.clicks[1][0]) / s
        y0 = min(self.clicks[0][1], self.clicks[1][1]) / s
        x1 = max(self.clicks[0][0], self.clicks[1][0]) / s
        y1 = max(self.clicks[0][1], self.clicks[1][1]) / s

        cxmin, cymin, cxmax, cymax = self._cb
        cw = cxmax - cxmin
        ch = cymax - cymin

        m = {
            "image":          os.path.basename(self.image_paths[self.idx]),
            "content":        list(self._cb),
            "wells_px":       [x0, y0, x1, y1],
            "left_frac":      (x0 - cxmin) / cw,
            "top_frac":       (y0 - cymin) / ch,
            "right_frac":     (cxmax - x1)  / cw,
            "bottom_frac":    (cymax - y1)  / ch,
        }
        self.measurements.append(m)
        print(f"  Saved: L={m['left_frac']:.3f}  T={m['top_frac']:.3f}"
              f"  R={m['right_frac']:.3f}  B={m['bottom_frac']:.3f}")
        self.idx += 1
        self._load_image()

    def _redo(self):
        self.clicks = []
        self.btn_confirm.config(state="disabled")
        self._redraw()
        self._set_status("Click the TOP-LEFT corner of the outermost wells")

    def _skip(self):
        print(f"  Skipped: {os.path.basename(self.image_paths[self.idx])}")
        self.idx += 1
        self._load_image()

    def _set_status(self, msg):
        self.lbl_status.config(text=f"  {msg}")

    # ── finish / results ─────────────────────────────────────────────────────

    def _finish(self):
        if not self.measurements:
            messagebox.showinfo("Calibration", "No measurements recorded. Exiting.")
            self.destroy()
            return

        lf = [m["left_frac"]   for m in self.measurements]
        tf = [m["top_frac"]    for m in self.measurements]
        rf = [m["right_frac"]  for m in self.measurements]
        bf = [m["bottom_frac"] for m in self.measurements]

        result = {
            "n_images":        len(self.measurements),
            "avg_left_frac":   float(np.mean(lf)),
            "avg_top_frac":    float(np.mean(tf)),
            "avg_right_frac":  float(np.mean(rf)),
            "avg_bottom_frac": float(np.mean(bf)),
            "std_left_frac":   float(np.std(lf)),
            "std_top_frac":    float(np.std(tf)),
            "std_right_frac":  float(np.std(rf)),
            "std_bottom_frac": float(np.std(bf)),
            "measurements":    self.measurements,
        }

        out_path = os.path.join(os.path.dirname(__file__), "grid_calibration.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        summary = (
            f"Calibration complete — {result['n_images']} images measured.\n\n"
            f"  Left  offset: {result['avg_left_frac']:.4f}  ± {result['std_left_frac']:.4f}\n"
            f"  Top   offset: {result['avg_top_frac']:.4f}  ± {result['std_top_frac']:.4f}\n"
            f"  Right offset: {result['avg_right_frac']:.4f}  ± {result['std_right_frac']:.4f}\n"
            f"  Bottom offset:{result['avg_bottom_frac']:.4f}  ± {result['std_bottom_frac']:.4f}\n\n"
            f"Saved to:\n{out_path}"
        )
        print("\n" + summary)
        messagebox.showinfo("Calibration Complete", summary)
        self.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python calibrate_grid_bounds.py FOLDER_OF_BMD_IMAGES")
        sys.exit(1)
    folder = sys.argv[1]

    if not os.path.isdir(folder):
        print(f"Error: folder not found: {folder}")
        sys.exit(1)

    paths = collect_images(folder)
    if not paths:
        print(f"No images found in: {folder}")
        sys.exit(1)

    print(f"Found {len(paths)} images in:\n  {folder}\n")
    app = CalibrationApp(paths)
    app.mainloop()
