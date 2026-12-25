# microtiter-read-overlay

**Reads broth microdilution (BMD) worksheets and microtiter plate photos, and shows which MIC calls need a second look.**

In antimicrobial susceptibility testing, a lab reads each 96-well plate, records the minimum inhibitory concentration (MIC) for every drug on a paper worksheet, and photographs the plate. Checking that the recorded MICs match the plates, and that only approved results are reported, is slow work done by hand.

**[Try the demo in your browser](https://ainglertjon.github.io/microtiter-read-overlay/)**: click through a saved sample run, with nothing to install.

![The same 96-well plate twice: the original photo, and the overlay with the grid, green rings on the recorded MICs and orange corners on three calls to check](docs/img/plate-before-after.jpg)

*A plate photo and its overlay. Green rings are the MICs recorded on the worksheet. Orange corners mark three calls to check, because the next well down shows almost no growth.*

This tool does the repetitive part and keeps a person in charge of the doubtful cases:

1. **Reads the scanned worksheets** with local OCR (Tesseract). A result is kept only when two independent reads agree, the value is a legal two-fold dilution for that drug's range, the replicate's Status is ticked *Approved* and *Do Not Send* is empty.
2. **Holds back anything doubtful** instead of guessing, for example:
   - a `>` or `<=` that one read saw and the other didn't;
   - a top-of-range value that could be missing its `>`;
   - two ticked status boxes (a correction);
   - a Do Not Send box it can't find.
3. **Lets you choose how held cells are settled.** A dialog shows how many there are and what asking Claude would cost, then:
   - **Review myself:** a review window shows each cell's row from the scan with the cell outlined. Enter accepts, typing corrects, A/R/D sets a status.
   - **Ask Claude:** each cell is sent as a cropped image of the drug labels plus that one replicate's columns.
   - **Leave for later:** cells go to a review CSV.
4. **Reads handwritten colony counts** from the run log with Claude (for example `55/59 → 57`), then checks in code that each count is the mean of its plate counts.
5. **Draws the well grid on each plate photo**, marks the MIC calls and breakpoints, and scores every well's brightness against the growth and negative controls. Calls that don't fit the plate are flagged: a clear well below the MIC, trailing growth, skipped wells, or an MIC well that looks like growth.
6. **Builds one composite per isolate:** the replicate overlays plus its purity plate photo, with a `QC_Summary.csv` of every check and a gallery that shows the flagged composites first.

![The review window: a scanned worksheet row with the held cell outlined in red, why it was held, and a box to type the result](docs/img/review-window.png)

*The review window, on a cell the local reader couldn't settle.*

![Three plate overlays and a purity plate photo for one isolate, with a legend of the issues found](docs/img/composite.jpg)

*The composite for one isolate: three replicates and the purity plate.*

## Reading the overlay flags

When a call has an issue, the bottom-right corner of its MIC well's grid square is filled in. Nothing is drawn over the well itself. The colour says which issue it is. If one well has more than one issue, the next issue fills the bottom-left corner, then the top-right. On a `>` call the marker goes on the top well of the range.

A legend at the bottom of each composite lists only the issue types found on that isolate's plates. If there are none, it says "Brightness QC: no issues", or "not run" when the controls couldn't be scored.

| # | Corner colour | Kind | Meaning |
|---|---|---|---|
| 1 | Red `#E6194B` | Flag | MIC well looks like growth |
| 2 | Orange `#F58230` | Flag | Well below the MIC looks clear: the call may be too high |
| 3 | Yellow `#FFE119` | Flag | Top well looks clear on a `>` call: the call may be too high |
| 4 | Magenta `#F032E6` | Flag | 2+ wells above the MIC show growth (skips) |
| 5 | Purple `#911EB4` | Flag | 2+ skipped (clear) wells below the MIC |
| 6 | Cyan `#46F0F0` | Flag | Trailing: 2+ weak-growth wells directly below the MIC |
| 7 | White `#FFFFFF` | Flag | Growth and negative controls don't fit: check the plate orientation. This one is a small corner on the outside of the whole grid, not on a well. |
| 8 | Pink `#FABED4` | Note | 1 well above the MIC shows growth (1 skip allowed) |
| 9 | Lavender `#C8AAFF` | Note | 1 skipped well below the MIC (1 skip allowed) |
| 10 | Teal `#009696` | Note | Trailing below the MIC, expected for this drug |
| 11 | Brown `#AA6E28` | Worksheet | This replicate differs from the others by 2+ dilutions, so its value was held back |

- **Flags (1–7)** mean a person should look at the plate before the call is used.
- **Notes (8–10)** are within what the method allows. They are shown so a reviewer knows the plate wasn't perfectly clean.
- **Worksheet (11)** comes from the worksheet reader, not the plate image. It points to a testing or data-capture problem.

In the grid-alignment and MIC-selection windows, the small yellow squares on the wells are the areas whose brightness is scored.

## Results on the demo run

These figures are from the full simulated run that the demo sample comes from: 113 plate photos and 78 worksheet pages.

| | |
|---|---|
| Results kept by local OCR alone | 340, with **0 wrong** in a hand check of 137 values and 25 statuses |
| Held cells settled by Claude | 172 of 176 |
| Approved values checked by hand after Claude | 92 of 92 correct |
| Handwritten colony counts | 16 of 16 read correctly, all consistent with their plate counts |
| MIC calls checked against plate images | 408, of which 54 (13%) were flagged for a person to look at |

The aim is not to remove the reviewer. It's to make *"review only what's flagged"* safe: the tool would rather hold a cell than pass a wrong value.

## Getting started

Requirements:
- Python 3.10+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), installed at `%LOCALAPPDATA%\Programs\Tesseract-OCR` or `C:\Program Files\Tesseract-OCR`
- Windows, for the desktop GUI (Tkinter)

```bash
pip install -r requirements.txt
python smart_grid_gui.py
```

In the window, drop `demo/Run 10` onto the top box and tick **Read MICs from the worksheet PDFs**. Then press **Run Smart Grid**.

Claude is optional. To use it, set an API key before starting:

```powershell
setx ANTHROPIC_API_KEY "sk-ant-..."   # then open a new terminal
```

Without a key, held cells go to the review window or the review CSV, and the colony counts are skipped.

**Step by step (file mode):** drop up to four plate photos instead of a folder. Each image goes through:
1. a flip check (Tab flips, Enter confirms);
2. grid alignment (the keyboard nudges and rotates the grid until the dots sit on the wells);
3. MIC selection (left-click adds a call, right-click removes one);
4. a review of the composite before saving.

**Worksheets only, from the command line:**

```bash
python worksheet_reader.py 10 "demo/Run 10/Run 10 combined.pdf" --images "demo/Run 10" --out-dir out --no-api
```

## Demo data

`demo/Run 10/` is a small sample of one run:
- the run log (5 pages, with the handwritten colony counts);
- worksheets for 2 QC strains and 3 isolates (one Approved, two marked Repeat);
- their plate photos and purity plate photos.

Everything in the demo is simulated. I prepared the samples, plates, photos and worksheets myself for this project; no real study, patient, lab or sponsor records are included. Labels such as `DEMO-01`, "Lab Tech" and "Sponsor" are placeholders, and `ACB` is the organism code for the *Acinetobacter baumannii-calcoaceticus* complex.

## Files

```
smart_grid_gui.py         desktop app: file mode, batch mode, review and summary windows
add_smart_grid.py         plate grid detection, overlays, brightness QC, panel layouts and breakpoints
worksheet_reader.py       worksheet PDFs -> MIC CSV (OCR, legal-value checks, held cells, Claude questions)
worksheet_review.py       held-cell dialog and review window
calibrate_grid_bounds.py  measures where the wells sit on a set of plate photos
grid_calibration.json     the measurements used for grid placement
demo/                     simulated sample run
docs/                     browser demo (saved output of the sample run) and README pictures
```

## Limitations

- Plate layouts, breakpoint lines and QC ranges are built in for the panels this was developed on (Acinetobacter, Enterobacterales, Pseudomonas and Staphylococcus panels). Other panels need their own tables in `add_smart_grid.py`.
- The worksheet reader is tuned to one worksheet layout. Its checks hold back cells rather than guess, so an unfamiliar layout produces more held cells, not silent errors.

## License

MIT
