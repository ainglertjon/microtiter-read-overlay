# Panel files

Each `.json` file here is one plate. To add a panel, copy the closest one, give it a new
file name, edit it and restart the app. No code changes are needed.

Every file is checked at start-up. If one has a mistake the app stops and names the file
and the problem. The checks catch slips such as a dilution out of order, but they can't
know whether a layout matches your real plate or a breakpoint is current, so compare a new
file with its source document before using it.

| Setting | Meaning |
|---|---|
| `name` | What to call the panel |
| `file_names` | Text that identifies the panel in a photo's file name. Capitals matter. If left out, `name` is used |
| `worksheet_names` | The panel's name as printed on worksheets and in result exports, without a study code. Each must contain one of the `file_names`. If left out, `name` is used |
| `family` | `Acinetobacter`, `Enterobacterales`, `Pseudomonas`, `Staph` or `Other`. Some brightness checks differ by family |
| `mic_decreases` | `left to right` or `top to bottom`: the direction concentrations fall |
| `plate` | Rows A to H, 12 wells each: `"DRUG 8"`, `"DRUG <=0.5"`, `"GC"` (growth control), `"NC"` (negative control) or `""` (unused). Exactly one GC and one NC |
| `breakpoints` | Per drug, `upper` (red line, resistant) and `lower` (yellow line, susceptible), or `null` for no line |
| `several_isolates` | Optional. `true` when each row of a one-drug plate is a different isolate |
| `notes` | Optional. Free text for people; the app ignores it |

A breakpoint can apply to named organisms only, or be a list where the first match is used
and a rule without `organisms` is the fallback:

```json
"VAN": [
  {"upper": 16, "lower": 2, "organisms": ["Staphylococcus aureus"]},
  {"upper": 32, "lower": 4}
]
```

Two files are shared by all panels:

- `drugs.json`: each drug code, its full name, and how worksheets spell it. Add new drugs here first.
- `qc_ranges.json`: `[low, high]` for each drug and control strain. Strain names must start
  with `ATCC` or `NCTC` to be recognised in photo names.

Still fixed in the code: 96-well plates (8 x 12), the worksheet table format, and the
growth and trailing limits used for flags.
