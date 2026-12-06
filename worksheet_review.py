"""Dialogs for cells the worksheet reader held back.

ask_decision  - after reading: how many cells are held, what asking Claude would
                roughly cost, and the choice: review them, ask Claude, or leave them
                for the review CSV (plus whether Claude may read the handwritten
                colony counts).
review        - one held cell at a time: the replicate's header and the row with
                the cell outlined, why it was held, and the reader's best guess.
                Enter accepts, typing corrects, A/R/D set a status, Esc skips.

Both are modal and must run on the Tk main thread.
"""
import re
import tkinter as tk

from PIL import Image, ImageTk

import worksheet_reader as W

# Rough cost per Claude call at Opus 5.5 prices ($4 / $20 per million tokens): one
# cropped row image plus a short structured answer. Shown as an estimate only.
COST_PER_CELL = 0.012
COST_PER_LOG_PAGE = 0.02


def ask_decision(parent, run, n_held, n_claude, n_log_pages, claude_ok, after_claude=False):
    """Returns (choice, colony_ok); choice is 'review', 'claude' or 'leave'."""
    win = tk.Toplevel(parent)
    win.title(f"Run {run:03d} worksheets - held cells")
    win.transient(parent)
    win.resizable(False, False)
    result = {'choice': 'leave', 'colony': False}
    pad = dict(padx=14, pady=4)

    if after_claude:
        head = f"Claude settled what it could. {n_held} cell(s) are still held."
    else:
        head = f"{n_held} cell(s) were held back: the local reader couldn't settle them."
    tk.Label(win, text=head, font=("Arial", 11, "bold"), justify="left").pack(anchor="w", padx=14, pady=(12, 4))
    tk.Label(win, justify="left", fg="#444", text=(
        "Held cells are left out of the MIC CSV until someone settles them.\n"
        "Reviewing shows each one with its row from the scan; it takes about 3-5 seconds a cell."
    )).pack(anchor="w", **pad)

    colony_var = tk.BooleanVar(value=claude_ok and n_log_pages > 0 and not after_claude)
    if n_log_pages and not after_claude:
        cb = tk.Checkbutton(win, variable=colony_var, text=(
            f"Read the handwritten colony counts on the run log with Claude "
            f"({n_log_pages} call(s), about ${n_log_pages * COST_PER_LOG_PAGE:.2f})"))
        cb.pack(anchor="w", **pad)
        if not claude_ok:
            cb.config(state="disabled")

    btns = tk.Frame(win)
    btns.pack(fill="x", padx=14, pady=(10, 14))

    def pick(choice):
        result.update(choice=choice, colony=colony_var.get())
        win.destroy()

    tk.Button(btns, text=f"Review myself ({n_held})", width=22, bg="#4CAF50", fg="white",
              font=("Arial", 10, "bold"), command=lambda: pick('review')).pack(side="left", padx=(0, 8))
    if not after_claude:
        cost = n_claude * COST_PER_CELL
        b = tk.Button(btns, text=f"Ask Claude ({n_claude} calls, ~${cost:.2f})", width=26,
                      command=lambda: pick('claude'))
        b.pack(side="left", padx=(0, 8))
        if not claude_ok or n_claude == 0:
            b.config(state="disabled")
    tk.Button(btns, text="Leave for the review CSV", width=22, command=lambda: pick('leave')).pack(side="left")
    if not claude_ok and not after_claude:
        tk.Label(win, fg="#888", text="Claude is off (checkbox in the main window, or no ANTHROPIC_API_KEY)."
                 ).pack(anchor="w", padx=14, pady=(0, 10))

    win.protocol("WM_DELETE_WINDOW", lambda: pick('leave'))
    win.grab_set()
    win.focus_set()
    parent.wait_window(win)
    return result['choice'], result['colony']


def _short_panel(panel):
    return re.sub(r'^\d+-?[A-Z]+-?\d+[_ ]\s*', '', panel or '')


def _guess(q):
    """The reader's best guess from the held reason ('page read '4' ...', ''256' is the top...')."""
    ctx = q['_ctx']
    if ctx['kind'] == 'status':
        return ''
    for s in re.findall(r"'([^']*)'", q['issue']) + [q['ocr_text']]:
        v = W.validate_result(W.normalize_result(s), ctx['rng'])
        if v:
            return v
    return ''


def review(parent, reader, qs):
    """Step through held cells; settled ones are applied to the reader. Returns
    the number settled."""
    win = tk.Toplevel(parent)
    win.title(f"Run {reader.run:03d} worksheet review")
    win.transient(parent)
    win.geometry("1180x640")
    answers = [None] * len(qs)          # (value or status, dns) once answered; None = skipped
    state = {'i': 0, 'photo': None}

    top = tk.Label(win, font=("Arial", 11, "bold"), anchor="w")
    top.pack(fill="x", padx=12, pady=(10, 2))
    img_lbl = tk.Label(win, bg="#ddd")
    img_lbl.pack(padx=12, pady=4)
    info = tk.Label(win, justify="left", anchor="w", font=("Arial", 10))
    info.pack(fill="x", padx=12)
    why = tk.Label(win, justify="left", anchor="w", fg="#a33", wraplength=1100)
    why.pack(fill="x", padx=12, pady=(0, 6))

    res_frame = tk.Frame(win)
    value_var = tk.StringVar()
    dns_var = tk.BooleanVar()
    tk.Label(res_frame, text="Result:", font=("Arial", 11)).pack(side="left")
    entry = tk.Entry(res_frame, textvariable=value_var, width=10, font=("Arial", 14))
    entry.pack(side="left", padx=6)
    tk.Checkbutton(res_frame, text="Do Not Send marked", variable=dns_var).pack(side="left", padx=10)
    legal = tk.Label(res_frame, fg="#555")
    legal.pack(side="left", padx=10)

    st_frame = tk.Frame(win)
    for name, key in (("Approved", "A"), ("Repeat", "R"), ("Do Not Transfer", "D")):
        tk.Button(st_frame, text=f"{name} ({key})", width=18,
                  command=lambda n=name: answer_status(n)).pack(side="left", padx=4)

    msg = tk.Label(win, fg="#c00")
    nav = tk.Frame(win)
    tk.Button(nav, text="< Back", width=10, command=lambda: go(-1)).pack(side="left", padx=4)
    acc = tk.Button(nav, text="Accept (Enter)", width=16, bg="#4CAF50", fg="white", command=lambda: accept())
    acc.pack(side="left", padx=4)
    blank_b = tk.Button(nav, text="Blank / not tested", width=16, command=lambda: accept(blank=True))
    blank_b.pack(side="left", padx=4)
    tk.Button(nav, text="Skip (Esc)", width=12, command=lambda: go(1, skip=True)).pack(side="left", padx=4)
    tk.Button(nav, text="Finish - leave the rest held", width=24, command=lambda: finish()).pack(side="right", padx=4)

    def show():
        i = state['i']
        q = qs[i]
        ctx = q['_ctx']
        done = sum(a is not None for a in answers)
        top.config(text=f"Held cell {i + 1} of {len(qs)}   ({done} settled)")
        state['photo'] = ImageTk.PhotoImage(Image.fromarray(reader.review_image(q)))
        img_lbl.config(image=state['photo'])
        what = "Status" if ctx['kind'] == 'status' else f"{ctx['drug']}  ({W.fmt_value(ctx['rng'][0])} to " \
            f"{W.fmt_value(ctx['rng'][1])})" if ctx.get('rng') else ctx.get('drug', '')
        info.config(text=f"{q['sheet']}   |   Run {q['run']} Position {q['position']}   |   "
                         f"{_short_panel(q['panel'])}   |   {what}   |   {q['source']} page {q['page']}")
        why.config(text=f"Held because: {q['issue']}")
        msg.config(text="")
        res_frame.pack_forget()
        st_frame.pack_forget()
        msg.pack_forget()
        nav.pack_forget()
        prev = answers[i]
        if ctx['kind'] == 'status':
            st_frame.pack(padx=12, pady=6, anchor="w")
            acc.config(state="disabled")
            blank_b.config(state="disabled")
            win.focus_set()
        else:
            res_frame.pack(padx=12, pady=6, anchor="w")
            acc.config(state="normal")
            blank_b.config(state="normal")
            value_var.set(prev[0] if prev else _guess(q))
            dns_var.set(prev[1] if prev else bool(ctx['out'].get('dns')))
            legal.config(text="Legal: " + ", ".join(W.legal_results(ctx['rng'])) if ctx.get('rng') else "")
            entry.focus_set()
            entry.select_range(0, 'end')
        msg.pack(padx=12, anchor="w")
        nav.pack(fill="x", padx=12, pady=10, side="bottom")

    def go(step, skip=False):
        if skip:
            answers[state['i']] = None
        j = state['i'] + step
        if j >= len(qs):
            finish()
            return
        state['i'] = max(0, j)
        show()

    def accept(blank=False):
        q = qs[state['i']]
        if q['_ctx']['kind'] == 'status':
            return
        if blank:
            answers[state['i']] = ('', dns_var.get())
            go(1)
            return
        v = W.validate_result(W.normalize_result(value_var.get()), q['_ctx'].get('rng'))
        if v is None:
            msg.config(text=f"'{value_var.get()}' isn't a legal result for this row.")
            return
        answers[state['i']] = (v, dns_var.get())
        go(1)

    def answer_status(name):
        if qs[state['i']]['_ctx']['kind'] != 'status':
            return
        answers[state['i']] = (name, None)
        go(1)

    def finish():
        for q, a in zip(qs, answers):
            if a is not None:
                reader.apply_answer(q, a[0], by='review', dns=a[1])
        win.destroy()

    def key(e):
        k = e.keysym.lower()
        if qs[state['i']]['_ctx']['kind'] == 'status' and k in ('a', 'r', 'd'):
            answer_status({'a': 'Approved', 'r': 'Repeat', 'd': 'Do Not Transfer'}[k])
        elif k == 'return':
            accept()
        elif k == 'escape':
            go(1, skip=True)

    win.bind("<Key>", key)
    win.protocol("WM_DELETE_WINDOW", finish)
    show()
    win.grab_set()
    parent.wait_window(win)
    return sum(a is not None for a in answers)
