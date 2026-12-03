#!/usr/bin/env python3
# =============================================================================
# TVAC_plotter_v2.py - live plot of the TVAC power-monitor CSV log
#
# CHANGELOG  (newest first; bump __version__ and add an entry for every change)
# -----------------------------------------------------------------------------
# v2.2  2026-12-03
#   * Parser hardening (no silent data loss):
#     - Rows that cannot be matched to their header (wrong field count, e.g. a
#       glued/truncated line) are counted and reported on stderr and in the
#       window title instead of vanishing.
#     - Blank separator columns are never added to the master column list, so
#       a shifted header no longer creates phantom columns.
#     - UTF-8 BOM and stray whitespace around a header are tolerated; the
#       header test is no longer defeated by a BOM on line 1.
#     - Normalisation of embedded values handles signs/exponents and any unit
#       ('@-1.5mA', '@12V').
#     - File replacement is detected by inode as well as by shrinking, so a
#       rotated log that is already larger than the old offset is re-read.
#     - Unparseable numbers become gaps (NaN) and are counted in the log.
#
# v2.1  2026-12-03
#   * FIX: rows were silently dropped (plot stopped at the last restart) when
#     the logger wrote a header with a different column set - e.g. 83 columns
#     because VERSAL_VP_VN (V) was missing. Rows were matched by position against
#     the FIRST header only, so any row with a different field count was
#     discarded. Each row is now mapped using the header of its own block, by
#     column name; columns absent from a block are NaN, and columns that first
#     appear in a later header are appended.
#
# v2.0  2026-12-02
#   + Interactive checkbox for every data column, one checklist beside each
#     panel; label colour matches the line colour (series beyond 10 reuse the
#     colours with dashed/dotted lines). Replaces the static legends.
#   + Per-panel "all"/"none" buttons, global "Show all"/"Hide all" and
#     "Reset view" buttons.
#   + psu_voltage is now plotted (v1 omitted it). The PSU panel gets a third
#     Y axis (V) alongside power (W) and current (A).
#   + Catch-all "Other" panel is created automatically if the CSV gains columns
#     that fit none of the panels, so every column is always selectable.
#   + Ticking/unticking a series refits that panel's Y axis to the visible ones.
#   * Zoom/pan is now preserved when new data arrives (autoscaling stops on the
#     axes you zoomed); "Reset view" resumes auto-follow. v1 reset zoom on
#     every redraw.
#   * Lines are persistent artists updated in place instead of clearing and
#     redrawing every axis on each update. A canvas timer polls the file and
#     the figure is redrawn only when new rows arrive.
#   * CHANGED: -c/--cols REGEX now sets which columns start ticked (v1 plotted
#     only those columns in a single panel). All columns stay available.
#   + Added --size W H (figure size in inches) and --version.
#   - Constrained layout dropped; panels are positioned manually so the
#     checklists fit beside them.
#
# v1.0  2026-12-02   (originally live_plot.py)
#   + Follows the CSV as it is appended (incremental byte-offset reads).
#   + Six fixed panels: PSU, power breakdown, board temps, thermocouples,
#     rail currents, rail voltages.
#   + Skips repeated 'Digichan version' / header blocks after logger restarts;
#     normalises header names that embed measured values (p1v0@710.82mA ...).
#   + Breaks lines across logging gaps > 25 s instead of bridging them.
#   + CLI: --window, --cols, --list, --interval, --once, --save, --help.
# =============================================================================
"""Live plot of the TVAC power-monitor CSV log, which is appended to every ~10 s.

The script follows the file itself (no need for `watch`): it remembers how far
it has read, parses only the new rows, and updates the plots when data arrives.
Every column has a checkbox, so you choose what is drawn.
"""
import argparse
import glob
import math
import os
import re
import sys

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.widgets import Button, CheckButtons

__version__ = "2.2"

TS_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")

# ---- layout constants (figure-fraction units) -------------------------------
MARGIN_L, MARGIN_R, MARGIN_T, MARGIN_B = 0.045, 0.006, 0.07, 0.055
H_GAP, V_GAP = 0.012, 0.02      # between cells
TITLE_H = 0.03                  # room above each plot for its title
PLOT_PAD_L = 0.040              # room left of a plot for tick labels / ylabel
PLOT_W = 0.220
BTN_H = 0.026


# =============================================================================
# CSV tailing
# =============================================================================
def clean_name(i, name):
    """Header names like 'p1v0@710.82mA (mW) (mW)' change on every restart,
    so strip the embedded value and the doubled unit."""
    name = re.sub(r"@[-+\d.eE]+\s*[mMkKuµ]?[AVWv]", "", name)
    name = name.replace("(mW) (mW)", "(mW)").strip()
    return name  # '' = blank separator cell (kept so field positions stay valid)


class CsvTail:
    """Incrementally reads new bytes from the file; tolerant of partial lines,
    repeated metadata/header blocks after logger restarts, header layouts that
    change between restarts, truncation and file replacement. Rows are mapped
    to columns by name using the header of their own block."""

    def __init__(self, path):
        self.path = path
        self.reset()

    def reset(self):
        self.offset = 0
        self.buf = b""
        self.ino = None
        self.head = b""       # first bytes of the file, to spot a replaced file
        self.columns = None   # master column list (union of all headers seen)
        self.cur = None       # header of the current block (name per field, '' = blank)
        self.rows = []        # list of {column name: raw string}
        self.skipped = 0      # data rows that could not be matched to a header

    def poll(self):
        """Read anything new. Returns True if new data rows were added."""
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return False
        size = st.st_size
        replaced = self.ino not in (None, st.st_ino) and st.st_ino != 0
        if size < self.offset or replaced:  # truncated / rotated / replaced
            self.reset()
        with open(self.path, "rb") as f:
            head = f.read(256)
            if self.head and not head.startswith(self.head[:len(head)]):
                self.reset()  # same size/inode but different content: replaced
            if not self.head or len(self.head) < 256:
                self.head = head
            self.ino = st.st_ino
            if size == self.offset:
                return False
            f.seek(self.offset)
            chunk = f.read()
        self.offset += len(chunk)
        *lines, self.buf = (self.buf + chunk).split(b"\n")  # keep partial last line
        added = False
        for raw in lines:
            line = raw.decode("utf-8", "replace").lstrip("\ufeff").strip()
            added |= self._parse(line)
        return added

    def _parse(self, line):
        if line.startswith("timestamp,"):
            # Each header block describes the rows that follow it. The column set
            # can differ between restarts, so map rows by name, not by position.
            self.cur = [clean_name(i, c) for i, c in enumerate(line.split(","))]
            named = [c for c in self.cur if c]
            if self.columns is None:
                self.columns = named
            else:
                self.columns += [c for c in named if c not in self.columns]
            return False
        if not TS_RE.match(line):  # 'Digichan version...' lines, blanks
            return False
        parts = line.split(",")
        if self.cur is None or len(parts) != len(self.cur):
            self.skipped += 1
            if self.skipped <= 5 or self.skipped % 100 == 0:
                want = "no header yet" if self.cur is None else f"header has {len(self.cur)}"
                print(f"[warn] skipped row {parts[0]}: {len(parts)} fields, {want} "
                      f"({self.skipped} skipped so far)", file=sys.stderr)
            return False
        self.rows.append({c: v for c, v in zip(self.cur, parts) if c})
        return True

    def frame(self, gap_s=25.0):
        df = pd.DataFrame(self.rows, columns=self.columns)  # absent -> NaN
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        for c in df.columns[1:]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        # Insert NaN rows at logging gaps so lines break instead of bridging them
        gaps = np.where(df["timestamp"].diff().dt.total_seconds().to_numpy() > gap_s)[0]
        if len(gaps):
            filler = pd.DataFrame({"timestamp": df["timestamp"].iloc[gaps - 1] + pd.Timedelta(seconds=1)})
            df = pd.concat([df, filler]).sort_values("timestamp").reset_index(drop=True)
        return df.set_index("timestamp")


# =============================================================================
# Panel definitions
# =============================================================================
def build_panels(cols):
    """Returns [(title, [(y-axis label, [columns]), ...]), ...].
    The first y-axis of a panel is drawn on the left, further ones on the right.
    Any column not claimed by a panel lands in a catch-all 'Other' panel."""
    panels = [
        ("PSU", [("W", ["psu_power (W)"]),
                 ("A", ["psu_current (A)"]),
                 ("V", ["psu_voltage (V)"])]),
        ("Power breakdown", [("mW", [c for c in cols if c.endswith("(mW)")])]),
        ("Board temperatures", [("°C", [c for c in cols if c.endswith("(°C)")])]),
        ("Thermocouples", [("°C", [c for c in cols if re.fullmatch(r"CH\d+|ColdJunction", c)])]),
        ("Rail currents", [("mA", [c for c in cols if c.endswith("(mA)")])]),
        ("Rail voltages", [("V", [c for c in cols if c.endswith("(V)") and not c.startswith("psu_")])]),
    ]
    have = set(cols)
    cleaned = []
    for title, axes in panels:  # drop columns/axes/panels that don't exist
        axes = [(yl, [c for c in cs if c in have]) for yl, cs in axes]
        axes = [(yl, cs) for yl, cs in axes if cs]
        if axes:
            cleaned.append((title, axes))
    used = {c for _, axes in cleaned for _, cs in axes for c in cs}
    other = [c for c in cols if c not in used]
    if other:
        cleaned.append(("Other", [("", other)]))
    return cleaned


def palette(n):
    """n (colour, linestyle) pairs: 10 strong hues, reused with a dashed then a
    dotted line style once there are more than 10 series."""
    cm = matplotlib.colormaps["tab10"]
    styles = ["-", "--", ":"]
    return [(cm(i % 10), styles[(i // 10) % 3]) for i in range(n)]


def make_checks(ax, labels, actives, colours, fontsize):
    try:  # matplotlib >= 3.7: colour the box and tick mark per entry
        cb = CheckButtons(ax, labels, actives,
                          frame_props={"edgecolor": colours},
                          check_props={"facecolor": colours})
    except TypeError:
        cb = CheckButtons(ax, labels, actives)
    for t, c in zip(cb.labels, colours):
        t.set_color(c)
        t.set_fontsize(fontsize)
    cb.drawon = False  # we call draw_idle() ourselves (avoids a redraw per tick)
    return cb


# =============================================================================
# One plot panel + its checklist
# =============================================================================
class Panel:
    def __init__(self, fig, title, axis_specs, x0, y0, plot_h, base_ax, selected, keep):
        self.fig = fig
        self.cols = [c for _, cs in axis_specs for c in cs]
        self.lines = {}
        colours = palette(len(self.cols))

        # --- plot axes (+ twin axes) ---
        ax = fig.add_axes([x0 + PLOT_PAD_L, y0, PLOT_W, plot_h], sharex=base_ax)
        self.base, self.axes = ax, [ax]
        k = 0
        for j, (ylabel, cs) in enumerate(axis_specs):
            a = ax
            if j > 0:
                a = ax.twinx()
                if j >= 2:
                    a.spines["right"].set_position(("outward", 52))
                self.axes.append(a)
            for c in cs:
                colour, ls = colours[k]
                k += 1
                self.lines[c], = a.plot([], [], lw=1.0, color=colour, ls=ls, visible=c in selected)
            a.set_ylabel(ylabel)
            a.ticklabel_format(axis="y", useOffset=False)  # no '+2.7999e1' offsets
            if len(cs) == 1:  # single-series axis: colour it like its line
                a.yaxis.label.set_color(colour)
                a.tick_params(axis="y", colors=colour)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)

        # --- checklist(s) to the right of the plot ---
        n = len(self.cols)
        ncol = 2 if n > 12 else 1
        per = math.ceil(n / ncol)
        right_pad = {1: 0.012, 2: 0.040}.get(len(axis_specs), 0.075)
        cb_x = x0 + PLOT_PAD_L + PLOT_W + right_pad + 0.008
        cb_w = 0.185 if ncol == 2 else 0.095
        fontsize = 6 if ncol == 2 else 7

        self.checks = []
        for j in range(ncol):
            chunk = self.cols[j * per:(j + 1) * per]
            if not chunk:
                continue
            cax = fig.add_axes([cb_x + j * cb_w / ncol, y0, cb_w / ncol - 0.002, plot_h - BTN_H - 0.006])
            cb = make_checks(cax, [c.split(" (")[0] for c in chunk],
                             [c in selected for c in chunk],
                             [self.lines[c].get_color() for c in chunk], fontsize)
            cb.on_clicked(self._clicked)
            self.checks.append(cb)
            keep.append(cb)

        # --- all / none buttons above the checklist ---
        for j, (text, state) in enumerate((("all", True), ("none", False))):
            bax = fig.add_axes([cb_x + j * 0.047, y0 + plot_h - BTN_H, 0.043, BTN_H])
            btn = Button(bax, text)
            btn.label.set_fontsize(7)
            btn.on_clicked(lambda _e, s=state: self._bulk(s))
            keep.append(btn)

    # ---- visibility handling ----
    def _sync(self):
        status = [s for cb in self.checks for s in cb.get_status()]
        for c, on in zip(self.cols, status):
            self.lines[c].set_visible(on)

    def _rescale_y(self):
        for a in self.axes:
            a.autoscale(True, axis="y")
            a.relim(visible_only=True)
            a.autoscale_view(scalex=False)

    def _clicked(self, _label):
        self._sync()
        self._rescale_y()
        self.fig.canvas.draw_idle()

    def _bulk(self, state):
        self.set_all(state)
        self.fig.canvas.draw_idle()

    def set_all(self, state):
        for cb in self.checks:
            cb.eventson = False  # one sync at the end instead of one per tick
            for i, s in enumerate(cb.get_status()):
                if s != state:
                    cb.set_active(i)
            cb.eventson = True
        self._sync()
        self._rescale_y()

    # ---- data ----
    def update(self, x, df):
        for c, line in self.lines.items():
            y = df[c].to_numpy() if c in df.columns else np.full(len(x), np.nan)
            line.set_data(x, y)  # a column missing after a file swap just gaps
        for a in self.axes:
            a.relim(visible_only=True)
            a.autoscale_view()  # no-op on axes the user has zoomed


# =============================================================================
# Figure
# =============================================================================
class App:
    def __init__(self, tail, name, window=0.0, selected=None, size=(19, 10)):
        import matplotlib.pyplot as plt

        self.tail, self.name, self.window = tail, name, window
        cols = [c for c in tail.columns[1:] if not c.startswith("_sep")]
        selected = set(cols if selected is None else selected)
        specs = build_panels(cols)

        self.fig = plt.figure(figsize=size)
        try:
            self.fig.canvas.manager.set_window_title(name)
        except Exception:
            pass
        self.keep, self.panels = [], []  # keep: widgets must stay referenced

        nrows = math.ceil(len(specs) / 2)
        cell_w = (1 - MARGIN_L - MARGIN_R - H_GAP) / 2
        cell_h = (1 - MARGIN_T - MARGIN_B - (nrows - 1) * V_GAP) / nrows
        base = None
        for i, (title, axis_specs) in enumerate(specs):
            r, c = divmod(i, 2)
            x0 = MARGIN_L + c * (cell_w + H_GAP)
            y0 = 1 - MARGIN_T - (r + 1) * cell_h - r * V_GAP
            p = Panel(self.fig, title, axis_specs, x0, y0, cell_h - TITLE_H, base, selected, self.keep)
            base = base or p.base
            if i + 2 < len(specs):  # not on the bottom row: hide time labels
                p.base.tick_params(labelbottom=False)
                p.base.xaxis.offsetText.set_visible(False)
            self.panels.append(p)

        base.xaxis_date()
        loc = mdates.AutoDateLocator()
        base.xaxis.set_major_locator(loc)  # locator/formatter are shared via sharex
        base.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))

        self.title_txt = self.fig.text(0.012, 0.972, name, fontsize=11, weight="bold", va="center")
        for k, (text, fn) in enumerate((("Show all", lambda _e: self.set_all(True)),
                                        ("Hide all", lambda _e: self.set_all(False)),
                                        ("Reset view", self.reset_view))):
            bax = self.fig.add_axes([0.725 + k * 0.092, 0.955, 0.088, 0.030])
            btn = Button(bax, text)
            btn.on_clicked(fn)
            self.keep.append(btn)

    def set_all(self, state):
        for p in self.panels:
            p.set_all(state)
        self.fig.canvas.draw_idle()

    def reset_view(self, _event=None):
        for p in self.panels:
            for a in p.axes:
                a.autoscale(True)  # re-enable autoscale on both axes
        self.refresh()
        self.fig.canvas.draw_idle()

    def refresh(self):
        df = self.tail.frame()
        if df.empty:
            return
        if self.window > 0:
            df = df[df.index >= df.index[-1] - pd.Timedelta(minutes=self.window)]
        x = mdates.date2num(df.index.to_numpy())
        for p in self.panels:
            p.update(x, df)
        skip = f"   |   {self.tail.skipped} rows skipped!" if self.tail.skipped else ""
        self.title_txt.set_text(f"{self.name}   |   {len(df)} samples   |   "
                                f"last: {df.index[-1]:%Y-%m-%d %H:%M:%S}{skip}")


# =============================================================================
# CLI
# =============================================================================
def pick_file(arg):
    matches = sorted(glob.glob(arg), key=os.path.getmtime)
    return matches[-1] if matches else arg  # fall back to literal path (may not exist yet)


EPILOG = """\
examples:
  %(prog)s power_monitor_01_12_2026.csv --window 30
        follow the file, showing the last 30 minutes
  %(prog)s 'power_monitor_*.csv' -w 60
        follow whichever matching file was modified most recently
  %(prog)s log.csv --cols 'FPGA|VERSAL_TEMP|PSU_A'
        start with only the matching columns ticked
  %(prog)s log.csv --once --save snapshot.png
        render a PNG and exit (headless, e.g. over SSH)

the window:
  Each panel has a checklist on its right with one checkbox per column, in
  the same colour as its line. Ticking/unticking shows/hides that series and
  refits the panel's Y axis to what is visible.
    all / none   tick or untick every column of that panel
    Show all / Hide all   the same for every panel
    Reset view   re-enable autoscaling (undo zoom/pan) and follow new data
  Use the matplotlib toolbar to zoom/pan. Your zoom is kept as new data
  arrives; the time axis is shared between panels. 'Reset view' resumes
  following the data.

panels:
  PSU                 psu_power (W) left axis; psu_current (A) and
                      psu_voltage (V) on two right-hand axes
  Power breakdown     columns ending in (mW), incl. Total power
  Board temperatures  columns ending in (°C)
  Thermocouples       CH1-CH8 and ColdJunction
  Rail currents       columns ending in (mA)
  Rail voltages       columns ending in (V), except the psu_ ones
  Other               created only if the CSV has columns matching none of
                      the above, so every column is always selectable

input file handling:
  * Line 1 ('Digichan version ...') and any repeated version/header blocks
    written after a logger restart are skipped.
  * Columns are matched by position using the first header seen. Header names
    that embed measured values (e.g. 'p1v0@710.82mA (mW) (mW)') are normalised
    to 'p1v0 (mW)', so they stay stable across restarts.
  * Blank-named separator columns are dropped.
  * Where consecutive samples are more than 25 s apart (logger stopped), the
    line is broken rather than drawn straight across the gap.
  * If the file shrinks (truncated/replaced), it is re-read from the start.

notes:
  * A window needs a display. Over SSH use X forwarding, or --once --save.
  * Requires: pandas, numpy, matplotlib (>= 3.7 for coloured checkboxes;
    older versions work but with plain black boxes).
"""


def main():
    ap = argparse.ArgumentParser(
        prog="TVAC_plotter_v2.py",
        description=__doc__,
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("path", metavar="PATH",
                    help="CSV file to follow, or a glob such as 'power_monitor_*.csv' "
                         "(quote it so the shell doesn't expand it). If a glob matches "
                         "several files, the most recently modified one is used.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    view = ap.add_argument_group("what to plot")
    view.add_argument("-w", "--window", type=float, default=0, metavar="MIN",
                      help="show only the last MIN minutes of data "
                           "(default: 0 = everything in the file)")
    view.add_argument("-c", "--cols", metavar="REGEX",
                      help="start with only the columns whose name matches REGEX "
                           "(Python re.search) ticked, e.g. 'FPGA|VERSAL_TEMP'; "
                           "everything else can still be ticked in the window "
                           "(default: all ticked). Use --list to see column names.")
    view.add_argument("-l", "--list", action="store_true",
                      help="print the (normalised) column names found in the file and exit")
    run = ap.add_argument_group("run mode")
    run.add_argument("-i", "--interval", type=float, default=2.0, metavar="SEC",
                     help="how often to check the file for new rows, in seconds "
                          "(default: %(default)s; the logger writes every ~10 s)")
    run.add_argument("--once", action="store_true",
                     help="read the file once and do not follow it "
                          "(the window still opens, checkboxes still work)")
    run.add_argument("-s", "--save", metavar="PNG",
                     help="write the figure to PNG instead of opening a window "
                          "(requires --once; works without a display)")
    run.add_argument("--size", type=float, nargs=2, default=(19, 10), metavar=("W", "H"),
                     help="figure size in inches (default: 19 10). Reduce on small "
                          "screens, e.g. --size 15 8.")
    args = ap.parse_args()
    if args.save and not args.once:
        ap.error("--save requires --once")
    if args.window < 0 or args.interval <= 0:
        ap.error("--window must be >= 0 and --interval must be > 0")

    if args.once and args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = pick_file(args.path)
    tail = CsvTail(path)
    tail.poll()
    if args.list:
        try:
            print("\n".join(c for c in (tail.columns or []) if not c.startswith("_sep")))
        except BrokenPipeError:  # e.g. `--list | head`
            sys.stderr.close()
        return
    if not tail.columns:
        sys.exit(f"No header found in {path} (yet).")

    selected = None
    if args.cols:
        rx = re.compile(args.cols)
        selected = [c for c in tail.columns[1:] if not c.startswith("_sep") and rx.search(c)]
        if not selected:
            sys.exit(f"--cols '{args.cols}' matched nothing; try --list")

    app = App(tail, os.path.basename(path), window=args.window, selected=selected, size=tuple(args.size))
    app.refresh()

    if args.once:
        if args.save:
            app.fig.savefig(args.save, dpi=100)
            print("saved", args.save)
        else:
            plt.show()
        return

    def tick():
        if tail.poll():
            app.refresh()
            app.fig.canvas.draw_idle()

    timer = app.fig.canvas.new_timer(interval=int(args.interval * 1000))
    timer.add_callback(tick)
    timer.start()
    plt.show()


if __name__ == "__main__":
    main()
