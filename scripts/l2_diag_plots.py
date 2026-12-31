"""L2-D figures as dependency-free SVG, read only from a diagnosis run's CSV files.

    python scripts/l2_diag.py plots DIAG_RUN     # writes DIAG_RUN/fig_*.svg
"""
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = {"F0": ROOT / "runs/2026-12-31_l2_train_F0_s42", "F2": ROOT / "runs/2026-12-31_l2_train_F2_s42"}
C1, C2, C3, REF = "#257de0", "#f47230", "#00b894", "#8a8a8a"     # dataviz default slots 1-3, reference grey
SAMPLER = {"F0": C1, "F2": C2}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FONT = 'font-family="Helvetica, Arial, sans-serif"'


def num(x):
    return None if x in ("", None, "None") else float(x)


class Panel:
    def __init__(self, x0, y0, w, h, xlim, ylim, title, xlabel="", ylabel="", pad=(46, 12, 30, 34)):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.l, self.r, self.t, self.b = pad
        self.xlim, self.ylim = xlim, ylim
        self.o = [f'<text x="{x0 + self.l}" y="{y0 + 16}" font-size="12" font-weight="600" fill="{INK}">{title}</text>']
        self.xlabel, self.ylabel = xlabel, ylabel

    def sx(self, x):
        a, b = self.xlim
        return self.x0 + self.l + (x - a) / (b - a) * (self.w - self.l - self.r)

    def sy(self, y):
        a, b = self.ylim
        return self.y0 + self.t + (1 - (y - a) / (b - a)) * (self.h - self.t - self.b)

    def axes(self, xticks, yticks, xfmt=str, yfmt=str):
        x1, x2 = self.sx(self.xlim[0]), self.sx(self.xlim[1])
        for y in yticks:
            self.o.append(f'<line x1="{x1}" x2="{x2}" y1="{self.sy(y):.1f}" y2="{self.sy(y):.1f}" stroke="{GRID}"/>')
            self.o.append(f'<text x="{x1 - 6}" y="{self.sy(y) + 4:.1f}" font-size="10" text-anchor="end" '
                          f'fill="{INK2}">{yfmt(y)}</text>')
        yb = self.y0 + self.h - self.b
        for x in xticks:
            self.o.append(f'<text x="{self.sx(x):.1f}" y="{yb + 14}" font-size="10" text-anchor="middle" '
                          f'fill="{INK2}">{xfmt(x)}</text>')
        if self.xlabel:
            self.o.append(f'<text x="{(x1 + x2) / 2:.1f}" y="{self.y0 + self.h - 4}" font-size="10" '
                          f'text-anchor="middle" fill="{INK2}">{self.xlabel}</text>')
        if self.ylabel:
            yc = (self.sy(self.ylim[0]) + self.sy(self.ylim[1])) / 2
            self.o.append(f'<text x="{self.x0 + 10}" y="{yc:.1f}" font-size="10" text-anchor="middle" fill="{INK2}" '
                          f'transform="rotate(-90 {self.x0 + 10} {yc:.1f})">{self.ylabel}</text>')

    def line(self, pts, color, dash=None, width=2):
        pts = [(x, y) for x, y in pts if x is not None and y is not None and self.xlim[0] <= x <= self.xlim[1]]
        if len(pts) < 2:
            return
        lo, hi = min(self.ylim), max(self.ylim)
        d = " ".join(f"{'M' if i == 0 else 'L'}{self.sx(x):.1f},{self.sy(min(max(y, lo), hi)):.1f}"
                     for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} stroke-linejoin="round"/>')

    def dot(self, x, y, color, r=4, shape="circle", dy=0.0):
        X, Y = self.sx(x), self.sy(y) + dy
        if shape == "diamond":
            self.o.append(f'<path d="M{X},{Y - r - 1} L{X + r + 1},{Y} L{X},{Y + r + 1} L{X - r - 1},{Y} Z" '
                          f'fill="{color}" stroke="#fff" stroke-width="1.5"/>')
        else:
            self.o.append(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="{r}" fill="{color}" stroke="#fff" stroke-width="1.5"/>')

    def hline(self, y, color=INK2, dash="4 3", label=None):
        self.o.append(f'<line x1="{self.sx(self.xlim[0])}" x2="{self.sx(self.xlim[1])}" y1="{self.sy(y):.1f}" '
                      f'y2="{self.sy(y):.1f}" stroke="{color}" stroke-dasharray="{dash}"/>')
        if label:
            self.o.append(f'<text x="{self.sx(self.xlim[1]) - 2}" y="{self.sy(y) - 4:.1f}" font-size="9" '
                          f'text-anchor="end" fill="{INK2}">{label}</text>')

    def vline(self, x, color=INK2, dash="4 3", label=None):
        self.o.append(f'<line x1="{self.sx(x):.1f}" x2="{self.sx(x):.1f}" y1="{self.sy(self.ylim[0])}" '
                      f'y2="{self.sy(self.ylim[1])}" stroke="{color}" stroke-dasharray="{dash}"/>')
        if label:
            self.o.append(f'<text x="{self.sx(x) + 3:.1f}" y="{self.sy(self.ylim[1]) + 10:.1f}" font-size="9" '
                          f'fill="{INK2}">{label}</text>')

    def text(self, x, y, s, color=INK, size=10, anchor="start", dx=0, dy=0):
        self.o.append(f'<text x="{self.sx(x) + dx:.1f}" y="{self.sy(y) + dy:.1f}" font-size="{size}" '
                      f'text-anchor="{anchor}" fill="{color}">{s}</text>')


def legend(items, x, y):
    o, cx = [], x
    for label, color, kind in items:
        if kind == "line":
            o.append(f'<line x1="{cx}" x2="{cx + 18}" y1="{y - 4}" y2="{y - 4}" stroke="{color}" stroke-width="2"/>')
        elif kind == "dash":
            o.append(f'<line x1="{cx}" x2="{cx + 18}" y1="{y - 4}" y2="{y - 4}" stroke="{color}" stroke-width="2" '
                     f'stroke-dasharray="4 3"/>')
        else:
            o.append(f'<circle cx="{cx + 6}" cy="{y - 4}" r="4" fill="{color}"/>')
        o.append(f'<text x="{cx + 22}" y="{y}" font-size="10" fill="{INK}">{label}</text>')
        cx += 30 + 6.2 * len(label)
    return o


def save(path, w, h, parts, note):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" {FONT}>'
           f'<rect width="100%" height="100%" fill="#ffffff"/>' + "".join(parts) +
           f'<text x="10" y="{h - 6}" font-size="9" fill="{INK2}">{note}</text></svg>')
    Path(path).write_text(svg)
    print(path)


def read(run, name):
    p = Path(run) / name
    op = gzip.open(p, "rt") if name.endswith(".gz") else open(p)
    with op as f:
        return list(csv.DictReader(f))


# --- figures -------------------------------------------------------------------------------------------
def fig_success(run, note):
    task = read(run, "task_summary.csv")
    conds = ["R0", "R1", "R2", "R3", "R3x", "R4", "R5"]
    names = {"R0": "R0 expert grip + expert trig", "R1": "R1 BC grip + expert trig", "R2": "R2 expert grip + BC trig",
             "R3": "R3 BC grip + BC trig (pilot)", "R3x": "R3x BC + BC, expert wiring", "R4": "R4 fixed gentle",
             "R5": "R5 fixed max"}
    W, Hh, L = 250, 250, 180
    parts = []
    for j, (key, title) in enumerate((("heavy_success", "Full cans sorted (%)"), ("empty_success", "Empty cans sorted (%)"),
                                      ("balanced_success", "Balanced success (%)"))):
        x0 = L + j * W
        p = Panel(x0, 24, W, Hh, (0, 100), (len(conds) - 0.5, -0.5), title, "% of 100 cans", pad=(10, 14, 30, 34))
        p.axes([0, 25, 50, 75, 100], [])
        for i, c in enumerate(conds):
            p.o.append(f'<line x1="{p.sx(0)}" x2="{p.sx(100)}" y1="{p.sy(i):.1f}" y2="{p.sy(i):.1f}" stroke="{GRID}"/>')
            for r in task:
                if r["cond"] != c:
                    continue
                v = 100 * float(r[key])
                if r["agent"] == "-":
                    p.dot(v, i, REF, r=5, shape="diamond")
                else:
                    s = r["agent"].split(":")[0]
                    p.dot(v, i, SAMPLER[s], r=3.5, dy=-4 if s == "F0" else 4)
        parts += p.o
    for i, c in enumerate(conds):
        y = Panel(L, 24, W, Hh, (0, 100), (len(conds) - 0.5, -0.5), "", pad=(10, 14, 30, 34)).sy(i)
        parts.append(f'<text x="{L - 4}" y="{y + 4:.1f}" font-size="10" text-anchor="end" fill="{INK}">{names[c]}</text>')
    parts += legend([("F0 checkpoints (epochs 1, 2, 3, 5, 10)", C1, "dot"), ("F2 checkpoints", C2, "dot"),
                     ("single reference", REF, "dot")], L + 10, Hh + 40)
    save(Path(run) / "fig_success.svg", L + 3 * W + 10, Hh + 62, parts, note)


def fig_offline_vs_closed(run, note):
    task = {(r["cond"], r["agent"]): r for r in read(run, "task_summary.csv")}
    trig = {(r["cond"], r["live_agent"], r["model"], r["can"]): r for r in read(run, "trigger_summary.csv")}
    ep = {s: {e["epoch"]: e for e in json.load(open(TRAIN[s] / "epochs.json"))} for s in TRAIN}
    pts = []
    for s in TRAIN:
        for e in (1, 2, 3, 5, 10):
            ag = f"{s}:{e}"
            off = 100 * (1 - ep[s][e]["val"]["trig_acc"])
            r0fpr = trig[("R0", "-", ag, "can_empty")]["episodes_with_crossing"]
            pts.append((s, e, off, 100 * float(r0fpr), 100 * float(task[("R3", ag)]["empty_success"]),
                        100 * float(task[("R2", ag)]["empty_success"])))
    parts = []
    specs = [("Offline: val trigger error, all ticks (%)", 2, lambda q: q[2], (0, 0.6), [0, 0.2, 0.4, 0.6]),
             ("Closed loop, expert states (R0): empty cans with p > 0.5 (%)", 3, lambda q: q[3], (0, 100),
              [0, 25, 50, 75, 100])]
    for j, (xl, _, fx, xlim, xt) in enumerate(specs):
        p = Panel(10 + j * 360, 24, 350, 270, xlim, (0, 100), ["Offline accuracy vs closed loop", "Expert-state trigger errors vs closed loop"][j],
                  xl, "empty cans sorted, R3 (%)")
        p.axes(xt, [0, 25, 50, 75, 100], xfmt=lambda v: f"{v:g}")
        for q in pts:
            p.dot(fx(q), q[4], SAMPLER[q[0]])
            p.text(fx(q), q[4], f"e{q[1]}", INK2, 9, dx=6, dy=3)
        parts += p.o
    parts += legend([("F0", C1, "dot"), ("F2", C2, "dot")], 60, 318)
    save(Path(run) / "fig_offline_vs_closed.svg", 730, 340, parts, note)


def _example(run, seed):
    ex = [r for r in read(run, "examples.csv.gz") if int(r["seed"]) == seed]
    out = {}
    for r in ex:
        out.setdefault((r["cond"], r["agent"], r["can"]), []).append(r)
    return out


def pick_seed(run):
    ep = {(r["cond"], r["agent"], int(r["seed"]), r["can"]): r for r in read(run, "episodes.csv")}
    for s in range(11600, 11605):
        if ep[("R0", "-", s, "can_empty")]["outcome_s3"] == "sorted" and \
                ep[("R3", "F0:10", s, "can_empty")]["outcome_s3"] == "crushed" and \
                ep[("R0", "-", s, "can_full")]["outcome_s3"] == "sorted":
            return s
    return 11600


def fig_traj(run, note, seed, field, fname, ylabel, ylim, yt, scale=1.0, extra=None):
    ex = _example(run, seed)
    series = [("R0 expert", ("R0", "-"), REF, "dash"), ("R1 BC grip, F0 e10", ("R1", "F0:10"), C3, "line"),
              ("R3 BC grip + trigger, F0 e10", ("R3", "F0:10"), C1, "line")]
    parts = []
    for j, can in enumerate(("can_empty", "can_full")):
        p = Panel(10 + j * 400, 24, 390, 250, (-3, 3), ylim, f"{'Empty' if j == 0 else 'Full'} can, seed {seed}",
                  "time since the expert-script lift start (s)", ylabel)
        p.axes([-3, -2, -1, 0, 1, 2, 3], yt, yfmt=lambda v: f"{v:g}")
        if extra:
            extra(p, can, ex)
        for label, key, col, kind in series:
            rows = ex.get((*key, can), [])
            if field.startswith("p["):
                src = ex.get(("R0", "-", can), []) if key[0] == "R0" else rows
                pts = [(num(r["t_rel_s"]), num(r["p[F0:10]"])) for r in src]
            else:
                pts = [(num(r["t_rel_s"]), None if num(r[field]) is None else num(r[field]) * scale) for r in rows]
            # R1 drawn wider underneath: on the first can, R1 and R3 are one rollout until a trigger
            p.line(pts, col, dash="4 3" if kind == "dash" else None, width=5 if key[0] == "R1" else 2)
        parts += p.o
    parts += legend([(s[0], s[2], s[3]) for s in series], 60, 300)
    save(Path(run) / fname, 810, 320, parts, note)


def fig_failure_timeline(run, note):
    div = read(run, "divergence.csv")
    ep = {(r["cond"], r["agent"], r["seed"], r["can"]): r for r in read(run, "episodes.csv")}
    parts = []
    for j, ag in enumerate(("F0:10", "F2:10")):
        rows = [d for d in div if d["cond"] == "R3" and d["agent"] == ag and d["can"] == "can_empty"
                and ep[("R3", ag, d["seed"], "can_empty")]["outcome_s3"] != "sorted"]
        rows.sort(key=lambda d: num(d["t_tac20_rel"]) if num(d["t_tac20_rel"]) is not None else 99)
        n = max(len(rows), 1)
        p = Panel(10 + j * 400, 24, 390, 330, (-6, 3), (n + 0.5, 0.5),
                  f"R3 {ag}: {len(rows)} empty-can failures", "time since lift start (s)", "failed empty cans")
        p.axes([-6, -4, -2, 0, 2], [])
        p.vline(0, label="lift start")
        for i, d in enumerate(rows, 1):
            for key, col, shape in (("t_act_dev_rel", REF, "circle"), ("t_p_on_rel", C2, "circle"),
                                    ("t_tac20_rel", C1, "diamond")):
                v = num(d[key])
                if v is not None:
                    p.dot(max(min(v, 3), -6), i, col, r=2.5, shape=shape)
        parts += p.o
    parts += legend([("first grip error > 0.5 mm", REF, "dot"), ("first p > 0.5 (any phase)", C2, "dot"),
                     ("pad force > 20 N", C1, "dot")], 60, 380)
    save(Path(run) / "fig_failure_timeline.svg", 810, 400, parts, note)


def fig_shift(run, note):
    sh = {(r["cond"], r["agent"], r["can"], r["phase"], r["feature"]): r for r in read(run, "shift.csv")}
    curves = {(r["cond"], r["agent"], r["can"]): r for r in read(run, "divergence_curves.csv")}
    parts = []
    rows = [("R0", "-", REF), ("R3", "F0:10", C1), ("R3", "F2:10", C2)]
    phases = ("approach", "CLOSE", "SETTLE", "LIFT")
    for j, (feat, title, scale, xlim, xt) in enumerate((
            ("tactile_N", "Empty cans: pad force (N)", 1, (0, 50), [0, 10, 20, 30, 40, 50]),
            ("grip_cmd_m", "Empty cans: grip command (mm)", 1e3, (0, 42), [0, 10, 20, 30, 40]))):
        p = Panel(10 + j * 290, 24, 280, 300, xlim, (len(phases) * 4 - 0.5, -0.5), title, "p10 - p50 - p90",
                  pad=(70, 10, 30, 34))
        p.axes(xt, [])
        if feat == "tactile_N":
            p.vline(20, label="F_crush")
        for i, ph in enumerate(phases):
            p.text(xlim[0], i * 4 + 1, ph, INK, 9, "end", dx=-6, dy=3)
            for k, (cond, ag, col) in enumerate(rows):
                r = sh.get((cond, ag, "can_empty", ph, feat))
                if not r or num(r["p50"]) is None:
                    continue
                y = i * 4 + k
                p.line([(num(r["p10"]) * scale, y), (num(r["p90"]) * scale, y)], col, width=2)
                p.dot(num(r["p50"]) * scale, y, col, r=3.5)
        parts += p.o
    q = Panel(600, 24, 300, 300, (-20, 300), (0, 3), "Obs distance from R0, same seed",
              "steps after the first grip error > 0.5 mm", "RMS of Δobs / train std")
    q.axes([0, 100, 200, 300], [0, 1, 2, 3])
    q.vline(0)
    for ag, col in (("F0:10", C1), ("F2:10", C2)):
        for can, dash in (("can_empty", None), ("can_full", "4 3")):
            r = curves.get(("R3", ag, can))
            if r:
                q.line([(o, num(r[str(o)])) for o in range(-20, 301)], col, dash=dash)
    parts += q.o
    parts += legend([("R0 expert", REF, "dot"), ("R3 F0 e10", C1, "dot"), ("R3 F2 e10", C2, "dot"),
                     ("curves: solid empty, dashed full", INK2, "line")], 40, 360)
    save(Path(run) / "fig_shift.svg", 910, 380, parts, note)


def diag_bin(f):
    return {"tactile_N": 5.0, "grip_cmd_m": 0.004, "finger_m": 0.004, "tau_norm_Nm": 5.0}[f]


def main(run: Path):
    note = f"Seeds 11600-11699, mu 0.2, pilot checkpoints (train seed 42). Source: runs/{Path(run).name}"
    fig_success(run, note)
    fig_offline_vs_closed(run, note)
    s = pick_seed(run)

    def crush_line(p, can, ex):
        if can == "can_empty":
            p.hline(20, label="F_crush 20 N")

    def thr(p, can, ex):
        p.hline(0.5, label="threshold 0.5")
    fig_traj(run, note, s, "p[F0:10]", "fig_trigger_prob.svg", "p(trigger), F0 e10", (0, 1), [0, 0.5, 1], extra=thr)
    fig_traj(run, note, s, "tactile_N", "fig_tactile.svg", "pad force magnitude (N)", (0, 60), [0, 20, 40, 60],
             extra=crush_line)
    fig_traj(run, note, s, "grip_cmd_m", "fig_grip.svg", "grip command (mm)", (0, 42), [0, 10, 20, 30, 40], scale=1e3)
    fig_failure_timeline(run, note)
    fig_shift(run, note)
