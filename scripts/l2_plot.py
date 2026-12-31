"""L2 pilot learning curves as a dependency-free SVG, read only from saved runs.

    python scripts/l2_plot.py EVAL_RUN TRAIN_RUN_F0 TRAIN_RUN_F2   # writes EVAL_RUN/learning_curves.svg
"""
import json
import sys
from pathlib import Path

COL = {"F0": "#257de0", "F2": "#f47230"}  # dataviz default slots 1-2 (validated light pair)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
W, H, PAD_L, PAD_R, PAD_T, PAD_B = 300, 210, 46, 40, 34, 38


def panel(x0, title, series, ymin, ymax, yfmt, xmax=10):
    """series: {name: [(x, y), ...]}"""
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    sx = lambda x: x0 + PAD_L + (x - 1) / (xmax - 1) * pw
    sy = lambda y: PAD_T + (1 - (y - ymin) / (ymax - ymin)) * ph
    o = [f'<text x="{x0 + PAD_L}" y="18" font-size="12" font-weight="600" fill="{INK}">{title}</text>']
    for i in range(5):
        y = ymin + (ymax - ymin) * i / 4
        o.append(f'<line x1="{x0 + PAD_L}" x2="{x0 + PAD_L + pw}" y1="{sy(y):.1f}" y2="{sy(y):.1f}" stroke="{GRID}"/>')
        o.append(f'<text x="{x0 + PAD_L - 6}" y="{sy(y) + 4:.1f}" font-size="10" text-anchor="end" fill="{INK2}">{yfmt(y)}</text>')
    for x in (1, 2, 3, 5, 10):
        o.append(f'<text x="{sx(x):.1f}" y="{PAD_T + ph + 14}" font-size="10" text-anchor="middle" fill="{INK2}">{x}</text>')
    o.append(f'<text x="{x0 + PAD_L + pw / 2}" y="{H - 6}" font-size="10" text-anchor="middle" fill="{INK2}">epoch</text>')
    ends = sorted((sy(pts[-1][1]), name) for name, pts in series.items())
    lab = {}
    for i, (y, name) in enumerate(ends):  # keep end labels >= 12 px apart
        lab[name] = max(y, lab[ends[i - 1][1]] + 12) if i else y
    for name, pts in series.items():
        c = COL.get(name, INK2)
        dash = ' stroke-dasharray="4 3"' if name == "expert" else ""
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"{dash}/>')
        if name != "expert":
            o += [f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{c}" stroke="#fff" stroke-width="2"/>' for x, y in pts]
        x, y = pts[-1]
        o.append(f'<text x="{sx(x) + 6:.1f}" y="{lab[name] + 4:.1f}" font-size="10" fill="{INK}">{name}</text>')
    return o


def main(eval_run, f0, f2):
    m = json.load(open(Path(eval_run) / "metrics.json"))["summary"]
    tr = {"F0": json.load(open(Path(f0) / "epochs.json")), "F2": json.load(open(Path(f2) / "epochs.json"))}
    runs = {"F0": Path(f0).name, "F2": Path(f2).name}
    cl = lambda key, n: {s: [(int(k.split(":")[1]), 100 * v[key] / v[n]) for k, v in m.items() if k.startswith(runs[s] + ":")]
                         for s in runs}
    ex = m["expert"]
    full, empty = cl("full_sorted", "n_full"), cl("empty_sorted", "n_empty")
    for d in (full, empty):
        for s in d:
            d[s].sort()
    full["expert"] = [(1, 100 * ex["full_sorted"] / ex["n_full"]), (10, 100 * ex["full_sorted"] / ex["n_full"])]
    empty["expert"] = [(1, 100 * ex["empty_sorted"] / ex["n_empty"]), (10, 100 * ex["empty_sorted"] / ex["n_empty"])]
    val = {s: [(e["epoch"], 100 * (1 - e["val"]["by_phase"]["LIFT"]["trig_acc"])) for e in tr[s]] for s in tr}
    body = []
    body += panel(0, "Offline: val trigger error in LIFT (%)", val, 0, 2, lambda y: f"{y:.1f}")
    body += panel(W, "Closed loop: full cans sorted (%)", full, 0, 100, lambda y: f"{y:.0f}")
    body += panel(2 * W, "Closed loop: empty cans sorted (%)", empty, 0, 100, lambda y: f"{y:.0f}")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{3 * W}" height="{H + 22}" font-family="Helvetica, Arial, sans-serif">'
           f'<rect width="100%" height="100%" fill="#ffffff"/>' + "".join(body) +
           f'<text x="{PAD_L}" y="{H + 16}" font-size="10" fill="{INK2}">Seeds 11600-11699 (100 per can type), μ 0.2, '
           f'train seed 42, 20 demos. Dashed: expert (early_max_tare). Source: {Path(eval_run).name}</text></svg>')
    out = Path(eval_run) / "learning_curves.svg"
    out.write_text(svg)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
