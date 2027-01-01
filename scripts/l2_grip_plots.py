"""L2-D2 figures as dependency-free SVG, read only from the run's CSV files.

    python scripts/l2_grip.py plots RUN     # writes RUN/fig_*.svg
"""
import math
from pathlib import Path

from l2_diag_plots import C1, C2, C3, GRID, INK, INK2, REF, Panel, legend, num, read, save

ORDER = ("approach", "DESCEND", "CLOSE", "SETTLE", "LIFT", "TRIGGER", "LIFT_SETTLE", "TIGHTEN", "TRANSPORT", "PLACE",
         "release", "recover")
AGENTS = [f"{s}:{e}" for s in ("F0", "F2") for e in (1, 2, 3, 5, 10)]
CAN = {"can_empty": "empty can", "can_full": "full can"}


def lg(v, lo=0.01):
    return math.log10(max(v, lo))


def fig_expert_actions(run):
    rows = read(run, "expert_actions.csv")
    W, H = 900, 300
    phases = [p for p in ORDER if any(r["phase"] == p for r in rows)]
    p = Panel(0, 0, W, H - 30, (-0.5, len(phases) - 0.5), (-1, 41),
              "Expert finger target by phase (train split, 14 episodes): p10-p90 bar, min-max whisker, median dot",
              ylabel="finger target (mm)")
    p.axes([], [0, 10, 20, 30, 40])
    for i, ph in enumerate(phases):
        p.text(i, -1, ph, color=INK2, size=9, anchor="middle", dy=14)
        for can, dx, col in (("can_empty", -0.15, C1), ("can_full", 0.15, C2)):
            r = next((x for x in rows if x["phase"] == ph and x["can"] == can), None)
            if r is None:
                continue
            x = i + dx
            p.line([(x, num(r["grip_min_mm"])), (x, num(r["grip_max_mm"]))], col, width=1)
            p.line([(x, num(r["grip_p10_mm"])), (x, num(r["grip_p90_mm"]))], col, width=6)
            p.dot(x, num(r["grip_p50_mm"]), col, r=3.5)
    o = p.o + legend([("empty can", C1, "dot"), ("full can", C2, "dot")], 60, H - 12)
    save(run / "fig_expert_actions.svg", W, H, o, "source: expert_actions.csv")


def fig_trajectory(run, seed="11600"):
    rows = [r for r in read(run, "examples.csv.gz") if r["seed"] == seed]
    W, H = 980, 560
    o = []
    runs = [("R0", "-", REF, "expert (R0)", None), ("HO:start:expert", "F0:2", C1, "BC F0 e2 (R1)", None),
            ("HO:start:expert", "F2:10", C2, "BC F2 e10 (R1)", None)]
    for col_i, can in enumerate(("can_empty", "can_full")):
        sub = [r for r in rows if r["can"] == can]
        r0 = [r for r in sub if r["cond"] == "R0"]
        if not r0:
            continue
        tmax = max(int(r["k"]) for r in sub) * 0.01
        x0 = col_i * W / 2
        pa = Panel(x0, 0, W / 2, 260, (0, min(tmax, 30)), (-1, 41), f"Finger target, seed {seed}, {CAN[can]}",
                   ylabel="mm")
        pa.axes(range(0, int(min(tmax, 30)) + 1, 5), [0, 10, 20, 30, 40])
        pb = Panel(x0, 270, W / 2, 260, (0, min(tmax, 30)), (0, 100), "Pad normal force on the can (evaluation)",
                   xlabel="time from the can's start (s)", ylabel="N")
        pb.axes(range(0, int(min(tmax, 30)) + 1, 5), [0, 20, 40, 60, 80, 100])
        pb.hline(20, label="F_crush 20 N")
        for cond, ag, col, _, _ in runs:
            tr = [r for r in sub if r["cond"] == cond and r["agent"] == ag]
            pts = [(int(r["k"]) * 0.01, num(r["cmd_mm"])) for r in tr]
            pa.line(pts, col, width=2 if cond != "R0" else 3)
            if cond != "R0":
                pa.line([(int(r["k"]) * 0.01, num(r["plan_mm"])) for r in tr], col, dash="3 3", width=1)
            pb.line([(int(r["k"]) * 0.01, num(r["pad_N"])) for r in tr], col, width=1.5)
        # phase starts of R0
        last = None
        for r in r0:
            if r["phase"] in ("DESCEND", "CLOSE", "LIFT", "TRANSPORT") and r["phase"] != last:
                pa.vline(int(r["k"]) * 0.01, color=GRID, dash="2 2", label=r["phase"])
            last = r["phase"]
        o += pa.o + pb.o
    o += legend([(lab, col, "line") for _, _, col, lab, _ in runs] + [("expert query in the BC state", INK2, "dash")],
                60, H - 14)
    save(run / "fig_trajectory.svg", W, H, o, "source: examples.csv.gz (every 2nd step); dashed = g_planned")


def fig_force_vs_error(run):
    rows = read(run, "force_vs_error.csv")
    W, H = 760, 420
    p = Panel(0, 0, W, H - 30, (-5, 41), (0, 110),
              "Peak pad force vs the largest over-grip while touching the can (BC tighter than the expert)",
              xlabel="max over-grip in contact (mm); offsets: -delta", ylabel="peak pad force (N)")
    p.axes([0, 10, 20, 30, 40], [0, 20, 40, 60, 80, 100])
    p.hline(20, label="F_crush 20 N")
    for r in rows:
        x, y = num(r["max_overgrip_contact_mm"]), num(r["f_pad_max_N"])
        if x is None or y is None:
            continue
        if r["cond"].startswith("D:"):
            continue
        p.dot(min(max(x, -5), 41), min(y, 110), C1 if r["can"] == "can_empty" else C2, r=2.2)
    for r in rows:                          # offsets on top
        x, y = num(r["max_overgrip_contact_mm"]), num(r["f_pad_max_N"])
        if r["cond"].startswith("D:") and x is not None:
            p.dot(min(max(x, -5), 41), min(y, 110), INK, r=3, shape="diamond")
    o = p.o + legend([("BC grip (R1), empty can", C1, "dot"), ("BC grip (R1), full can", C2, "dot"),
                      ("expert + constant offset", INK, "dot")], 60, H - 12)
    save(run / "fig_force_vs_error.svg", W, H, o, "source: force_vs_error.csv (all 10 checkpoints, seeds 11600-11699)")


def fig_first_error(run):
    rows = [r for r in read(run, "first_error_summary.csv") if r["cond"] == "HO:start:expert" and r["can"] == "can_empty"]
    starts = [r for r in read(run, "r0_phase_starts.csv") if r["can"] == "can_empty"]
    W, H = 860, 400
    p = Panel(0, 0, W, H - 40, (0, 9), (-0.5, len(AGENTS) - 0.5),
              "First events after the start of the empty can, BC grip + expert trigger (R1): median over seeds",
              xlabel="time from the can's start (s)", pad=(70, 12, 30, 34))
    p.axes(range(0, 10), [], yfmt=lambda y: "")
    for r in starts:
        p.vline(num(r["t_median_s"]), color=GRID, dash="2 2", label=r["phase"])
    ev = (("k_err_0.5_median_s", C1, "circle", "error > 0.5 mm"), ("k_err_2.0_median_s", C2, "circle", "error > 2 mm"),
          ("k_obs_div_median_s", C3, "circle", "obs divergence > 1 std"), ("k_pad20_median_s", INK, "diamond", "pad force > 20 N"))
    for j, ag in enumerate(AGENTS):
        r = next((x for x in rows if x["agent"] == ag), None)
        y = len(AGENTS) - 1 - j
        p.text(0, y, ag.replace(":", " e"), color=INK2, size=10, anchor="end", dx=-8, dy=4)
        if r is None:
            continue
        for key, col, shape, _ in ev:
            v = num(r[key])
            if v is not None:
                p.dot(v, y, col, r=4, shape=shape)
    o = p.o + legend([(lab, col, "dot") for _, col, _, lab in ev], 60, H - 14)
    save(run / "fig_first_error_timeline.svg", W, H, o, "source: first_error_summary.csv; dashed lines: R0 phase starts (median)")


def fig_similarity(run):
    pts = read(run, "nn_scatter.csv")
    bins = read(run, "nn_similarity_bins.csv")
    W, H = 760, 400
    xmax = max(num(r["nn_dist"]) for r in pts)
    p = Panel(0, 0, W, H - 30, (0, xmax * 1.02), (-2, math.log10(40)),
              "Train windows: cross-episode nearest neighbour - observation distance vs expert action difference",
              xlabel="1-NN distance (RMS, train std units)", ylabel="|action difference| (mm, log)")
    p.axes([round(xmax * f, 2) for f in (0, 0.25, 0.5, 0.75, 1)], [-2, -1, 0, 1], yfmt=lambda y: f"{10 ** y:g}")
    for r in pts:
        p.dot(num(r["nn_dist"]), lg(num(r["action_diff_mm"])), REF, r=1.6)
    mid = [((num(b["dist_lo"]) + num(b["dist_hi"])) / 2, b) for b in bins]
    p.line([(x, lg(num(b["da_p50_mm"]))) for x, b in mid], C1)
    p.line([(x, lg(num(b["da_p90_mm"]))) for x, b in mid], C2)
    p.line([(x, lg(num(b["da_max_mm"]))) for x, b in mid], INK, dash="4 3", width=1)
    o = p.o + legend([("median", C1, "line"), ("p90", C2, "line"), ("max", INK, "dash"), ("4000 sampled windows", REF, "dot")],
                     60, H - 12)
    save(run / "fig_similarity.svg", W, H, o, "source: nn_scatter.csv, nn_similarity_bins.csv; values below 0.01 mm drawn at 0.01")


def fig_open_closed(run):
    rows = read(run, "open_vs_closed.csv")
    W, H = 980, 620
    o = []
    for j, can in enumerate(("can_empty", "can_full")):
        p = Panel(0, j * 290, W, 280, (-0.5, len(ORDER) - 0.5), (-2, math.log10(40)),
                  f"Grip-target MAE by phase, {CAN[can]}: open loop on expert (R0) states vs closed loop (R1), one point per checkpoint",
                  ylabel="MAE (mm, log)")
        p.axes([], [-2, -1, 0, 1], yfmt=lambda y: f"{10 ** y:g}")
        for i, ph in enumerate(ORDER):
            p.text(i, -2, ph, color=INK2, size=9, anchor="middle", dy=14)
            for mode, dx, col, shape in (("open:R0_eval", -0.15, C1, "circle"), ("closed:R1", 0.15, C2, "diamond")):
                for r in rows:
                    if r["mode"] == mode and r["phase"] == ph and r["can"] == can and int(r["n"]) >= 20:
                        p.dot(i + dx, lg(num(r["mae_mm"])), col, r=3, shape=shape)
        o += p.o
    o += legend([("open loop: policy on R0 states, label = expert command", C1, "dot"),
                 ("closed loop: BC grip acting (R1), label = expert planned grip in that state", C2, "dot")], 60, H - 14)
    save(run / "fig_open_vs_closed.svg", W, H, o, "source: open_vs_closed.csv (phases with n >= 20)")


def fig_offset(run):
    rows = read(run, "offset_summary.csv")
    ds = sorted({num(r["delta_mm"]) for r in rows})
    pos = {d: i for i, d in enumerate(ds)}
    W, H = 980, 330
    pa = Panel(0, 0, W / 2, H - 30, (-0.5, len(ds) - 0.5), (0, 1.02), "Expert grip + constant offset: task outcome",
               xlabel="offset (mm; negative = tighter)", ylabel="rate")
    pa.axes([], [0, 0.25, 0.5, 0.75, 1.0])
    pb = Panel(W / 2, 0, W / 2, H - 30, (-0.5, len(ds) - 0.5), (0, 80), "Peak pad force (median over seeds)",
               xlabel="offset (mm; negative = tighter)", ylabel="N")
    pb.axes([], [0, 20, 40, 60, 80])
    pb.hline(20, label="F_crush 20 N")
    for p in (pa, pb):
        for d in ds:
            p.text(pos[d], p.ylim[0], f"{d:g}", color=INK2, size=9, anchor="middle", dy=14)
    get = lambda can, k: [(pos[num(r["delta_mm"])], num(r[k])) for r in sorted(rows, key=lambda r: num(r["delta_mm"]))
                          if r["can"] == can]
    pa.line(get("can_empty", "success"), C1)
    pa.line(get("can_full", "success"), C2)
    pa.line(get("can_empty", "crush_rate"), INK, dash="4 3")
    for x, y in get("can_empty", "success"):
        pa.dot(x, y, C1, r=3)
    for x, y in get("can_full", "success"):
        pa.dot(x, y, C2, r=3)
    pb.line(get("can_empty", "peak_N_median"), C1)
    pb.line(get("can_full", "peak_N_median"), C2)
    o = pa.o + pb.o + legend([("empty can sorted", C1, "line"), ("full can sorted", C2, "line"),
                              ("empty can crushed", INK, "dash")], 60, H - 12)
    save(run / "fig_offset.svg", W, H, o, "source: offset_summary.csv (0 = R0; +-2 and +-4 mm extend the spec's grid)")


def main(run):
    run = Path(run)
    for f in (fig_expert_actions, fig_trajectory, fig_force_vs_error, fig_first_error, fig_similarity, fig_open_closed,
              fig_offset):
        f(run)
