"""A4 extension: the headless HSV replay against the real ROS 2 three-node run (docs/track-a/A4.md).

    python scripts/a4_ros_check.py states  OUT          # start states for the seeded ROS runs
    python scripts/a4_ros_check.py replay  OUT          # the same scenes through hsv_replay
    docker build -t pvs-ros docker && docker run --rm -v "$PWD":/repo:ro -v OUT:/out pvs-ros \
        bash /repo/docker/run_check.sh demo seed6000 ...
    python scripts/a4_ros_check.py compare OUT          # metrics.json + table, into OUT

Jobs: "demo" is the unmodified launch file on the keyframe scene; "seedN" is SimScene.reset(N)
+ open_fingers_now(), loaded into the original SimNode by docker/seeded_sim.py. Physics as in
sim_node: no gravity compensation (the HSV servo never had it), noslip_iterations 0.
"""
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from panda_core.control import ArmIK  # noqa: E402
from panda_core.eval.hsv_replay import HsvServo  # noqa: E402
from panda_core.sim import SimScene  # noqa: E402
from panda_core.sim.robot import SimRobot  # noqa: E402

SEEDS = list(range(6000, 6010))
DEMO_RUNS = 3
JOBS = ["demo"] * DEMO_RUNS + [f"seed{s}" for s in SEEDS]
LIFTED = 0.10            # m, object z rise that counts as lifted (as in A4)
T_TOL = 0.10             # s, GRASP entry time agreement (criterion)
AGREE_MIN = 12           # of 13


def _start(scene: SimScene, job: str) -> SimRobot:
    m, d = scene.model, scene.data
    m.opt.noslip_iterations = 0
    if job == "demo":
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        mujoco.mj_forward(m, d)
        robot = SimRobot(scene, gravcomp=False)
    else:
        scene.reset(int(job[4:]), "home")
        robot = SimRobot(scene, gravcomp=False)
        robot.open_fingers_now()
    return robot


def states(out: Path):
    (out / "states").mkdir(parents=True, exist_ok=True)
    s = SimScene()
    m = s.model
    for job in dict.fromkeys(JOBS):
        if job == "demo":
            continue
        _start(s, job)
        d = s.data
        json.dump(dict(name=job, dims=[m.nq, m.nv, m.nu], qpos=d.qpos.tolist(),
                       qvel=d.qvel.tolist(), ctrl=d.ctrl.tolist()),
                  open(out / "states" / f"{job}.json", "w"))
    print("states written for", [j for j in dict.fromkeys(JOBS) if j != "demo"])


def replay(out: Path):
    s = SimScene()
    res = {}
    for job in dict.fromkeys(JOBS):
        robot = _start(s, job)
        d = s.data
        t0 = float(d.time)
        hsv = HsvServo(s, robot)
        z0 = float(d.xpos[s.object_body][2])
        zmax = [z0]
        robot.hooks.append(lambda m_, d_: zmax.__setitem__(0, max(zmax[0], float(d_.xpos[s.object_body][2]))))
        log, last = [], None
        orig = hsv.node.on_joints

        def on_joints(msg, orig=orig):
            nonlocal last
            orig(msg)
            if hsv.node.state != last:
                last = hsv.node.state
                log.append(dict(state=last, t=float(d.time) - t0, q=list(msg.position)))
        hsv.node.on_joints = on_joints
        final = hsv.run(60.0)
        p = d.xpos[s.object_body]
        res[job] = dict(final_state=final, obj_z0=z0, obj_zmax=zmax[0], final_obj=p.tolist(), transitions=log)
        print(job, final, f"lift {1e3 * (zmax[0] - z0):.0f} mm")
    s.close()
    json.dump(res, open(out / "replay.json", "w"), indent=1)


def _summ(r: dict, ik: ArmIK) -> dict:
    tr = r["transitions"]
    g = next((x for x in tr if x["state"] == "GRASP"), None)
    t_start = tr[0]["t"] if tr and tr[0]["t"] is not None else 0.0
    hand_z = float(ik.fk(np.array(g["q"][:7]))[0][2]) if g and g.get("q") else None
    return dict(final_state=r["final_state"],
                lifted=bool(r["obj_zmax"] is not None and r["obj_zmax"] - r["obj_z0"] > LIFTED),
                lift_mm=None if r["obj_zmax"] is None else 1e3 * (r["obj_zmax"] - r["obj_z0"]),
                t_grasp=None if g is None or g["t"] is None else g["t"] - t_start,
                hand_z_at_grasp_mm=None if hand_z is None else 1e3 * hand_z,
                final_obj=r["final_obj"], states=[x["state"] for x in tr])


def compare(out: Path):
    s = SimScene()
    ik = ArmIK(s.model)
    rep = json.load(open(out / "replay.json"))
    rows = []
    demo_i = 0
    for job in JOBS:
        name = job
        if job == "demo":
            demo_i += 1
            name = f"demo{demo_i}"
        f = out / f"{name}.json"
        if not f.exists() or not f.read_text().strip():
            rows.append(dict(job=name, ros=None, replay=_summ(rep[job], ik), agree=False, note="no ROS result"))
            continue
        ros, rp = _summ(json.loads(f.read_text()), ik), _summ(rep[job], ik)
        same = ros["final_state"] == rp["final_state"] and ros["lifted"] == rp["lifted"]
        dt = None if ros["t_grasp"] is None or rp["t_grasp"] is None else ros["t_grasp"] - rp["t_grasp"]
        rows.append(dict(job=name, ros=ros, replay=rp, agree=same, dt_grasp_s=dt,
                         dz_hand_mm=None if ros["hand_z_at_grasp_mm"] is None or rp["hand_z_at_grasp_mm"] is None
                         else ros["hand_z_at_grasp_mm"] - rp["hand_z_at_grasp_mm"],
                         final_obj_diff_mm=1e3 * float(np.linalg.norm(np.subtract(ros["final_obj"], rp["final_obj"])))
                         if ros["final_obj"] and rp["final_obj"] else None))
    k = sum(r["agree"] for r in rows)
    dts = [abs(r["dt_grasp_s"]) for r in rows if r["agree"] and r.get("dt_grasp_s") is not None]
    gate = dict(outcome_agree_ge_12_of_13=k >= AGREE_MIN,
                grasp_time_within_0p1s=bool(dts) and max(dts) <= T_TOL)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "panda_core", "docker", "scripts", "src"],
                                cwd=REPO, capture_output=True, text=True).stdout.strip())
    json.dump(dict(commit=commit, dirty=dirty, seeds=SEEDS, demo_runs=DEMO_RUNS, lifted_m=LIFTED,
                   agree=k, n=len(rows), max_abs_dt_grasp_s=max(dts) if dts else None, gate=gate, rows=rows),
              open(out / "metrics.json", "w"), indent=1)
    print(f"agree {k}/{len(rows)}  max |dt GRASP| {max(dts) if dts else None}  gate {gate}")
    for r in rows:
        ro, rp = r["ros"], r["replay"]
        print(f"{r['job']:9s} ROS {ro['final_state'] if ro else '-':6s} lift {ro['lift_mm'] if ro else 0:5.0f} | "
              f"replay {rp['final_state']:6s} lift {rp['lift_mm']:5.0f} | agree {r['agree']!s:5s} "
              f"dt {r.get('dt_grasp_s') if r.get('dt_grasp_s') is None else round(r['dt_grasp_s'], 3)}")


if __name__ == "__main__":
    {"states": states, "replay": replay, "compare": compare}[sys.argv[1]](Path(sys.argv[2]))
