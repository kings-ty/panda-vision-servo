"""L2-D2 probe agent (panda_core/learning/grip_diag.py): it reproduces L2-D's R0 and R1, a handover leaves
the rollout on R0's trajectory until the handover, and an offset is applied to the expert's planned grip."""
import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from panda_core.learning import bc, grip_diag as gd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
L2D = ROOT / "runs/2026-12-31_l2_diag_s11600_n100/episodes.csv"
POL = ROOT / "runs/2026-12-31_l2_train_F0_s42/policy_e2.npz"
SEED = 11600
KEYS = ("outcome_s3", "attempts", "f_pad_max_N", "time_s")


def _ref(cond, agent):
    return {r["can"]: r for r in csv.DictReader(open(L2D)) if r["cond"] == cond and r["agent"] == agent
            and int(r["seed"]) == SEED}


def _same(rows, ref):
    return all(str(r[k]) == ref[r["can"]][k] for r in rows for k in KEYS)


@pytest.fixture(scope="module")
def r0():
    return gd.run(SEED, None)


@pytest.fixture(scope="module")
def pol():
    return bc.NumpyPolicy(bc.load_npz(POL))


def test_r0_equals_l2d(r0):
    rows, cans = r0
    assert _same(rows, _ref("R0", "-"))
    c = cans[0]
    ok = ~np.isnan(c["plan"])
    assert np.array_equal(c["plan"][ok], c["cmd"][ok])            # the expert sends what it plans


def test_start_expert_trigger_equals_l2d_r1(pol):
    rows, _ = gd.run(SEED, pol, handover="start", trig="expert")
    assert _same(rows, _ref("R1", "F0:2"))


def test_handover_keeps_r0_until_handover(r0, pol):
    _, cans = gd.run(SEED, pol, handover="CLOSE", trig="bc")
    c, c0 = cans[0], r0[1][0]
    kh = int(np.argmax(c["bc_on"]))
    assert c["phase"][kh] == "CLOSE" and not c["bc_on"][:kh].any()
    assert np.array_equal(np.nan_to_num(c["obs"][:kh]), np.nan_to_num(c0["obs"][:kh]))
    assert np.array_equal(c["cmd"][:kh], c0["cmd"][:kh])


def test_offset_on_planned_grip():
    _, cans = gd.run(SEED, None, delta=1e-3)
    c = cans[0]
    ok = ~np.isnan(c["plan"])
    want = np.clip(c["plan"][ok].astype(np.float64) + 1e-3, 0.0, 0.04)
    assert np.allclose(c["cmd"][ok], want, atol=1e-6)
