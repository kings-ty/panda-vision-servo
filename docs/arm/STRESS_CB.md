# ARM step 1 stress test: slippery cans (C) and knocked-over cans (B)

**Status:** exploration, 2026-12-28 (user: "해봐 c,b 고고"). It has no pass/fail criteria. It maps where step 1's pipeline breaks, so that the next problem can be chosen. It uses exploration seeds 9000–9019 only; evaluation seeds are kept unseen.

## Why
Step 1 sorted 200/200 cans, but under easy conditions ([S1.md](S1.md), "What this shows"). Before choosing a harder problem, the unchanged pipeline is run under harder conditions, one axis at a time.

## Conditions (20 seeds × 2 cans each)
- **C, friction.** Finger–can sliding friction μ ∈ {1.0, 0.7, 0.5, 0.4, 0.3, 0.2}, cans upright.
  - Set on both fingers and both cans, so the pair's max is μ.
  - Floor and bins keep 1.0.
  - Gripper as in A4 (kp 350).
- **B, knocked over.** Which cans start on their side, at μ 1.0: none / the empty one / the full one / both.
  - Random yaw; a lying can's spot keeps half its length clear of the other can.
- **Pipeline unchanged.** pose_gt, the yaw-free upright estimate and the A4 grasp. For a lying can, the controller still assumes it stands upright. That is the point of the test, not a bug.

## Output
Outcome counts per condition and per can (sorted / wrong bin / floor / not moved), in `runs/<date>_arm_stress_cb_s9000/`.

## Results (2026-12-28)
Run: [`runs/2026-12-28_arm_stress_cb_s9000/`](../../runs/2026-12-28_arm_stress_cb_s9000/). Sorted out of 20 per can.

| condition | empty can (15 g) | full can (350 g) |
|---|---|---|
| μ 1.0 / 0.7 / 0.5 / 0.4 | 20 / 20 / 20 / 20 | 20 / 20 / 20 / 20 |
| μ 0.3 | 19 | **0** |
| μ 0.2 | **1** | **0** |
| lying: none | 20 | 20 |
| lying: the empty can | **0** | 20 |
| lying: the full can | 20 | **0** |
| lying: both | **0** | **0** |

**C, friction: a cliff between μ 0.4 and 0.3 for the full can.**
- At μ 0.3, the full can slips out during the lift in 20/20 runs, both attempts. The lift check catches it, so the can stays where it was (16 "not moved", 4 pushed aside).
- **Why:** the A4 gripper (kp 350) squeezes about 11 N. Under the default pyramidal cone, B1 stage 2 measured slip at about half the nominal μ.
- At μ 0.2, the 15 g can also fails: it slides out sideways while the fingers close ("empty after close"), and is pushed out of the start area.

**B, knocked over: 0/20 for every lying can.**
- The controller still assumes an upright can. It closes 10 mm below the top of a can that is not there, closes on nothing, retries, and pushes the lying can aside.
- The other, upright can is unaffected.

**Label caveat.** There is no table, so "floor" here mostly means "pushed out of the start area", not "dropped from a height". Final heights were 0–5 mm, or 33 mm for a lying can. A later step should split "displaced" from "dropped".

**Video:** [`docs/media/arm_stress_cb.mp4`](../media/arm_stress_cb.mp4) shows exploration seed 9000, the first seed, under μ 0.3, μ 0.2 and both cans lying. The outcomes printed in the clip match the stress run's rows for that seed.

## What this suggests (not decided)
- **C becomes a real problem only with a cost on squeezing.** A plain fix is to squeeze harder (B1's kp 1400 holds 1 kg). But an empty aluminium can crushes under a hard squeeze, so the gripper would need to know which can it holds, how heavy and how slippery: B1's weighing and tactile friction estimate.
  - Crushing is not simulated. It would be a modelled force limit on the empty can, stated as such.
- **B needs the orientation.** With GT orientation, a lying can can still be grasped from above, closing across its diameter. Whether it rolls away during the close is the open question.
