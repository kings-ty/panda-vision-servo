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
