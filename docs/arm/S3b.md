# ARM-style step 3b — grip control from the literature

**Status:** plan approved 2026-12-30 ("구현을 하라고"); implemented and explored on development seeds 9000–9019; evaluation run once on 9500–9599: **only M3 passes the task criterion; no new method passes its own second criterion** (below). Step 3's evaluation ([S3.md](S3.md)) is frozen and is not changed by this step.

**Why.** In step 3 the best strategy (`weigh_max_escalate`) passes by dropping a slipping full can and re-grasping at full force. The lift-time torque trigger uses finite-difference joint accelerations. This step tries three published methods on the same task. The user chose them (2026-12-30): two grip controllers and one load estimator. Simulator tuning (noslip, timestep) and vision/language force prediction are out of scope.

## Methods, and how each maps onto this simulator
### M1 `slip_step`: per-finger slip detection, step up the grip
Source: Wong & Zhu, *Calibration-free per-finger force-feedback slip control for grasping by anthropomorphic hand with tri-axial tactile sensors*, Frontiers in Robotics and AI 13:1735467 (2026).
- **Paper (verbatim parts):**
  - baseline = mean of the first 20 tri-axial readings at contact;
  - 50 Hz sampling;
  - slip = change of the baseline-subtracted resultant tangential force between consecutive readings;
  - on slip, raise the motor command by a fixed step, up to a limit.
  - Threshold values were tuned offline. The equations' middle section (thresholds, step sizes) could only be read as a summary, so no paper constants are used.
- **Here:**
  - Sensor: `tactile3()` per pad. Normal = the closing-axis component; tangential = the other two.
  - Baseline: mean of the first 20 samples after CLOSE settles.
  - Detection: at 50 Hz, Δ‖f_t − f_t,0‖ > Δ_th on either pad. The grip force command then rises by δ N, up to fully closed.
  - Start grip: the gentle grip (0.75 · F_crush), as in `fixed_gentle`.
  - Active from LIFT to the start of RELEASE.
  - Δ_th and δ are tuned on exploration seeds.

### M2 `admit`: adaptive admittance control of the grip
Source: Pavlic, Geier, Markert, Burschka, *Control Architecture for Safe Grasping of Fragile Objects Using a Coarse Position-Controlled Gripper*, arXiv 2609.12737 (IROS 2026). Read in full.
- **Paper:**
  - Eq. 10–12: desired normal force from the tangential force, with no mass or friction known:
    - ḟ_t = Δ‖f_t‖/Δt;
    - f_n,0 ← max(f_min, f_n,0 + k_i ḟ_t Δt);
    - f_n,d = min(f_max, f_n,0 + k_s ‖f_t‖).
  - Eq. 13: M Δp̈ + D Δṗ + K Δp = f_n,d − f_n, with Δp added to the gripper's position command.
  - Constants: k_i = k_s = 3, f_min = 0.6 N, f_max = 40 N; M, D, K = 0.7, 100, 30 (units not stated).
  - Forces come from 6-axis fingertip F/T sensors. Their geometry-aware step (Eq. 2–9) finds the contact point on a hemispherical tip.
- **Here:**
  - Same Eq. 10–13 on `tactile3()`, per pad, averaged over the two pads. The geometry step is not needed: the pads are flat with a known normal. This is a stated deviation.
  - Δp acts on the finger target (m). Eq. 13's gains are rescaled for kp 1400 N/m and a 0.01 s control period; the rescaling is recorded.
  - f_max = fully closed (≈ 46 N).
  - Start: the controller starts at contact (CLOSE), as in the paper, and runs until RELEASE.
  - k_i, k_s start at the paper's values; tuning on exploration seeds is recorded.
- **Expected risk** (from step 3): the tangential preload left by closing (up to 1.5 N per pad) and the palm push (about 1 N) also enter ‖f_t‖. Baseline subtraction, as in M1, is tried if needed.

### M3 `early_max_mo`: momentum observer for the lift-time load
Source: the standard generalized-momentum residual (De Luca et al.; Haddadin et al. survey, IEEE T-RO 2017).
- **Residual:**
  - r(t) = K_O [ M(q)q̇ − ∫ (τ_ext + Ṁq̇ − C(q,q̇)q̇ − D q̇ + r) dt − p(0) ], with `external_torque()` = τ − g − C q̇.
  - Ṁ comes from M(q) between control ticks. No joint acceleration is differentiated, and M is not inverted.
  - r approaches the torque of the payload: r ≈ m · J_pᵀ(0, 0, g).
  - The arm's own dynamics come from the model (`mass_matrix`), as now.
- **Use:** in place of LiftLoad's finite-difference compensation, in a copy of `early_max_tare` called `early_max_mo`. The same TARE-hold tare, threshold M_TRIGGER_TARE and fallback are kept. K_O is chosen on exploration seeds.
- `early_max_tare` stays as it is, for comparison.

## Seeds
- **Exploration:** 9000–9059, seen in step 3.
- **Evaluation:** 9500–9599, unseen, run once. The ranges 9100–9499 belong to steps 1–4.
- **Grid and setting:**
  - μ ∈ {1.0, 0.7, 0.5, 0.4, 0.3, 0.2}, F_crush ∈ {10, 20, 30}, 600 cans of each kind per cell;
  - torque noise σ 0.10 Nm, tactile3 σ 0.10 N;
  - setting B (neighbour avoidance + palm clearance 3 mm), as in the step 3 evaluation.
- **Strategies:**
  - new: M1, M2, M3;
  - reference, re-run unchanged on the new seeds: fixed_max, fixed_gentle, weigh_max_escalate and early_max_tare.

## Completion criteria (at F_crush 20, on evaluation seeds)
1. **Task (each of M1, M2, M3):**
   - empty sorted ≥ 0.95;
   - full sorted ≥ 0.95;
   - empty crushed ≤ 0.02.
   This is step 3's criterion 1.
2. **Holding without drop-and-retry (M1, M2):**
   - full cans sorted on the first attempt ≥ 0.95.
   - The mean transport pad force on full cans is reported, next to weigh_max_escalate's.
3. **Load estimate (M3):**
   - On the μ 1.0 episodes, the RMS error of the lift-time load estimate is computed during LIFT, against the true can mass and after the first 0.1 s.
   - The criterion is RMS(M3) ≤ RMS(finite difference), for both cans.
   - No empty-can trigger (0/600).

**Not a criterion:** beating weigh_max_escalate on score. The reference is near the ceiling, and that gap is reported as it comes out.

## Tests (written before the implementation)
- **Hook off by default:** the new grip-control hook in `GraspController` is off by default. A4, B1 and step 3 tests pass unchanged.
- **M1 detector,** on synthetic tactile traces:
  - constant tangential force → no step;
  - a jump > Δ_th → one step of δ;
  - the command never passes fully closed;
  - a baseline offset alone → no step.
- **M2 law,** on synthetic traces:
  - Eq. 10–12 as written (floor f_min, cap f_max, the integral term);
  - Eq. 13 converges to the steady force K_e/(K + K_e) · f_n,d on a spring contact model (paper Eq. 17).
- **M2 closed loop** (seed 9000, μ 1): the empty can's transport pad force is below 10 N, and the full can is sorted.
- **M3 observer:**
  - Free arm with no load, on a planned lift: |r| stays below a bound, so no load is seen.
  - A known mass attached at the TCP: the estimate is within 10% after 0.3 s.
  - At rest, it agrees with the static estimate.
- **Full suite passes.**

## Deliverables
- Code on branch `arm/s3b-adaptive`.
- An exploration record, then the evaluation run in `runs/`.
- Results and failures written here.

## Found while implementing: the inertia term was zero
`mass_matrix` returned zeros under MuJoCo 3.3 (`mj_crb` no longer fills qM; `mj_makeM` does). Every M(q) q̈ term before this step was 0: step 3's `LiftLoad` and B1's `moving_regression` compensated damping only. The details are in [S3.md, Correction](S3.md#correction-2026-12-30-the-inertia-term-was-zero).
- **Found by M3's free-arm test:** an empty hand in a fast move read up to 0.178 kg (observer) and 0.188 kg (finite difference). With the simulator's own M it stayed within 0.009 kg.
- **Fixed** with a regression test. In this step, every torque strategy (including the re-run `early_max_tare`) uses the corrected M.
- **On development seeds** the empty can's largest lift reading under `early_max_tare` fell from 0.137 kg (step 3, run 13) to 0.052 kg. M_TRIGGER_TARE (0.18 kg) is unchanged.

## Exploration (development seeds 9000–9019, F_crush 20, setting B; 120 cans of each kind)
Runs: `runs/2026-12-30_arm_s3_explore_s9000`, `_2` … `_6` (the overrides are in each config's `s3b`). These are tuning numbers, not results.

| run | change | empty sorted / crushed | full sorted (first attempt) |
|---|---|---|---|
| _2 | M1 Δ_th 0.5, δ 5 | 0.45 / 0.53 | 0.98 (0.98) |
| _2 | M2 `admit` (paper k_i = k_s = 3) | 0.99 / 0 | 0.84 (0.75) |
| _2 | M2 `admit_base` | 0.97 / 0.01 | 0.87 (0.72) |
| _2 | M2 `admit_up` (Eq. 11 only rising) | 0 / 1.00 | 1.00 |
| _2 | M3 K_O 30 | 1.00 / 0 | 0.96; RMS empty 0.027 vs FD 0.026, full 0.41 vs 0.38 |
| _2 | ref `early_max_tare` (M fixed) | 0.99 / 0 | 0.99 (0.99) |
| _2 | ref `weigh_max_escalate` | 0.97 / 0.01 | 0.99 (0.79) |
| (no suffix) | M1 Δ_th 1.0; M2 k_s 6 (both); M3 K_O 100 | M1 0.94 / 0.05; admit 0.71 / 0.29; base 0.88 / 0.12; M3 1.00 / 0 | M1 0.92; admit 0.92; base 0.91; M3 0.98 |
| _3 | M1 Δ_th 2.0 | 1.00 / 0 | 0.90 (0.75) |
| _4 | M1 Δ_th 1.0, δ 2, no detection while placing | 0.99 / 0 | 0.85 (0.83) |
| _5 | `admit_base` k_s 4.5 | 0.99 / 0 | 0.87 (0.85) |
| _6 | M1 Δ_th 1.0, δ 5, no detection while placing | 0.99 / 0 | 0.92 (0.92) |

### What was found
- **M1 fired on placing.** Of the first false steps on empty cans, 48 of 72 were in PLACE / PLACE_GUARDED. Setting the can down changes the tangential force as slip does. The paper validated vertical lifts only. Detection now stops at PLACE; the last command is held.
  - With the gentle grip at 15 N and F_crush 20 N, one 5 N false step crushes the can. Smaller steps (2 N) were too slow for the transport drops.
- **M2 has a trade-off here.** f_n,d grows with ‖f_t‖, and ‖f_t‖ holds more than the weight: the closing preload, the palm push and sensor noise. A k_s high enough for μ 0.2 (6) crushes empty cans (29%, 12% with baseline subtraction). The paper's k_s 3 drops full cans at low μ. As written (signed Eq. 11), the grip also *falls* once a can slides, because the sliding tangential force μ_k f_n is below the weight.
  - The one-sided variant integrates positive noise and ratchets every grip to fully closed: rejected.
- **M3 did not beat finite differences.** At K_O = 100 and dt = 0.01 s (K_O dt = 1) the discrete observer is exactly the finite-difference estimate; RMS agreed to 6 digits. At K_O = 30 it lags (33 ms) and the RMS is slightly worse.
  - The load error is systematic, not noise. Both estimators dip by the same 12% mid-lift on a held 0.35 kg can (seed 9000, test trace), from the point-weight regressor at the TCP.

### Frozen for the evaluation
- **M1 `slip_step`:** Δ_th 1.0 N, δ 5 N, 50 Hz, baseline of 20 readings in SETTLE, no detection from PLACE on.
- **M2:**
  - `admit`: the paper's k_i = k_s = 3, f_min 0.6 N, f_max fully closed, M, D, K = 0.002, 0.1, 0.05 (force units, K_e = 1).
  - `admit_base`: the same with baseline subtraction (10 samples at the start of SETTLE) and k_s 4.5.
- **M3 `early_max_mo`:** K_O 30 (a gain at which it is an observer, not the finite difference); M_TRIGGER_TARE 0.18 kg.
- **References re-run unchanged:** fixed_max, fixed_gentle, weigh_max_escalate, early_max_tare (now with the corrected M).
- **Expectation before the run:** on development seeds no new method reached criterion 1 except M3. M1 and M2 are expected to fail it on full cans at μ ≤ 0.3.

## Evaluation (seeds 9500–9599, run once, 2026-12-30)
Run: [runs/2026-12-30_arm_s3_eval3b_s9500](../../runs/2026-12-30_arm_s3_eval3b_s9500), code at commit 5df7e44 (frozen before the run). 100 seeds × 6 μ: 600 cans of each kind per cell. No sim instability, no pool reruns; 57 min.

Empty sorted / empty crushed / full sorted (first attempt) / score of 1200:

| strategy | F_crush 10 | F_crush 20 | F_crush 30 |
|---|---|---|---|
| fixed_max (ref) | 0 / 1.000 / 1.000 (1.000) / 0 | same | same |
| fixed_gentle (ref) | 1.000 / 0 / 0.332 (0.330) / 7980 | 1.000 / 0 / 0.775 (0.747) / 10495 | 0.997 / 0 / 0.897 (0.887) / 11055 |
| weigh_max_escalate (ref, S3 best) | 0.998 / 0 / 0.993 (0.333) / 11925 | 0.993 / 0 / 0.987 (0.792) / 11825 | 0.998 / 0 / 0.960 (0.953) / 11625 |
| early_max_tare (ref, M now fixed) | 0.995 / 0 / 0.983 (0.828) / 11805 | **0.995 / 0 / 0.988 (0.988) / 11850** | 0.998 / 0 / 0.998 (0.998) / 11970 |
| **M1 slip_step** | 0.992 / 0 / 0.932 (0.785) / 11310 | 0.987 / 0 / 0.940 (0.940) / 11345 | 0.997 / 0 / 0.968 (0.968) / 11685 |
| **M2 admit** (paper gains) | 0.980 / 0.017 / 0.908 (0.752) / 10945 | 0.995 / 0 / 0.877 (0.755) / 10850 | 0.997 / 0 / 0.845 (0.770) / 10580 |
| **M2 admit_base** (k_s 4.5) | 0.893 / 0.102 / 0.863 (0.840) / 9510 | 0.992 / 0 / 0.865 (0.842) / 10715 | 0.998 / 0 / 0.883 (0.877) / 10935 |
| **M3 early_max_mo** | 0.997 / 0 / 0.988 (0.832) / 11865 | 0.993 / 0 / 0.982 (0.982) / 11775 | 0.995 / 0 / 0.993 (0.993) / 11895 |

**Criteria at F_crush 20:**
| method | 1. task (≥ 0.95 / ≥ 0.95 / ≤ 0.02) | 2. first attempt ≥ 0.95 | 3. RMS(MO) ≤ RMS(FD), no empty trigger |
|---|---|---|---|
| M1 slip_step | **fail**: full 0.940 | **fail**: 0.940 | – |
| M2 admit | **fail**: full 0.877 | **fail**: 0.755 | – |
| M2 admit_base | **fail**: full 0.865 | **fail**: 0.842 | – |
| M3 early_max_mo | **pass**: 0.993 / 0.982 / 0 | – | **fail**: RMS at μ 1.0, empty 0.0280 vs 0.0271 kg, full 0.399 vs 0.365 kg; 0/600 empty triggers |

### Reading (limits included)
- **M1 holds the full can with about half the force,** but loses some. The mean transport pad force on full cans is 24.4 N, against 45.5 N for the references that close fully. 0.940 of full cans are sorted at F_crush 20, just under the criterion. The losses are in TRANSPORT (35 of 36), mostly at μ ≤ 0.4: a step of 5 N per detection does not catch a can that slides out in one go. No empty can was crushed at any F_crush.
- **M2 holds the empty can lightest** (6.5 N in transport at F_crush 20; the gentle grip is 15 N). It loses full cans at low μ: 0.63 at μ 0.3. With the tuned k_s 4.5 and baseline subtraction, 10% of empty cans were crushed at F_crush 10. The trade-off found on the development seeds held.
- **M3 works as a trigger but does not improve the estimate.** The observer passes the task criterion, as the finite-difference trigger does. Its RMS error is slightly worse (lag), and the error is systematic rather than noise. On this simulated sensor (σ 0.10 Nm) the differentiation noise was not the limiting error.
- **The best result in this step is a reference, after the bug fix.** `early_max_tare`, with the inertia term now in, scores 11850 at F_crush 20 with 0.988 of full cans sorted on the first attempt, and 0.998 at F_crush 30. `weigh_max_escalate` scores 11825, but sorts only 0.792 on the first attempt, because it drops and retries. These two rows were not a criterion of this step: they are reported as they came out, on new seeds.
- **Scope:** simulation only, idealised 3-axis pad sensor with assumed noise, upright cans, two cans per scene. No claim about real hardware. The published methods were adapted (no fingertip geometry step, rescaled gains, M1's detection stopped while placing); a failure here is a failure of these adaptations in this task, not of the papers.
