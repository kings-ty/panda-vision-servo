# ARM-style step 3b — grip control from the literature (plan; needs approval)

**Status:** plan only (2026-12-30). Nothing below is implemented. Step 3's evaluation ([S3.md](S3.md)) is frozen and is not changed by this step.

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
