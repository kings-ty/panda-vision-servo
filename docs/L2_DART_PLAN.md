# L2-G — data audit and noise-injected demonstrations (DART) for the grip head (plan and criteria)

**Status:** written and committed on 2027-01-01 **before** any code for this step and before any result. Run on 2027-01-01. Results: [L2_DART.md](L2_DART.md) (criterion 2 met on development and final seeds; criterion 1 not met). The user approved the whole sequence ("해봐 다"), so implementation follows directly. The criteria below are frozen by this commit. Branch `track-c/l2-dart`. Simulation only, no real robot, no sim-to-real claim.

## Why this step
The L2 line so far changed the **model side** or the **sampling** of one fixed data set:
- F0 vs F2 samplers: the ranking flipped between epochs (L2 pilot).
- DAgger (L2-E): the finger-copy shortcut was weakened, but the grip became too loose.
- Phase and time-in-phase inputs (L2-F): no significant gain.

Two facts stay unexplained by these steps:
1. **The policy copies its own finger reading** (loop gain 0.4–1.1). In the clean demonstrations, the finger reading follows the expert's previous command. So "copy the finger" is a cheap way to fit the labels. Reweighting the same windows cannot remove that correlation.
2. **Results swing between checkpoints** (for example 0.00, 0.64, 0.00 across epochs 3, 5, 10), so a comparison at one checkpoint says little.

This step changes **the data only**. It also measures the data before training on it.

## Part 0 — data audit (no training)
Each measure is computed on the 14 clean train episodes. Where a DART data set is named, the same measure is computed on it after Part 1's collection. Window features are the 210 normalised values, with the frozen clean-train normalisation.

| measure | definition | what it tells |
|---|---|---|
| label conflict | For each of 10,000 random train windows: its nearest train window from a **different episode** (Euclidean). Report the distance and the grip-label difference, per phase group, as the median and the fraction above 1 mm. | Whether near-identical inputs carry different labels. This is a floor on what any model can fit. |
| coverage | Query windows: the closed-loop states of the clean A policy (training seeds 42, 123, 2026, epoch 10, R1) on dev seeds 11600–11609. For each query, the distance to the nearest window of a reference set. Threshold τ = the 95th percentile of the nearest-neighbour distance from the clean **validation** windows to the clean train windows. Report the fraction of queries above τ, per phase group, for reference = clean train and reference = DART train. | Whether the states the policy actually reaches are in the data. |
| finger shortcut | Per data set and phase group: the MAE between the grip label and the finger reading in the window's last row (identity copy), and the MAE of a least-squares line from that finger reading to the label. | How much of the label a "copy the finger" rule explains. |

Part 0 has no pass/fail criterion. It is reported as measured.

## Part 1 — DART demonstrations
**Collection.** Same 14 train scenes (seeds of the clean train split), same expert (`early_max_tare`), same arm script and expert trigger.
- The **executed** grip command is the expert's planned grip plus a noise offset, clipped to [0, 40 mm].
- The offset is piecewise constant: a new value from N(0, σ²) every 0.2 s (20 control steps) of simulation time, from a generator seeded by the episode seed.
- The **label** is the expert's planned grip for that state (`g_planned`, as in L2-E). The trigger label is the expert trigger's decision. So the data contain states where the finger is wrong, each with the expert's answer.
- Labelling of a can stops at its first irreversible failure, as in L2-E: empty-can pad force above 20 N, an attempt > 0, or the can on the floor.

**σ, fixed by a rule on the collection data only** (no evaluation rollout involved): try σ = 3, 2, 1 mm in that order. Take the first σ for which at least 80% of the 28 collected cans are not truncated. If none reaches 80%, use 1 mm and report it.

**Conditions** (2 × 2; only the data and, as in L2-F, the input differ):

| | clean demonstrations | DART demonstrations |
|---|---|---|
| **A** input (210, window only) | A0 = L2-E round 0 = L2-F A (existing) | **AD** (new) |
| **C** input (230, + phase + time in phase) | C0 = L2-F C (existing) | **CD** (new) |

Why C: L2-E's interpretation was that, once the shortcut is removed, the policy cannot see the expert's time script. C gives it that, so CD is the test of "shortcut removed **and** script visible".

**Held fixed:**
- Model, optimiser, F0 sampler, batch 256 and lr 1e-3.
- **2,260 optimiser steps** for every model, whatever the window count.
- Training seeds 42, 123, 2026. Initial weights per seed are as in A0/C0: C widens A's initialisation with zero columns.
- Normalisation: the frozen clean-train fit. Elapsed time is scaled by C0's clean-train mean and std, so AD and CD see the same input scale as A0 and C0.
- Checkpoints at epochs 3, 5 and 10. An epoch is defined as 57,735 sampled windows, the clean train count, which is 226 steps. All four conditions therefore save at the same update counts.
- The data budget is **the same 14 scenes**: DART replaces the clean demonstrations, it does not add to them.

The sampled batch indices differ from A0/C0, because the window count differs; this is unavoidable and is stated in the results.

## Evaluation
- **Seeds:** development 11600–11699, all checkpoints, modes R1 (BC grip + expert trigger) then R3x (BC grip + BC trigger), exactly as L2-F.
- **A0 and C0 are not re-run in full.** Their L2-F rollouts (`runs/2027-01-01_l2_obs/evals_dev.pkl`) are reused. Check before reuse: A0 and C0 at epoch 10, R1, dev seeds 11600–11609 are re-run with the current code, and every outcome must equal the stored row. If one differs, all four conditions are evaluated fresh.
- **Final seeds 11800–11899:** run once, epoch 10, R1 and R3x, for all four conditions, **only if criterion 1 or 2 holds on the development seeds**. Otherwise they stay unused, and the results say so. (This rule is written here to avoid L2-F's deviation.)
- **Metrics:** the same as L2-F: both sorted (primary), empty crushed, empty not moved, full sorted, full on the floor, closed-loop grip MAE against `g_planned` (R1), validation grip MAE on the clean validation episodes, and loop gain on L2-D2's R0 states.

## Success criteria (frozen by this commit)
1. **"DART data helps" (AD vs A0):** in R1 at epoch 10, AD beats A0 on "both sorted" with McNemar p < 0.05 for at least 2 of 3 training seeds on the dev seeds, and in the same direction on the final seeds for those seeds.
2. **"DART plus observability helps" (CD vs C0):** the same rule.
3. **Stability:** for a condition that meets 1 or 2, the spread of "both sorted" over epochs 3, 5 and 10 (max − min, R1, dev) is at most 0.20 for at least 2 of 3 training seeds. Reported as met or not met. A criterion-1/2 win that fails 3 is reported as "better at epoch 10, not stable".
4. **It holds with the BC trigger:** in R3x at epoch 10, the winner is not significantly worse than its reference for any training seed.
5. **Mechanism (reported, not a success criterion):** loop gain of AD and CD compared with A0 and C0, and the Part-0 measures on the DART data.

If neither 1 nor 2 holds, the result is **"DART data of this form does not make the BC grip work"**, reported with the numbers.

## Tests before the run (`tests/test_l2_dart.py`)
1. **Label ≠ executed command, label = plan.** On one DART collection, every stored label equals the expert's planned grip at that tick. The executed command equals the plan plus the scheduled offset (clipped). At least one tick differs from the plan by more than 0.5 mm.
2. **Format.** DART episodes load with `bc.Windows` and `obs_ext.attach_features` unchanged.
3. **Zero noise = expert.** With σ = 0, the collected observations and labels equal the clean demonstration of the same seed (atol 1e-5, float32 storage).
4. **Noise is reproducible.** The same seed and σ give the same offsets; different seeds give different ones.
5. **Equal updates.** AD and CD report 2,260 steps and the same initial-weight hash as A0 and C0 for the same seed.
6. **Regression.** `test_l2_obs`, `test_l2_dagger` and `test_l2_grip` still pass.

## Files (planned)
- `panda_core/learning/grip_diag.py`: `delta` may also be a callable `delta(ctl, k) -> m`. A constant `delta` behaves as before.
- `panda_core/learning/dagger.py`: `collect` gets optional `handover` and `delta` arguments, defaulting to today's behaviour, so that DART collection reuses its labelling and truncation.
- `panda_core/learning/dart.py` (new): the noise schedule and `collect`.
- `scripts/l2_dart.py` (new): `audit`, `collect`, `run`, `final` and `analyse`.
- `docs/L2_DART.md`: the results, written after the run.
- No new dependency.

## Cost (Mac, pool of 7)
- Collection: at most 3 × 14 episodes, about 2 min.
- Training: 6 models, a few minutes.
- Evaluation, dev: 2 new conditions × 3 seeds × 3 checkpoints × 2 modes × 100 = 3,600 rollouts, about 27 min. Plus 60 for the reuse check and 30 for the audit's closed-loop states.
- Final (only if a criterion holds): 4 × 3 × 2 × 100 = 2,400 rollouts, about 18 min.

## Limits known in advance
- The expert is a time script. Its label in a perturbed state is the script's answer, not necessarily the best correction.
- DART in its original form adapts σ to the learner's error. Here σ is fixed by the truncation rule.
- Three training seeds give a range, not a population estimate.
- The noise is applied in every phase, including the approach. Its effect per phase is not separated.
