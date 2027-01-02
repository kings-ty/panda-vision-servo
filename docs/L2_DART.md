# L2-G — data audit and DART demonstrations: results

**Status:** run on 2027-01-01, Mac, simulation only (no real robot, no sim-to-real claim). **Corrected on 2027-01-02:** a can that the policy never released was counted as sorted. See the correction section; the verdicts stand, the rates are lower.
- Plan with frozen criteria: [L2_DART_PLAN.md](L2_DART_PLAN.md), committed (bd9ea76) before any code or result.
- Code: c6d4342.
- Run: [`runs/2027-01-01_l2_dart/`](../runs/2027-01-01_l2_dart/).

## Correction (2027-01-02): a can still held at the end was counted as "sorted"
The user saw it in the video: the learned grip places the full (red) can but does not open, then lifts it again.
- **Measured:** at the end of RELEASE, CD seed 42 commands 3.9 mm where the expert plans 40 mm. At the end of RETREAT, 39.5 N is still on the can.
- **Why it was counted as a success:** after the last can, `run_episode` opens the hand and waits 1 s before `classify()` (`panda_core/eval/sort.py`). The held can, the last one in this two-can scene, then drops into the bin.
- **Stricter metric:** sorted **and** released by the policy, meaning pad force on the can ≤ 1 N at the end of its RETREAT. It was computed for all four conditions at epoch 10, R1 and R3x, on the dev and final seeds: 4,800 rollouts (`python scripts/l2_dart.py release RUN`; `release_check.csv`, `release_summary.csv`, `release_paired.csv`).
- **Who held the can:** full cans still held at the end of RETREAT:
  - A0: up to 0.20 of episodes;
  - C0: up to 0.15;
  - CD: 0.14 for seed 42 on dev, 0.08 on final, and 0.00–0.03 elsewhere.
  - Empty cans: 5 of 4,420 held.

**Both sorted and released, R1, epoch 10** (strict; the old rate in brackets):

| train seed | set | A0 | C0 | AD | CD | CD vs C0 |
|---|---|---|---|---|---|---|
| 42 | dev | 0.17 (0.17) | 0.02 (0.04) | 0.01 (0.01) | **0.57** (0.71) | p = 8e-16 |
| 123 | dev | 0.18 (0.18) | 0.24 (0.32) | 0.25 (0.25) | **0.85** (0.86) | p = 1e-16 |
| 2026 | dev | 0.00 | 0.00 | 0.08 | **0.66** (0.67) | p = 3e-20 |
| 42 | final | 0.14 (0.15) | 0.00 | 0.02 | **0.57** (0.65) | p = 1e-17 |
| 123 | final | 0.20 | 0.35 (0.38) | 0.19 (0.24) | **0.84** (0.85) | p = 5e-11 |
| 2026 | final | 0.00 | 0.00 | 0.07 | **0.60** (0.62) | p = 2e-18 |

- **The criteria verdicts do not change under the strict metric.**
  - Criterion 2 still holds: CD > C0 with p ≤ 5e-11 for every seed in both sets. In R3x, p ≤ 2e-6.
  - Criterion 1 still fails: AD vs A0 is significantly worse for seed 42, better for seed 2026, and not different for seed 123.
- **The rates below in this document are the old metric.** Read them together with this table.
- **The evaluation hole is in `eval/sort.py`,** which is shared with the ARM stages. It is not fixed here. For the scripted experts it has no effect, since they open as planned. A fix needs its own step, because it changes a shared evaluator.
- **The video caption below is corrected:** in CD's clip the full can is placed but not released by the policy. It falls into the bin when the episode's end opens the hand.

## Result in one paragraph
**Positive for DART data together with the phase and time-in-phase input (criterion 2), negative for DART data alone (criterion 1).**

The data are demonstrations of the same 14 training scenes. In them the executed grip carries noise (σ = 2 mm, a new value every 0.2 s), while the labels stay the expert's plan.

- **CD (DART data, phase and time input)** against **C0 (clean data, the same input)**, on the primary metric (R1, epoch 10, both cans sorted):
  - development seeds: 0.71 vs 0.04, 0.86 vs 0.32 and 0.67 vs 0.00 for training seeds 42, 123 and 2026. Each has McNemar p < 2e-14.
  - final seeds 11800–11899, run once: 0.65 vs 0.00, 0.85 vs 0.38 and 0.62 vs 0.00. Each has p ≤ 2e-10.
- **Stability criterion:** met. The spread over epochs 3, 5 and 10 is 0.15 for seed 42 and 0.13 for seed 2026. Seed 123 fails it at 0.75, because its epoch-3 checkpoint scored 0.11.
- **BC trigger (R3x):** CD is still significantly better than C0 for every training seed.
- **DART data without the phase and time input (AD vs A0):** no reliable gain. One seed improves, one is significantly worse, one shows no difference.
- **The cost:** CD drops the full can more often, especially with its own trigger.

This is the first L2 condition in which the learned grip sorts both cans in most episodes for all three training seeds.

**Video:** [`docs/media/l2_dart_compare.mp4`](media/l2_dart_compare.mp4) shows dev seed 11600, R1, training seed 42, epoch 10, with the same scene three times:
- A0 (clean BC): the empty can is crushed (peak 44 N);
- AD (DART only): the empty can is sorted, then the fingers stay open on the full can, which is not moved;
- CD (DART + phase/time): the empty can is sorted and released. The full can is placed, but the policy does not open (about 40 N on the can through RETREAT), and it drops into the bin only when the episode's end opens the hand. See the correction above.

It is made with `python scripts/l2_grip_video.py OUT.mp4 --clips R1@<policy.npz>@11600 ...`. The outcomes shown are the episodes' own classification, and they match `eval_dev.csv`.

## 1. What was run (as planned)
- **σ gate** (collection data only; `collection_sigma_*mm.csv`):
  - σ = 3 mm: 15 of 28 cans were not truncated (0.54). There were 13 empty-can crushes, so 3 mm failed the 80% rule.
  - σ = 2 mm: 23 of 28 (0.82), with 2 crushes and 3 floor drops. 2 mm was used.
  - The DART train set has 50,906 windows; the clean set has 57,735.
- **Training:** AD and CD, 3 seeds each.
  - Every model ran 2,260 steps, the same as A0 and C0.
  - Each model's initial-weight hash equals that of its clean counterpart (`models.csv`, asserted).
  - The sampled batch indices differ from A0 and C0, because the window count differs.
- **Reusing the clean results:** A0 and C0 at epoch 10, R1, were re-run on dev seeds 11600–11609. All 60 rollouts equal the stored L2-F rows, so the L2-F development rollouts of A0 and C0 are reused.
- **Rollouts:**
  - development, AD and CD: 3,600;
  - final, all four conditions at epoch 10 in both modes: 2,400;
  - audit: 30.
- **Tests:** `tests/test_l2_dart.py` passes 6/6. Together with test_l2_obs, test_l2_dagger and test_l2_grip, 20 pass.

## 2. Closed-loop outcomes
"both" means both cans sorted without crushing. R1: BC grip with the expert trigger. R3x: BC grip with the BC trigger. All rows are epoch 10.

**Development seeds 11600–11699** (`summary_dev.csv`)

| train seed | condition | R1 both | R1 empty crushed | R1 full sorted | R1 full floor | R3x both | R1 grip MAE vs plan |
|---|---|---|---|---|---|---|---|
| 42 | A0 clean, window | 0.17 | 0.75 | 0.93 | 0.05 | 0.18 | 3.80 mm |
| 42 | C0 clean, +phase/time | 0.04 | 0.95 | 0.53 | 0.04 | 0.04 | 10.38 mm |
| 42 | AD DART, window | 0.01 | 0.07 | 0.13 | 0.25 | 0.01 | 6.66 mm |
| 42 | **CD DART, +phase/time** | **0.71** | 0.13 | 0.76 | 0.06 | **0.35** | **1.74 mm** |
| 123 | A0 | 0.18 | 0.13 | 0.90 | 0.10 | 0.17 | 3.76 mm |
| 123 | C0 | 0.32 | 0.63 | 0.96 | 0.04 | 0.26 | 2.33 mm |
| 123 | AD | 0.25 | 0.00 | 0.52 | 0.12 | 0.25 | 4.46 mm |
| 123 | **CD** | **0.86** | 0.00 | 0.86 | 0.13 | **0.76** | **0.84 mm** |
| 2026 | A0 | 0.00 | 1.00 | 0.00 | 0.06 | 0.00 | 15.57 mm |
| 2026 | C0 | 0.00 | 1.00 | 0.26 | 0.00 | 0.00 | 15.36 mm |
| 2026 | AD | 0.08 | 0.03 | 0.51 | 0.10 | 0.07 | 4.90 mm |
| 2026 | **CD** | **0.67** | 0.00 | 0.72 | 0.10 | **0.42** | **1.62 mm** |

**Final seeds 11800–11899, run once** (`summary_final.csv`, `paired_final.csv`)

| train seed | A0 | C0 | AD | CD | CD vs C0, R1 | CD R3x | CD R3x full floor |
|---|---|---|---|---|---|---|---|
| 42 | 0.15 | 0.00 | 0.02 | **0.65** | p = 5e-20 | 0.29 | 0.22 |
| 123 | 0.20 | 0.38 | 0.24 | **0.85** | p = 2e-10 | 0.72 | 0.23 |
| 2026 | 0.00 | 0.00 | 0.07 | **0.62** | p = 4e-19 | 0.42 | 0.33 |

**Checkpoints, CD, R1, development** ("both" at epochs 3, 5 and 10):
- seed 42: 0.86, 0.77, 0.71;
- seed 123: 0.11, 0.78, 0.86;
- seed 2026: 0.80, 0.77, 0.67.

For comparison, C0 gave 0.00, 0.64, 0.00 for seed 2026.

## 3. Criteria (frozen in the plan; `metrics.json`)
| criterion | result |
|---|---|
| 1. DART helps (AD > A0, R1 e10, ≥ 2/3 seeds p < 0.05, final same direction) | **Not met.** Significant gain only for seed 2026 (0.08 vs 0.00, p = 0.008). Seed 42 is significantly worse (0.01 vs 0.17, p = 1e-4), and seed 123 shows no difference (p = 0.35). |
| 2. DART + observability helps (CD > C0, same rule) | **Met.** Development: 3/3 seeds, p < 2e-14. Final: same direction for 3/3, p ≤ 2e-10. |
| 3. Stability (spread over e3/e5/e10 ≤ 0.20 for ≥ 2/3 seeds) | **Met** for CD: 0.15, 0.75, 0.13. |
| 4. Holds with the BC trigger (R3x, winner not significantly worse) | **Met.** CD > C0 in R3x for every seed (dev p ≤ 1e-9, final p ≤ 4e-9). |

## 4. What changed in the policy
**Loop gain** (d grip / d finger on L2-D2's R0 states, empty can, epoch 10, range over the 3 seeds; `loop_gain.csv`):

| phase | A0 | C0 | AD | CD |
|---|---|---|---|---|
| DESCEND | 0.86–1.09 | 0.91–0.99 | 0.03–0.07 | 0.01–0.02 |
| CLOSE | 1.02–1.12 | 1.04–1.08 | 0.73–0.83 | 0.63–0.70 |
| LIFT | 0.70–0.90 | 0.75–0.90 | 0.23–0.43 | 0.09–0.31 |
| TIGHTEN | 0.90–0.96 | 0.93–0.98 | 0.39–0.67 | 0.20–0.41 |

- The noisy data break the finger-copy shortcut, with or without the extra input.
- AD looks like L2-E's DAgger: with the shortcut removed and no view of the time script, it grips too loosely. Its empty can is often "not moved" (0.34–0.61 on the development seeds).
- CD has the phase and the time in phase, so it can follow the script instead. Its closed-loop error against the plan falls to 0.8–1.7 mm, from C0's 2.3–15.4 mm.

## 5. Data audit (Part 0; `audit.csv`)
- **Label conflict** (the nearest window from another episode; the share of pairs whose grip labels differ by more than 1 mm):
  - Low almost everywhere: 0.0–0.02 in the approach, DESCEND, LIFT and TRANSPORT phases.
  - High in **CLOSE (0.63 clean, 0.66 DART)** and moderate in TRIGGER, TIGHTEN and release (0.2–0.4).
  - This repeats L2-D2's own finding (69% above 1 mm in CLOSE; [L2_GRIP_FAILURE_ANALYSIS.md](L2_GRIP_FAILURE_ANALYSIS.md) §3) with a different distance and sample. It is not a new result.
  - So in CLOSE, windows that look almost the same carry different labels. This is consistent with a time-driven ramp that the 0.1 s window cannot see. It is an inference; the audit does not test it.
- **Coverage** of the clean A0 policy's closed-loop states (the share of states farther from any training window than τ, where τ is the 95th percentile of the validation-to-train distance):
  - clean data: 0.156 overall; DART data: 0.163.
  - In CLOSE and SETTLE, about half of the policy's states are beyond τ with either data set.
  - So the DART data do **not** cover A0's off-distribution states better, in this Euclidean sense.
  - The gain therefore does not come from "more coverage of where BC goes" by this measure. The loop gain points to a weaker shortcut instead.
- **Finger shortcut** (the error of copying the finger reading, or of a straight-line fit from it, against the label):
  - These whole-phase measures barely change between the data sets. For example, in DESCEND the copy error rises only from 0.00 to 0.76 mm.
  - They are too coarse to show the effect that the loop gain shows.
  - This is recorded as a limit of the audit measure, not as evidence.

## 6. Limits and open points
- **Full-can drops rise.** With its own trigger (R3x), CD drops the full can in 0.22–0.33 of final episodes, against 0.01–0.15 for C0. In R1 (expert trigger) the rate is 0.06–0.12. So part of CD's remaining failure sits in the learned trigger. This is not analysed further here.
- **One seed is unstable early.** CD seed 123 scored 0.11 at epoch 3.
- **Only the combination is shown to work.** The two factors were varied in one 2 × 2 design, and only the combination passes. DART alone and phase/time alone (L2-F) each fail.
- **σ was set by the truncation rule,** not adapted to the learner as in the original DART.
- **The evaluation setting is narrow:** one simulator, one friction (μ 0.2), two can masses, a scripted arm and a time-scripted expert. Three training seeds give a range, not a population estimate.
- **No sampler comparison was made.** The F1, F2 and F3 samplers were not run on the DART data. This step kept F0.

## 7. Reproduce
```
python scripts/l2_dart.py run            # sigma gate + collection, training, reuse check, dev evaluation, audit (about 25 min)
python scripts/l2_dart.py final RUN      # final seeds, only if criterion 1 or 2 holds on dev (about 15 min)
python -m pytest tests/test_l2_dart.py
```
- **Committed:** the CSVs, `metrics.json`, `models/*/meta.json`, `models/*/policy_e10.npz` (2.8 MB) and `dart_eps/sigma_2mm/` (the training data, 4.5 MB).
- **Not committed:** `dart_eps/sigma_3mm/` (the rejected σ), the epoch-3 and epoch-5 policies and the rollout pickles.
- The A0 and C0 rollouts and checkpoints come from [`runs/2027-01-01_l2_obs/`](../runs/2027-01-01_l2_obs/) on branch `track-c/l2-obs`.
