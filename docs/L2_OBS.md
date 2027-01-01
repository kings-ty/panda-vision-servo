# L2-F — phase and time-in-phase as policy inputs: results

**Status:**
- Run on 2027-01-01 on the Mac, development seeds 11600–11699.
- Plan: [L2_OBS_PLAN.md](L2_OBS_PLAN.md), approved before the run, criteria frozen.
- Run: [`runs/2027-01-01_l2_obs/`](../runs/2027-01-01_l2_obs/), code at commit d370119.
- Simulation only, no real robot.

## Result in one paragraph
**Negative: the hypothesis of L2-E is not supported in this form** (plan criterion 4).
- **Criterion 1, "time helps" (C > B), fails.** In R1 at epoch 10, no training seed has C better than B with significance.
- **Criterion 2, "phase helps" (B > A), fails.** B beats A for seed 123 (0.42 vs 0.18, p = 8e-6), but it is significantly *worse* than A for seed 42 (0.00 vs 0.17, p = 1.5e-5). For seed 2026 both are near zero.
- Both inputs lower the validation grip error for most seeds, and the trigger accuracy rises to ≥ 0.9996.
- But the closed-loop result does not follow. It varies with the training seed and the checkpoint as strongly as before.
- The loop gain on the finger reading is unchanged, between 0.4 and 1.1 per phase for A, B and C. So the policy still copies its own finger reading.

## 1. What was run (as planned)
- **Models:**
  - A, B and C for training seeds 42, 123 and 2026, on the same 57,735 train windows.
  - 10 epochs of 2,260 steps, F0 sampler, normalisation frozen.
  - B and C start from A's initial weights, with zero weights on the new inputs.
- **Checks in the run (`log.txt`, `metrics.json`):**
  - A retrained here is bit-identical to L2-E's round-0 checkpoints at epochs 3, 5 and 10, for all three seeds.
  - A's 18 development summaries equal L2-E's.
  - The sampled batches (`idx_sha256` per epoch) are identical across A, B and C.
- **Tests before the run:** `tests/test_l2_obs.py`, plan tests 1–5.
  - At every step of a train episode, the rollout receives the same phase and time in phase as training, in all 18 phases.
  - The step-0 output of B and C equals A's.
  - An unseen phase maps to "other".
  - The L2-D2 and L2-E tests still pass.
- **Evaluation:** 100 development seeds; R1 first, then R3x; epochs 3, 5 and 10. That is 5,400 rollouts in 40 min.

## 2. Closed-loop outcomes, epoch 10 (`summary_dev.csv`)
"Both" means both cans sorted without crushing. R1 is BC grip with the expert trigger; R3x is BC grip with the BC trigger.

| Seed | Cond. | R1 both | R1 empty crushed | R1 empty not moved | R1 full floor | R1 grip MAE (mm) | R3x both |
|---|---|---|---|---|---|---|---|
| 42 | A | 0.17 | 0.75 | 0.05 | 0.05 | 3.81 | 0.18 |
| 42 | B | 0.00 | 1.00 | 0.00 | 0.00 | 15.65 | 0.00 |
| 42 | C | 0.04 | 0.95 | 0.00 | 0.04 | 10.38 | 0.04 |
| 123 | A | 0.18 | 0.13 | 0.62 | 0.10 | 3.76 | 0.17 |
| 123 | B | 0.42 | 0.49 | 0.08 | 0.15 | 2.54 | 0.35 |
| 123 | C | 0.32 | 0.63 | 0.01 | 0.04 | 2.33 | 0.26 |
| 2026 | A | 0.00 | 1.00 | 0.00 | 0.06 | 15.57 | 0.00 |
| 2026 | B | 0.01 | 0.99 | 0.00 | 0.12 | 8.91 | 0.01 |
| 2026 | C | 0.00 | 1.00 | 0.00 | 0.00 | 15.36 | 0.00 |

**Paired McNemar on "both", epoch 10** (`paired_dev.csv`):

| Seed | C vs B, R1 | B vs A, R1 | B vs A, R3x |
|---|---|---|---|
| 42 | 0.04 vs 0.00, p = 0.12 | 0.00 vs 0.17, p = 1.5e-5 (worse) | 0.00 vs 0.18, p = 7.6e-6 (worse) |
| 123 | 0.32 vs 0.42, p = 0.11 | 0.42 vs 0.18, p = 8.4e-6 | 0.35 vs 0.17, p = 5.3e-4 |
| 2026 | 0.00 vs 0.01, p = 1 | 0.01 vs 0.00, p = 1 | 0.01 vs 0.00, p = 1 |

**Checkpoints vary as strongly as before.**
- B at seed 2026: R1 both is 0.00 at epoch 3, 0.57 at epoch 5 and 0.01 at epoch 10.
- C at seed 2026: 0.00, 0.64 and 0.00.
- The best single numbers of the whole study are at epoch 5, and they do not hold to epoch 10.
- The criteria use epoch 10 only, as frozen.

**The R1/R3x confound named in the plan does not matter here.** R3x is within 0.07 of R1 in every row. So B and C do not depend on seeing the expert's trigger phases.

## 3. Offline error and loop gain
- **Validation grip MAE, epoch 10 (`training.csv`):**
  - seed 42: A 0.28, B 0.26, C 0.28 mm;
  - seed 123: A 0.33, B 0.22, C 0.20 mm;
  - seed 2026: A 0.40, B 0.26, C 0.39 mm.
- **Trigger accuracy:** A 0.9985–0.9994; B and C 0.9998–1.0.
- **Loop gain** (d grip / d finger on L2-D2's R0 states, epoch 10, `loop_gain.csv`):
  - about 1.0–1.1 in CLOSE, 0.5–0.9 in LIFT, and 0.4–0.6 for the full can in TRANSPORT, for all three conditions;
  - L2-E's DAgger had 0.08–0.35.
  - Adding phase and time did not make the policy rely less on its own finger reading.

**Reading.** The phase and the time in it are learned: the offline error drops. But the closed-loop failure found in L2-D2 is not a lack of this information. The policy still closes the loop on the finger reading, and small offline differences still turn into large, seed-dependent closed-loop outcomes.

## 4. Final seeds not run
The plan runs the final seeds 11800–11899 only to confirm a development result in the same direction. Both criteria need at least 2 of 3 seeds significant on the development seeds, and both already fail there. So the final seeds cannot change the verdict. They are kept unused for a later test.

## Not claimed
- No real-robot or sim-to-real claim.
- This tests one way of giving the information: a one-hot phase and a scaled time, for the current step only, in the same MLP, with the same data and updates.
- It does not show that phase or time are useless for grip control in general.
