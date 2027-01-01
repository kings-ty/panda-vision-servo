# L2-E — DAgger for the grip head: results

**Status:** run on 2027-01-01, Mac, seeds 11600–11699 (development). Plan: [L2_DAGGER_PLAN.md](L2_DAGGER_PLAN.md), approved before the run. Run: [`runs/2027-01-01_l2_dagger/`](../runs/2027-01-01_l2_dagger/) (code at commit d0aae7f). Simulation only, no real robot.

## Result in one paragraph
**Negative.** The stop rule of the plan (§5) fired after round 1. On the BC's own states, DAgger's closed-loop grip error (R1, epoch 10, median over 3 training seeds) went up from 3.81 mm to 5.79 mm, so rounds 2–3 and the final seeds were not run. On the primary metric (both cans sorted, BC controls grip and trigger, epoch 10), DAgger does not beat BC+demo (same label count, same updates) with significance for any training seed: seed 42 0.05 vs 0.00 (p = 0.06), seed 123 0.00 vs 0.00, seed 2026 0.00 vs 0.37 (p = 1.5e-11). DAgger does reduce the failure mechanism found in L2-D2: the policy's copy of its own finger reading (loop gain) drops by about half or more. But the policy then grips too loosely. The empty can is mostly "not moved", and the full-can success collapses for two of the three training seeds. Extra expert demonstrations (BC+demo) do not help either. Both arms vary strongly with the training seed and the checkpoint.

## 1. What was run (as planned)
- **Round 0 (BC):** the 14 base train episodes (57,735 windows), F0 sampler, 10 epochs, normalisation frozen. It reproduces the L2 checkpoint `policy_e10` of `runs/2026-12-31_l2_train_F0_s42` exactly (`tests/test_l2_dagger.py`).
- **Round 1 DAgger:** the round-0 policy of each training seed controls the grip on collection seeds 12100–12113, with the expert trigger and arm. Every tick is labelled with the expert's answer for that state (`g_planned`, the expert trigger label), and labelling is truncated at the first irreversible failure (`collection.csv`).
- **Round 1 BC+demo:** base + expert-demo windows from 60 expert episodes (seeds 13000–13059, 244,423 windows), subsampled to exactly the DAgger count for that training seed.
- **Both arms:** same initial weights, frozen normalisation and optimiser steps (asserted; `models.csv`).
- **Evaluation:** 100 dev seeds; R3x (BC grip + BC trigger, no expert help, primary) and R1 (BC grip + expert trigger); checkpoints at epochs 3, 5, 10. That is 5,400 rollouts.

| training seed | DAgger labels added (round 1) | truncation of the 28 collected cans | total windows, both arms | steps |
|---|---|---|---|---|
| 42 | 37,873 | empty: 13 crush; full: none cut | 95,608 | 3,740 |
| 123 | 48,963 | empty: 6 crush; full: 1 floor | 106,698 | 4,170 |
| 2026 | 14,246 | empty: 14 crush; full: 14 retry | 71,981 | 2,820 |

For seed 2026 the round-0 policy fails every can, so its DAgger data holds only approach, DESCEND, CLOSE and SETTLE states (cut at the crush or the retry).

## 2. Closed-loop outcomes (development seeds, R3x = BC controls grip and trigger; `summary_dev.csv`)
Epoch 10 (S_r). "both" = both cans sorted without crushing.

| training seed | arm | both | empty sorted | empty crushed | empty not moved | full sorted |
|---|---|---|---|---|---|---|
| 42 | BC (round 0) | 0.18 | 0.19 | 0.75 | 0.05 | 0.94 |
| 42 | BC+demo | 0.00 | 0.00 | 1.00 | 0.00 | 0.04 |
| 42 | DAgger | 0.05 | 0.11 | 0.20 | 0.67 | 0.43 |
| 123 | BC (round 0) | 0.17 | 0.18 | 0.16 | 0.62 | 0.93 |
| 123 | BC+demo | 0.00 | 0.00 | 0.01 | 0.94 | 0.84 |
| 123 | DAgger | 0.00 | 0.04 | 0.06 | 0.90 | 0.01 |
| 2026 | BC (round 0) | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |
| 2026 | BC+demo | 0.37 | 0.43 | 0.46 | 0.08 | 0.80 |
| 2026 | DAgger | 0.00 | 0.01 | 0.39 | 0.58 | 0.69 |

**Paired tests** (`paired_dev.csv`, McNemar on the 100 paired episodes, R3x, "both"):
- DAgger vs BC+demo, epoch 10: seed 42: 0.05 vs 0.00 (p = 0.06); seed 123: 0.00 vs 0.00; seed 2026: 0.00 vs 0.37 (p = 1.5e-11). At epochs 3 and 5, DAgger is never better (best case p = 1).
- The plan's success criterion was DAgger > BC+demo with p < 0.05 for at least 2 of 3 seeds. It is **not met**.
- DAgger vs round-0 BC: worse for seeds 42 (p = 0.004) and 123 (p = 1.5e-5), equal for 2026 (both 0).

R1 (expert trigger) gives the same picture: every rate within 0.08 of R3x at epoch 10. So the failures come from the grip head, not from the trigger.

## 3. What DAgger changed in the policy
**Loop gain** (`loop_gain.csv`, d grip / d finger on L2-D2's R0 states, empty can, epoch 10):

| phase | BC round 0 (3 seeds) | BC+demo | DAgger |
|---|---|---|---|
| DESCEND | 0.86–1.09 | 0.95–1.06 | 0.08–0.35 |
| CLOSE | 1.02–1.12 | 0.98–1.08 | 0.59–0.87 |
| LIFT | 0.70–0.90 | 0.69–0.77 | 0.36–0.47 |
| TIGHTEN | 0.90–0.96 | 0.84–0.98 | 0.07–0.53 |

DAgger's labels contradict "copy the finger" (the expert answers 40 mm in DESCEND whatever the finger reads), and the policy learns that: the finger-copy is roughly halved or removed. BC+demo keeps it (gain ≈ 1).

**Open-loop error on the expert validation episodes** (`models.csv`, epoch 10): BC 0.28–0.40 mm; BC+demo 0.23–0.71 mm; DAgger 0.39–0.77 mm. DAgger fits the expert's own states less well.

**Closed-loop error against `g_planned`** (R1, epoch 10, `closed_loop_mae_dev.csv`):

| seed | BC | BC+demo | DAgger |
|---|---|---|---|
| 42 | 3.81 mm | 17.08 mm | 5.79 mm |
| 123 | 3.76 mm | 2.30 mm | 11.57 mm |
| 2026 | 15.58 mm | 3.48 mm | 3.29 mm |

The mean signed error (BC − expert) moves towards looser gripping for all three seeds: 42: −2.25 → −0.31 mm; 123: +3.02 → +4.81 mm; 2026: −1.33 → +1.46 mm. This matches the outcome shift from crushed to not moved.

## 4. Interpretation (inference, not tested here)
The labels did what they were meant to do: they broke the finger shortcut. What replaced it was not a correct target. A likely reason is that the observation (q, finger, τ_ext, pad force, 0.1 s) does not encode where the expert's *time script* is. The ramp's start and its progress are time-based, and in the demonstrations the finger was the only cue that tracked them. L2-D2 showed the same from the other side: without the finger, a linear fit of the grip from the window drops from 0.15 mm to 3.9 mm. With the shortcut weakened, the policy has to average over script positions it cannot tell apart, so it ends up too loose.

This would also explain why BC+demo, which keeps the shortcut, does not improve either: more data from the same distribution cannot fix a drift it never sees.

These are hypotheses. The run does not isolate them. One round, three training seeds and a very large spread between seeds and checkpoints limit what can be claimed. The one firm result is the negative one: **under this plan, DAgger with this scripted expert did not make the BC grip work.**

## 5. Deviations and incidents
- **Checkpoints:** epochs 3, 5 and 10 (30/50/100% of S_r), where the plan said 25/50/100%. Training is epoch-based.
- **BC reference rows:** both modes were run for the BC reference, 1,800 rollouts instead of the plan's 900.
- **Crash after the stop decision:** the run crashed while writing `stop_rule.json` (a float32 is not JSON serialisable). This happened after all rollouts and after the stop decision had been logged. `models.csv`, `loop_gain.csv`, `stop_rule.json` and `metrics.json` were then written by `python scripts/l2_dagger.py finish RUN` from the saved files, with no rollout rerun. The values in `stop_rule.json` match the logged decision. `evals_dev.pkl` was not written (the rows are in `eval_dev.csv`). The bug is fixed in the script.
- **Final seeds:** 11800–11899 were not run, because the stop rule ended the run. They remain unused.

## 6. What would test the interpretation next (each needs its own plan)
1. **Observability:** give the policy the controller's phase and time in phase, and repeat round 0 and DAgger round 1. If DAgger then helps, the failure was partial observability of the script, not DAgger.
2. **A feedback expert:** label with an expert that reacts to the finger (for example, a force-servo target). The scripted expert answers "40 mm" or "time ramp" whatever the state.
3. **More rounds with β > 0** (mixing expert and BC control during collection), so that round-1 data is less dominated by one failure mode (seed 2026's data ended at the first crush).

## 7. Reproduce
```
python scripts/l2_dagger.py run          # about 35 min here (stopped after round 1); demo pool, training, collection, evaluation
python scripts/l2_dagger.py finish RUN   # models.csv, loop gain, stop rule, metrics from saved files
python -m pytest tests/test_l2_dagger.py
```
Committed: the CSVs, `models/*/meta.json`, `models/*/policy_e10.npz` (4.2 MB) and `dagger_eps/` (the collected DAgger data, 9.3 MB). Not committed (regenerated by `run`): `demo_pool/` (60 expert episodes, 38 MB) and the epoch-3 and epoch-5 policies.
