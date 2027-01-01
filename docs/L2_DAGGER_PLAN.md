# L2-E — DAgger for the grip head (plan, for approval)

**Status:** approved and run on 2027-01-01. The stop rule (§5) ended the run after round 1. Results: [L2_DAGGER.md](L2_DAGGER.md). Branch `track-c/l2-dagger`. Simulation only, no real robot, no sim-to-real claim.

**Why this step.** L2-D2 ([L2_GRIP_FAILURE_ANALYSIS.md](L2_GRIP_FAILURE_ANALYSIS.md)) found the following:
- On expert states, the BC grip error is 0.2–0.5 mm. When BC controls the gripper, it grows to 3–10 mm.
- The policy copies its own finger reading (loop gain 0.87–1.06), so small biases accumulate.
- The training data contains no state where the finger is already wrong, so the policy never saw what the expert does there.

**Question.** If the expert's corrective commands in the states BC itself reaches are added to the training data, does BC recover its grip on its own? And does it do better than the same number of extra expert-demonstration labels, trained with the same number of updates?

## 1. What is held fixed
| item | value |
|---|---|
| task, scene | as in L2: one empty (15 g) and one full (350 g) can per episode, μ 0.2, kp 1400 N/m, F_crush 20 N |
| arm | the expert's scripted path (`early_max_tare`), unchanged. Only the gripper is learned. |
| model | MLP 210-256-256-2, H = 10, absolute grip target + trigger logit, Huber + BCE 1:1 (`bc.py`, unchanged) |
| optimiser | Adam, lr 1e-3, batch 256 |
| sampler | F0 (uniform). F2 is left out, so the comparison is about the data source only. |
| base data | the 14 train episodes of `runs/2026-12-31_l2_demos_s11000_n20` (57,735 windows). Validation: the same 3 episodes. The 3 test episodes stay unloaded. |
| normalisation | fitted once on the base train windows and frozen for every condition, so the added data does not move the input scale |
| threshold | trigger p > 0.5, unchanged |

## 2. Conditions
Every condition starts from the same base data and adds labels in three rounds (r = 1, 2, 3). Each model is trained from scratch with the same initial weights (per training seed) for the same number of optimiser steps S.

| label | data added per round | how the labels are made |
|---|---|---|
| **BC** (reference) | none | base data only (round 0 of both arms below) |
| **BC+demo** | new expert episodes, seeds 13000–13099 (as many as needed), windows subsampled at random to exactly the DAgger count of that round | the expert controls grip and trigger, as the base demonstrations |
| **DAgger** | rollouts of the round r−1 policy on seeds 12000 + 100·r + (0…13), 14 episodes per round | BC controls the grip (β = 0) and the expert controls the trigger. Each tick is labelled with the expert's answer for that state: grip = `g_planned` (as in L2-D2), trigger = the expert trigger's label. |

**Equal budgets.** After round r, the two arms have exactly the same number of expert labels (asserted). S is the same for every model of the same round; S_r is fixed before the run (§4). The DAgger policy for round r is trained on base + DAgger rounds 1…r. The BC+demo policy is trained on base + the same number of expert-demo windows.

**Why β = 0 and the expert trigger during collection.**
- β = 0: round 0 is already the expert-trained BC, and L2-D2 showed that its own states are the missing ones.
- Expert trigger: the grip head is the diagnosed failure (L2-D). With the expert deciding the trigger, the trigger label in those states is the expert's own decision, not a guess.

**Truncation.** A DAgger can stops being labelled at its first irreversible failure: for the empty can, pad force above F_crush = 20 N (crushed; only the empty can is crushable, `crush.py:3`); for either can, the can on the floor or an attempt > 0. Later states (a crushed can, a retry) are off the task's path, and the scripted expert's answer there is meaningless. The rate of truncation is reported per round.

**What the expert label means.** `g_planned` is the script's grip for the controller's state: phase, time in phase, and the sensing decisions made on the BC's own state. For example, in DESCEND it answers 40 mm whatever the finger reads. It does not react to the finger, and that is exactly the correction the policy lacks: it reopens to 40 mm instead of following the finger down.

## 3. Evaluation
- **Closed loop without any expert help.** BC controls grip and trigger (R3x-type) for the whole episode; the arm follows the expert's path. This is the primary evaluation. R1 (BC grip + expert trigger) is reported as a secondary row, to separate the grip head from the trigger.
- **Seeds:**
  - development: 11600–11699 (the L2, L2-D and L2-D2 seeds, for comparison);
  - final: 11800–11899, new. They are run once, after the round-3 models and the step budget are frozen.
  - DAgger collection (12100–12113, 12200–12213, 12300–12313) and BC+demo (13000+) seeds do not overlap with each other, with the evaluation seeds or with the base demonstrations (asserted).
- **Metrics, per can, paired across conditions on the same seeds:**
  - primary: both cans sorted without crushing;
  - empty can crushed, empty can not moved, full can dropped (floor), full can sorted, attempts, peak pad force;
  - closed-loop grip MAE against `g_planned` per phase (as L2-D2 §5), and loop gain on R0 states (does the finger-copy go down?);
  - validation Huber and trigger error (offline, reported separately).
- **Training seeds:** 42, 123, 2026 for every model. The variation is shown as a range and is not averaged away.
- **Statistics:** McNemar on the paired cans (DAgger vs BC+demo, and each vs BC), per training seed and round.

## 4. Numbers fixed before the run
| | value | reason |
|---|---|---|
| rounds | 3 | enough for a curve. More rounds only if round 3 still improves (decided after the dev results, before the final seeds). |
| DAgger episodes per round | 14 (28 cans) | the size of the base train set. One round is about 40 s of rollouts on 7 workers. |
| optimiser steps S_r | 2,260 · (N_r / 57,735), rounded, where N_r is the round's training-window count | 10 epochs at every data size, the same for both arms at equal N_r. The pilot's e10 is 2,260 steps. |
| checkpoints evaluated | 25%, 50% and 100% of S_r | closed-loop results swung strongly with the epoch in L2. No checkpoint is chosen on the final seeds. |
| rollouts | dev: 3 rounds × 2 arms × 3 training seeds × 3 checkpoints × 100 seeds × 2 modes (R3x, R1) = 10,800, plus 900 for the BC reference, about 75 min on the Mac pool. Final: round 3, S_3 only, 2 arms × 3 seeds × 100 seeds = 600 (plus the BC reference). | |

## 5. Completion criteria (success / failure)
- **DAgger helps:** on the dev seeds at round 3 and S_3, DAgger beats BC+demo on the primary metric (McNemar p < 0.05) for at least 2 of the 3 training seeds, with a lower empty-can crush rate and no higher full-can drop rate. The result is confirmed (same direction, same test) on the final seeds.
- **Negative result:** anything else is recorded as not supported, with the numbers, in the same document. Both results are reported as they come.
- **Stop rule:** if, after round 1, DAgger's closed-loop grip MAE against `g_planned` does not go down compared with round 0 (median over the training seeds), the run stops after round 1. The result is reported as "the labels do not correct the drift", with the collected data kept.

## 6. Tests written before implementation (`tests/test_l2_dagger.py`)
1. **Label = expert query.** On one DAgger rollout, every label is `g_planned` for that tick, and the stored window equals the window the policy acted on (the live act equals the offline forward pass).
2. **Format.** DAgger episodes load with `bc.Windows` in the same format as the demonstrations, with truncated cans cut at the first failure tick.
3. **Equal labels.** After each round, the BC+demo and DAgger training sets have the same window count.
4. **Equal updates.** The two arms' checkpoints of the same round report the same `optimizer_steps`, the same initial-weight hash and the same frozen normalisation.
5. **Disjoint seeds.** Collection, demo, evaluation and base seeds do not overlap.
6. **Round-0 reproduction.** The round-0 model trained with the frozen normalisation and S_0 = 2,260 reproduces `policy_e10.npz` of `runs/2026-12-31_l2_train_F0_s42` (seed 42).
7. **Regression.** The existing suite (172 tests) passes.

## 7. Files (planned)
- `panda_core/learning/dagger.py`: the collection agent (built on `grip_diag.GripProbeAgent`, writing labelled windows), truncation and aggregation.
- `scripts/l2_dagger.py`: `collect`, `demo`, `train`, `eval`, `analyse`, `plots`, with a heartbeat and a stall guard as in L2-D2.
- `docs/L2_DAGGER.md`: the results, written after the run. Existing files are not changed apart from adding a link.
- No new dependency.

## 8. Limits known in advance
- The expert is a time script. Its answer in a BC state is the script's answer, which need not be the best correction. For example, after a wrong close it reopens fully rather than backing off slightly.
- One simulator, one gripper stiffness, one friction, two can masses. The result says nothing about the real robot.
- The arm is still scripted. Only the contact phase (the grip) is learned. Vision-based approach is out of scope.
- Three training seeds give a range, not a population estimate.

## 9. Out of scope in this step
200-episode collection, F1/F3, Delta Action, longer history, GRU, loss reweighting (each can follow with its own plan), the test split of the base demonstrations, the real robot, and paid LLM calls.
