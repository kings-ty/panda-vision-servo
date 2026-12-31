# L2 — Data-centric imitation learning under a limited training budget (plan)

**Status:** plan approved 2026-12-31; pilot (20 demonstrations, F0 and F2, training seed 42) implemented and run on 2026-12-31. Results are in [Pilot results](#pilot-results-2026-12-31). The 200-episode run, F1 and F3 have not been run; they wait for review. Closed-loop diagnosis of the pilot checkpoints (no training): [L2_DIAGNOSIS.md](L2_DIAGNOSIS.md).
- Requested: the user's prompt "Franka — Data-Centric Imitation Learning & Dynamic Sampling".
- **Not yet read: the reference sampler.** `franka_transfer/` (`README.md`, `adapter.py`, `samplers.py`, commit e65eb8e) is on the KCL HPC only.
  - The commit is not on GitHub (`gh api …/commits/e65eb8e` → 422).
  - `scp` of `~/franka_transfer-e65eb8e.tar.gz` needs an interactive HPC login. The connection was closed without one.
  - §4 is therefore written from the prompt's parameters. It is to be checked against `samplers.py` before approval.

## Question
Can non-uniform sampling of demonstration windows improve closed-loop manipulation success, at the same number of optimizer updates?

- **H1.** Prioritising rare phases raises early success.
- **H2.** The gain shrinks or reverses with more updates.
- **H3.** Prioritising high-loss windows helps hard situations.

**Motivation:** Open Images V7, label-aware against uniform sampling: +1.42 pp mAP at 157 updates, −0.84 pp at 1,570.
- That result is from the e65eb8e work and is not in the public repository.
- The public repository's [efficiency table](https://github.com/kings-ty/Data-Centric-Machine-Learning---Neural-Representation-Analysis/blob/main/docs/data_efficiency.md) is about static subset *selection* (label-aware cohorts), not dynamic sampling.
- Nothing here assumes the image result transfers.

## 1. Source audit

### Reference repositories
| source | where | what is reusable |
|---|---|---|
| public `Data-Centric-…` @ 43ae729 | cloned to the sibling `../dcml` | protocol, not code: fixed manifests with ID hashes (`engine/data.py: ids_sha256`), selection × training seeds crossed, paired trajectories extended from saved optimizer and model states, CPU preflight configs (`configs/checks/`) |
| `franka_transfer/` @ e65eb8e | HPC only | `adapter.record(loss)` and the F0–F3 samplers. **Not read yet** |

### Franka system (this repository)
| item | implementation |
|---|---|
| Expert | `PoseGrasp` (`panda_core/grasp/machine.py`) with the `early_max_tare` setup (`panda_core/eval/crush.py: make_setup`) |
| Episode, reset, randomisation | `run_crush_episode` → `sort.run_episode`. `SortScene.reset(seed)` places 2 cans (15 g, 350 g; same look). μ is set per run (`set_can_friction`) |
| Control rate | 100 Hz (`CONTROL_DT` 0.01 s, two 5 ms MuJoCo steps) |
| Action, per tick | `robot.command(q_arm[7], grip)`: 7 joint position targets (rad), and the finger position target (m; 0 closed, 0.04 open). The squeeze force is `kp·(finger − target)`, kp 1400 N/m |
| Observation available to the controller | `q()` (7, rad), `finger()` (m), `external_torque()` (7, Nm; σ 0.1), `tactile3()` (2 pads × 3 N, hand frame; σ 0.1), and the time |
| Not given to the controller | joint velocities (none are given; only differences of `q`), end-effector pose (computable from `q` by FK, so it is not privileged) |
| Privileged (simulator) | can pose and identity (used only by `symmetric_gt` for the grasp target, as in every S-stage), the pad force used for the crush rule, bin contents |
| Metadata only | the expert's state `ctl.state`. It is used for sampling and is **not** a policy input |
| Success | `outcome_s3`: sorted, crushed (empty can, pad force > 20 N), floor, not_moved, wrong_bin |
| Failure detection | the machine's `CHECK_CLOSE` and `CHECK_LIFT` (finger opening), then a retry |

### Phase frequency, measured
Development seeds 9000–9009, μ 0.2, `early_max_tare`: 20 cans, 40,974 ticks, about 2,050 per can. The expert result was full 10/10, empty 9/10 (1 floor).

| phase | share of ticks |
|---|---|
| LIFT | 15.2% |
| PLACE_GUARDED | 14.5% |
| PLACE | 10.6% |
| DESCEND | 9.6% |
| RETREAT | 8.8% |
| TRANSPORT | 5.9% |
| TO_PREGRASP | 5.4% |
| CLOSE, RELEASE | 4.9% each |
| TO_ABOVE | 3.1% |
| TARE, SETTLE, LIFT_SETTLE, TIGHTEN, TIGHTEN_SETTLE, OBSERVE_SETTLE | 2.4% each |
| **TRIGGER_TIGHTEN, TRIGGER_SETTLE** | **1.2% each** (full cans only) |

- **CLOSE is not rare, and LIFT is the most common phase.**
- The rare phase is the one that decides the task: the trigger tightening that follows the lift-time torque reading.
- H1 therefore becomes concrete: does upweighting TRIGGER_* teach "close fully when it is heavy" sooner?

## 2. What is learned: action design
Behaviour-cloning all 8 action dimensions means cloning IK-planned joint segments. Two risks follow:
- compounding error on the arm;
- near-0% success for both F0 and F2, which the prompt's own stop rule (Phase 8) would catch.

**The decision that matters is the grip.** Two levels:
- **L2-G (main): grip-only BC.**
  - The arm follows the expert's scripted path, so the timeline stays the expert's.
  - The policy outputs the finger target from a history of the observations above.
  - The comparisons are informative, because the bounds are known on this task: `fixed_gentle` sorts 0 full cans, `fixed_max` crushes every empty can, and the expert is near the top.
- **L2-A (extension, only if L2-G works): 8-D BC.** Arm joint deltas plus the grip, the same samplers.

## 3. Data
- **Recording:** one row per tick: episode_id, can_index, t, reset_seed, object_type, μ, q, finger, tau_ext, tactile3, expert grip target, expert arm target, phase, final outcome and termination reason.
  - Object pose is stored for analysis only.
  - Joint velocity and end-effector pose are not stored. The first is not available; the second is FK of q.
- **Seeds:**
  - demonstrations from 11000 (pilot 11000–11019; main 11000–11199; extended to 11499);
  - closed-loop evaluation on 11600–11699, never used for demonstrations;
  - μ 0.2, F_crush 20 N, as L1.
- **Split by episode:** 70 / 15 / 15 (train / validation / test). Windows are made after the split. Normalisation uses train statistics only. Manifests store the episode IDs and a SHA-256 of the sorted window IDs.
- **Window:** the last H ticks of observations, with H = 10 (0.1 s) in the pilot, so that the jump in load at lift is visible. The target is the next grip command. The window's phase is the phase of its target tick.
- **Size:** 200 episodes × 2 cans × ~2,050 ticks ≈ 820k ticks × ~40 floats ≈ 130 MB as float32. Collection is about 3 minutes on the Mac, with a 7-process pool (the baselines ran at about 1.5 s per episode).
- **Expert first:** success and failure distribution on the demonstration seeds, and recorded-action replay must reproduce the expert's result exactly (check 2).

## 4. Samplers (one trainer, one sampler object)
The samplers are not re-implemented. `panda_core/learning/oi/{samplers.py, adapter.py}` are byte copies of `franka_transfer` at dcml commit 5b82215, checked by SHA-256 in `tests/test_l2_bc.py`. Parameters, read from that code and frozen before the first run:
- N training windows; every condition draws N windows per epoch with replacement (F0, F2), batch 256.
- **F0, uniform:** p_i = 1/N.
- **F2, phase-aware, static:** inverse frequency with exponent 1, so each phase k with n_k windows gets mass 1/(K·n_k) per window. Then 20% uniform mixing, then a cap p_i ≤ 20/N (by bisection) and renormalisation. Tags: the expert phase one-hot; the observation mask equals the row.
- **F1, loss-aware (designed, not run):** one uniform warm-up epoch; EMA decay 0.9 on the detached per-window loss; difficulty EMA^(1/T), T = 0.5 (so EMA²); unseen windows get the median EMA; same mixing and cap.
- **F3 (not run):** F2 times F1, same mixing and cap.
- No inverse-probability loss weighting.
- **Logged per epoch:** ESS 1/Σp², unique windows and episodes drawn, maximum repeat, draw share and probability mass per phase, and the SHA-256 of the drawn indices.

## 5. Policy and training
- **Model (as implemented):** an MLP, input H × 21 = 210 (q 7, finger 1, tau_ext 7, tactile3 6; the same noisy readings the expert sees, no tare subtraction), 2 hidden layers of 256 units, ReLU, 2 outputs: the grip target and a lift-trigger logit.
  - The trigger output is needed because the expert's "close fully, pause the arm" decision starts a cosine grip ramp, so its first steps are invisible in the grip value. In the rollout, the trigger fires the expert's own pause (TRIGGER_TIGHTEN, TRIGGER_SETTLE) when p > 0.5 in LIFT; the decision is the policy's.
  - Inputs and grip target are normalised with train statistics.
  - Loss: Huber on the normalised grip plus BCE on the trigger. The arm is not learned in L2-G.
- **Training:** Adam, lr 1e-3, batch 256.
  - Same initial weights per training seed across F0 and F2.
  - Epoch = N draws. `optimizer.step()` is counted.
  - The checkpoint holds the model, the optimizer, the sampler state with its RNG, and the EMA.
- **Rollout:** at each tick of the expert's scripted arm path, the policy's grip replaces the expert's. Action limits are kept: the target is clipped to [0, 0.04] m.
- **Dependency:** `torch` (CPU) as an optional extra `[learning]`, for BC training.
  - It is not on the Mac or the Jetson today.
  - A small MLP needs no GPU. MPS or the KCL GPU only if timing shows a need.
  - Rollouts need MuJoCo, so evaluation runs where the simulator is: the Mac pool.

## 6. Experiment matrix
| | F0 | F2 |
|---|---|---|
| training seeds | 42 (pilot); then 42, 123, 2026 | same |
| checkpoints evaluated | epoch 1, 2, 3, 5, 10 | same |
| evaluation | 100 episodes (200 cans), seeds 11600–11699 | same seeds, paired |

- **Held equal:** data, manifest, model, initial weights, optimizer, lr, batch, draws per epoch, optimizer steps and the evaluation seeds.
- **Reference rows** on the same evaluation seeds: the expert, `fixed_gentle` and `fixed_max`.
- **Primary metric:** paired closed-loop success: per can, sorted without crushing.
- **Secondary metrics:**
  - full and empty separately, crushed, dropped (floor), lift success, attempts and time;
  - peak pad force;
  - validation Huber loss (offline, reported separately);
  - training wall time, ESS and coverage.
- **Uncertainty:** McNemar per checkpoint on the paired cans. Variation across training seeds is shown separately (3 seeds, as a range).
- **Test split:** used once, at the end.
- **Cost:** 2 conditions × 3 seeds × 5 checkpoints × 100 episodes = 3,000 rollouts. At about 2 s each with a 7-process pool, that is about 15 minutes, plus training (minutes on CPU).

## 7. Feasibility gates, before any comparison
Before the pilot:
1. Recording.
2. **Replay:** recorded expert actions reproduce the expert's outcomes exactly.
3. Observation and action alignment (the window ends at t, the target is the command at t).
4. Split isolation (no episode in two splits; manifest hashes).
5. Overfitting one episode: the loss reaches about 0, and the closed-loop rollout of that seed sorts both cans.
6. BC on 20 episodes.
7. Closed loop.
8. Sampler probabilities against their formula (exact, in tests).
9. Reproducible draws.
10. Checkpoint save, resume and then identical next draws.

**Stop rule:** if F0 and F2 both sort under 10% of full cans at epoch 10 in the pilot, no sampling comparison is run, and the cause is reported. The candidate causes: partial observability of the trigger moment, timing of the grip step, and covariate shift after a wrong grip.

## 8. Source changes (as implemented)
- `panda_core/learning/demo.py`: recorder (frame hook), expert episodes, `GripAgent` (policy in the expert's machine), `ReplayAct`, rollout.
- `panda_core/learning/bc.py`: split, windows and manifest, normalisation, MLP, trainer with checkpoint and resume, numpy policy export.
- `panda_core/learning/oi/`: the reference samplers, unchanged (see §4).
- `panda_core/eval/crush.py`: one hook, `EXTERNAL_ATTACH`, so a learned agent can use the existing setup; no strategy changed.
- `scripts/l2_bc.py` (`collect`, `replay`, `overfit`, `train`, `eval`, `analyse`), `scripts/l2_plot.py`, `tests/test_l2_bc.py`.
- **Not changed:** the rule-based controllers, panda.xml, the ROS nodes and demo.launch.py.

## 9. Execution, once approved
```
python scripts/l2_bc.py collect --start 11000 --n 20                 # pilot demonstrations
python scripts/l2_bc.py replay  DEMO_RUN --n 20                      # gate: replay = expert
python scripts/l2_bc.py overfit DEMO_RUN --epochs 150                # gate: one episode
python scripts/l2_bc.py train   DEMO_RUN --sampler F0 --seed 42 --epochs 10
python scripts/l2_bc.py train   DEMO_RUN --sampler F2 --seed 42 --epochs 10
python scripts/l2_bc.py eval    F0_RUN F2_RUN --epochs 1,2,3,5,10    # seeds 11600-11699
python scripts/l2_plot.py       EVAL_RUN F0_RUN F2_RUN
```
Each step writes `runs/<date>_l2_*` with its config, commit and manifest hash.

## Pilot results (2026-12-31)
All numbers below are read from these runs:
- demonstrations: [`runs/2026-12-31_l2_demos_s11000_n20/`](../runs/2026-12-31_l2_demos_s11000_n20/)
- gates: [`runs/2026-12-31_l2_gate_replay/`](../runs/2026-12-31_l2_gate_replay/), [`runs/2026-12-31_l2_gate_overfit/`](../runs/2026-12-31_l2_gate_overfit/)
- training: [`runs/2026-12-31_l2_train_F0_s42/`](../runs/2026-12-31_l2_train_F0_s42/), [`runs/2026-12-31_l2_train_F2_s42/`](../runs/2026-12-31_l2_train_F2_s42/)
- closed loop: [`runs/2026-12-31_l2_eval_s11600_n100/`](../runs/2026-12-31_l2_eval_s11600_n100/) (1,100 episodes, 7-process pool, 7 min)

**Data.** 20 expert episodes, seeds 11000–11019; train 14 / val 3 / test 3 episodes; 57,735 / 12,501 / 12,140 windows. In the train split TRIGGER_TIGHTEN and TRIGGER_SETTLE are 1.21% each; the trigger label is 1 on 34.9% of windows (it stays set after the trigger).

**Gates.**
| gate | result |
|---|---|
| replay of recorded expert actions, 20 episodes | identical outcomes, attempts, peak force and time; 0 observation mismatches of 82,376 |
| overfit one episode (seed 11001, 150 epochs, 2,550 steps) | loss 8.5e-5, grip MAE 0.16 mm, trigger accuracy 1.0; rollout sorts both cans, trigger at 29.08 s vs expert 29.09 s |
| unit tests (`tests/test_l2_bc.py`) | 10 pass: sampler hash, F2 formula and cap, F0 uniform with replacement, F1 warm-up then EMA², split disjoint, windows inside a can, resume, same initial weights, numpy = torch, replay = expert |

**Training (epoch 10, both 2,260 optimizer steps).**
| | F0 | F2 |
|---|---|---|
| ESS / N | 1.000 | 0.677 |
| unique windows drawn / N | 0.633 | 0.570 |
| max repeat of a window | 8 | 11 |
| draw share TRIGGER_TIGHTEN + TRIGGER_SETTLE | 2.5% | 9.5% |
| draw share LIFT | 15.1% | 7.4% |
| val trigger accuracy, all / LIFT / TRIGGER_TIGHTEN | 0.9994 / 1.000 / 0.953 | 0.9995 / 0.999 / 0.967 |
| val grip MAE, LIFT / TRIGGER_TIGHTEN | 0.14 / 0.75 mm | 0.25 / 0.41 mm |

**Closed loop, seeds 11600–11699, μ 0.2 (100 full and 100 empty cans per row).**
| agent : epoch | full sorted | empty sorted | empty crushed | dropped (both) | trigger on empty | onset \|err\| median (n) |
|---|---|---|---|---|---|---|
| expert | 85 | 100 | 0 | 15 | 0 | — |
| F0 : 1 | 92 | 38 | 50 | 6 | 39 | 0.03 s (97) |
| F0 : 2 | 23 | 0 | 100 | 1 | 54 | 0.35 s (18) |
| F0 : 3 | 49 | 16 | 5 | 13 | 4 | 0.23 s (65) |
| F0 : 5 | 86 | 3 | 24 | 16 | 19 | 0.07 s (99) |
| F0 : 10 | 94 | 19 | 75 | 6 | 73 | 0.055 s (100) |
| F2 : 1 | 85 | 1 | 39 | 10 | 40 | 0.09 s (94) |
| F2 : 2 | 92 | 0 | 96 | 8 | 94 | 0.04 s (100) |
| F2 : 3 | 37 | 0 | 1 | 10 | 1 | 0.06 s (46) |
| F2 : 5 | 29 | 0 | 98 | 9 | 49 | 0.25 s (37) |
| F2 : 10 | 19 | 0 | 100 | 7 | 65 | 0.33 s (21) |

Onset error: (policy trigger − first-attempt lift start) − (the same for the expert), full cans where both have a first-attempt lift. Paired McNemar on full-can success, F0 vs F2: epoch 1 p = 0.12, 2 p = 4e-18 (F2 better), 3 p = 0.16, 5 p = 4e-13 (F0 better), 10 p = 1e-20 (F0 better). Learning curves: [`learning_curves.svg`](../runs/2026-12-31_l2_eval_s11600_n100/learning_curves.svg) (`scripts/l2_plot.py`).

**Reading.**
- The stop rule (both under 10% full at epoch 10) is not met: F0 sorts 94, F2 19.
- **The pilot does not show a working grip policy.** No checkpoint sorts empty cans the way the expert does (best 38 / 100, expert 100). Most empty-can failures are crushes, and the policy fires the trigger on empty cans in up to 94 of 100. The high full-can numbers come with this over-triggering, so they are not evidence of load detection.
- Offline and closed-loop results disagree. Validation trigger accuracy is ≥ 0.999 from epoch 2 on, yet closed-loop behaviour swings between checkpoints (F0 full: 92, 23, 49, 86, 94).
- F0 vs F2 differences are large and significant per checkpoint, but they change sign between epochs, with one training seed. They are not a sampling result.
- Not yet measured, so only candidate causes: one false positive among the hundreds of LIFT decisions is enough to crush an empty can; the policy's own grip changes the tactile and torque readings it then sees (covariate shift); the per-step 0.5 threshold has no hysteresis, unlike the expert's rule.
- Not run in this pilot: the `fixed_gentle` and `fixed_max` reference rows, training seeds 123 and 2026, the test split.

## Limits
- Simulation only.
- One task, and a grip-only policy in the main study.
- The expert's own timeline is kept, so this tests what to learn from, not motion learning.
- The Open Images analogy is a motivation, not a claim.
