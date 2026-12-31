# L2 — Data-centric imitation learning under a limited training budget (plan)

**Status:** plan, 2026-12-31. Nothing is implemented. No demonstrations are collected beyond the free audit below, and no training has been run.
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
N training windows. Every condition draws the same number of windows per epoch, B · U (batch size times updates), with replacement.
- **F0, uniform:** p_i = 1/N.
- **F2, phase-aware, static:** p_i ∝ f(phase_i)^−β, from the train split's phase frequencies f. The exponent β (planned 0.5) and any cap are **taken from `samplers.py` when it is read**, and frozen before the first run.
- **F1, loss-aware (designed, not run first):**
  - one uniform warm-up epoch;
  - ℓ̄_i ← 0.9 ℓ̄_i + 0.1 ℓ_i (detached per-window loss);
  - q_i ∝ ℓ̄_i^(1/T) with T = 0.5;
  - p_i = 0.8 q_i + 0.2/N;
  - cap p_i ≤ 20/N and renormalise.
- **F3:** the F2 weight times the F1 weight, with the same mixing and cap.
- No inverse-probability loss weighting.
- **Logged per epoch:** effective sample size 1/Σp², unique windows and episodes drawn, the share of draws per phase, and the maximum repeat count of a window.

## 5. Policy and training
- **Model:** an MLP, input H × 18 (q 7, finger 1, tau_ext 7 minus the tare reading, tactile3 as normal and vertical per pad), 2 hidden layers of 256 units, ReLU, output the grip target.
  - Inputs and target are normalised with train statistics.
  - Huber loss. The arm is not learned in L2-G.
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

## 8. Proposed source changes (after approval)
- `panda_core/learning/`: `demonstrations.py` (a recorder hook on `PoseGrasp.tick_hooks`), `dataset.py` (split, windows, manifest), `samplers.py` (F0–F3), `policy.py` (MLP and the grip-controller adapter), `trainer.py`.
- `scripts/l2_bc.py`: subcommands `collect`, `train`, `eval`.
- `tests/test_l2_*.py`: split isolation, sampler probabilities, determinism and resume, loss masking.
- **Not changed:** the rule-based controllers and S-stage code (the policy plugs in through the existing `grip_controller` hook).

## 9. Execution, once approved
```
python scripts/l2_bc.py collect --seeds 11000:20          # pilot
python scripts/l2_bc.py train --sampler F0 --seed 42 --epochs 10
python scripts/l2_bc.py train --sampler F2 --seed 42 --epochs 10
python scripts/l2_bc.py eval RUN --epochs 1,2,3,5,10 --seeds 11600:100
```
Each step writes `runs/<date>_l2_*` with its config, commit and manifest hash.

## Limits
- Simulation only.
- One task, and a grip-only policy in the main study.
- The expert's own timeline is kept, so this tests what to learn from, not motion learning.
- The Open Images analogy is a motivation, not a claim.
