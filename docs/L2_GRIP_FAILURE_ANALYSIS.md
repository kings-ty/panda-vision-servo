# L2-D2 — Why the BC grip head fails (continuous grip control failure analysis)

**Status:** run on 2027-01-01 ([run directory](../runs/2027-01-01_l2_grip_s11600_n100/)). Diagnosis only: no training, and the checkpoints (F0/F2, epochs 1, 2, 3, 5, 10, training seed 42), the 20-episode demonstration set, the threshold (0.5), the model and the sampler are unchanged. The test split (seeds 11003, 11010, 11013) is not loaded. No real robot. Previous step: [L2_DIAGNOSIS.md](L2_DIAGNOSIS.md) (L2-D), which isolated the grip head as the main failure.

## Summary
All numbers below come from [`runs/2027-01-01_l2_grip_s11600_n100/`](../runs/2027-01-01_l2_grip_s11600_n100/) (7,300 rollouts: seeds 11600–11699, 10 checkpoints; CSVs named in each section).

- **The grip head is accurate open loop and fails closed loop.** On expert states the mean absolute grip error is 0.2–0.5 mm in every phase (train, validation and evaluation states alike). When the BC grip acts (R1), the error against the expert's own answer in the reached state is 3–10 mm (pooled over 10 checkpoints), a 20–50× gap.
- **Mechanism: the policy copies its own finger reading.** Moving the finger reading by 0.5 mm in the window moves the policy's grip by 0.87–1.06 of that amount (median loop gain per phase, empty can). A loop gain near 1 makes the grip an integrator of its own error: a bias of 0.2–0.5 mm per tick gets no correction and accumulates.
- **The action error comes first.** For the empty can in R1, the grip error passes 0.5 mm after 0.01–0.6 s (median; 4.0 s for F0/F2 e3). The observation diverges 3.2–3.5 s in (where it diverges in at least half the seeds), and pad force passes 20 N at 3.4–7.3 s. The grip error exceeded 1 mm before the observation diverged in 100% of empty-can rollouts.
- **The gripper is not over-sensitive.** The expert grip with a constant offset of ±0.1 to ±1.0 mm sorts 98–100% of empty cans with no crush. Outcomes change only at −4 mm (32% crushed) and +4 mm (98% not lifted). R1 crushes come from over-grips above 10 mm.
- **Handing over late does not save the empty can.** Expert until the can is lifted (LIFT_SETTLE), then BC: empty-can success averages 0.30 over the 10 checkpoints (range 0.00–0.69) vs 1.00 for R0. So the hold and transport phases drift as well, not only the close.
- **Hypotheses:** H4 (covariate shift with a copycat feedback loop) supported. H2, H5 and H7 contradicted. H3 mostly contradicted. H6 contradicted at the spec's offset scale. H1 inconclusive (it needs retraining).
- **Recommendation: DAgger first.** The expert can be queried in any BC state (`g_planned`), and the failure appears only in closed loop. Tested in [L2_DAGGER.md](L2_DAGGER.md) (L2-E): negative. DAgger cut the finger-copy but did not make the grip work.

## 1. Implementation audit (read from the source)
| item | what the code does | where |
|---|---|---|
| observation vector | 21 values per tick: arm joints q (7, rad), finger opening (1, m), external joint torque τ_ext (7, Nm, with noise), 3-axis pad force of both pads (6, N, with noise). No phase, time, can identity or previous command. | `panda_core/learning/demo.py:26-27` (`read_obs`) |
| history | H = 10 readings (0.1 s), the window ending at the reading for the current step; before the can's first reading the window is padded with that first reading (training and rollout alike) | `bc.py:22`, `bc.py:62` (`Windows`), `demo.py:123` (`GripAgent.decide`) |
| action | **absolute** finger target (m, 0 = closed, 0.04 = open), one per 10 ms step, plus a lift-trigger logit. Not a delta. | `demo.py:51-63` (`_arrays`), `bc.py:104-108` (`GripMLP`, 2 outputs) |
| normalisation | inputs: per-feature mean/std of the train observations (each observation once); grip: one scalar mean 23.63 mm, std 15.97 mm (train windows). The same for F0 and F2 (one train split). | `bc.py:85-100` (`Norm.fit`), `bc.py:171` |
| output activation | linear (no tanh/sigmoid on the grip); sigmoid on the trigger logit | `bc.py:104-108`, `bc.py:142` |
| denormalisation and clipping | g = y·15.97 mm + 23.63 mm, clipped to [0, 0.04] m at inference (twice: `NumpyPolicy` and `GripAgent`); training loss on the unclipped output | `bc.py:141-142`, `demo.py:134`, `bc.py:114-117` |
| grip loss | Huber, δ = 1 in normalised units (= 16 mm): quadratic for every error below 16 mm | `bc.py:114-117` (`per_window_loss`) |
| trigger loss | BCE with logits on the label "the expert has stopped to tighten before step k in this attempt" | `bc.py:117`, `demo.py:62` |
| relative weight | 1 : 1, summed per window, mean over the batch | `bc.py:114-117`, `bc.py:184` |
| trigger threshold | p > 0.5 fires (once per attempt, LIFT only) | `demo.py:136-141` |
| final command | `PoseGrasp.step`: the planned grip `g = seg.at(t)` is replaced by `grip_controller`'s value; `robot.command(q, g)` writes `ctrl[7]`; the MuJoCo actuator clamps to its ctrlrange [0, 0.04]; position servo kp 1400 N/m (step 2's STRONG grip) | `panda_core/grasp/machine.py:269-278`, `panda_core/sim/robot.py:102-105`, `panda_core/eval/sort.py:46` |
| expert's grip | a time script, not feedback: open (40 mm) until CLOSE, a 1 s cosine ramp to the gentle target `radius − 15 N / kp` = 22.29 mm, held through LIFT; after the lift fully closed (0) for a heavy (triggered) can, or the mass-based transport target (≈ 28.6 mm, ≈ 6 N) for an empty can; the trigger closes fully (0) | `machine.py:123-157`, `machine.py:269`, `panda_core/eval/crush.py:189-190`, `crush.py:389-393`, `crush.py:476-518`, `panda_core/control/trajectory.py:22-24` |
| time alignment | demonstration: the recorder reads after each tick; `obs_pre[k]` = the reading after step k−1, the label = the command of step k. Rollout: the agent reads at the start of step k, before commanding; the same reading. The episode's first command has no reading (the machine's open command) in both. | `demo.py:30-49`, `demo.py:57-60`, `demo.py:128-134` |

Checked, not only read: L2's replay gate reproduces the demonstrations exactly from the recorded actions; L2-D's live p equals the offline p; here the live grip equals the offline forward pass on the logged window at every step of every BC rollout (asserted in the worker), and the probe agent reproduces L2-D's R0 and R1 rows (`tests/test_l2_grip.py`).

## 2. Method
### 2.1 Probe agent (`panda_core/learning/grip_diag.py`)
Always on the `early_max_tare` base (the expert's script, configuration, load estimate and trigger). At every step but the episode's first it reads the observation at the start of the step (as every L2 and L2-D condition, so the noise streams are shared until the states differ), evaluates the policy on its window whether the policy acts or not, and logs both the command sent and **the expert's planned grip for that tick (`g_planned`)**.

**Can the expert be queried in a BC state?** Yes, for this expert. Its grip is the script's value for the controller's state (phase, time in phase), and the decisions that depend on sensing (the load trigger, the after-lift mass estimate) run as tick hooks on every tick in every condition, so they are computed on the BC's own state. `g_planned` is therefore what the expert would command in that state, not the expert trajectory's action at the same time index. Two limits: (a) where the policy's trigger has fired (R3x-type rollouts), the planned grip follows that decision (fully closed); the grip-head error is therefore taken from the expert-trigger rollouts (R1) and reported separately; (b) the expert would never have reached some of these states, and its script does not react to them (it would command 40 mm whatever the finger reads); that is the expert's policy, not an approximation.

### 2.2 Conditions (seeds 11600–11699, μ 0.2, one empty and one full can per seed)
| label | grip | trigger | rollouts |
|---|---|---|---|
| R0 | expert | expert | 100 |
| R1 = `HO:start:expert` | BC from the first command | expert | 10 checkpoints × 100 |
| R3x = `HO:start:bc` | BC from the first command | BC (expert trigger's effects) | 10 × 100 |
| `HO:<phase>:bc` | expert until the controller first enters `<phase>` (DESCEND, CLOSE, SETTLE, LIFT_SETTLE), BC from then on for the rest of the can | expert before, BC after | 4 × 10 × 100 |
| `D:<δ>` | expert planned grip + δ (constant, every step), clipped to [0, 40] mm | expert | 12 × 100 |

δ ∈ {±0.1, ±0.25, ±0.5, ±1.0} mm (the spec) plus ±2 and ±4 mm (added to find where the outcome changes). Negative δ is a tighter grip (a smaller target).

**Branching from the same state.** The simulator is deterministic and the noise is drawn per read time, so a handover rollout is the R0 rollout until the handover: its observations and commands are bit-identical to R0's up to that step (checked on every first can; `tests/test_l2_grip.py`). This is equivalent to branching from a snapshot. It holds only for the first can of an episode: the second can starts where the first can's rollout left the arm, so after any BC part on can 1 the second can's start differs from R0's.

### 2.3 Definitions
- **Error** e = BC target − expert target (mm). **Over-gripping:** e < −0.5 mm (tighter than the expert); **under-gripping:** e > +0.5 mm.
- **Open loop (A):** the policy on expert states. Train and validation demonstrations (label: the recorded command) and R0 on the evaluation seeds (label: R0's command).
- **Closed loop (B):** the policy acting (R1), label `g_planned` in the state it reached.
- **First events** (per can, against R0 on the same seed, while the phase timelines agree): first command difference; first |e| above 0.5, 1 and 2 mm; first pad-force difference above 1 N (simulator pad meter); first observation difference (any feature); first observation divergence (RMS distance above 1 train std); first trigger-probability difference above 0.1; first pad force above 20 N; first failed check (attempt > 0).
- **Loop gain:** d(policy grip)/d(finger reading), the finger reading shifted by 0.5 mm in all 10 window slots, on R0 states, where neither output is clipped. A gain near 1 means the policy passes a persistent finger offset straight to its command.
- **Nearest neighbours:** the train windows in the policy's input space (normalised, 210 values), 1-NN and 10-NN among windows of **other episodes** only (so adjacent ticks of the same episode never match).

## 3. Expert action distribution (train demonstrations, `expert_actions.csv`, figure `fig_expert_actions.svg`)
| phase | empty can: grip mean ± std (mm) | full can | note |
|---|---|---|---|
| approach, DESCEND | 40.0 ± 0 | 40.0 ± 0 | constant (open) |
| CLOSE | 31.2 ± 6.3 (ramp 40 → 22.29) | same | the only phase where the target moves every tick (−0.18 mm per step on average) |
| SETTLE, LIFT | 22.29 ± 0 | 22.29 (LIFT: 0 after the trigger) | constant |
| TRIGGER | — | 5.7 ± 8.0 (ramp to 0) | heavy can only |
| TIGHTEN | 27.0 ± 2.3 (ramp to ≈ 28.6) | 0 | |
| TRANSPORT, PLACE | 28.65 ± 0.03 | 0 | |
| release | 38.0 ± 3.6 | 32.9 ± 12.8 | ramp to 40 |

The expert is a time script. Outside the ramps (CLOSE, TRIGGER, TIGHTEN, release) its action is constant within a phase, and the grip is mostly predictable from the finger reading. On validation, a ridge regression from the 10-reading window predicts the grip with 0.15 mm MAE. Without the finger it gets 3.9 mm (`timing_check.csv`).

**Obs–action conflicts** (`nn_summary.csv`, `nn_similarity_bins.csv`, `nn_conflicts.csv`, figure `fig_similarity.svg`). These are cross-episode 1-NN pairs in the policy's normalised input space (57,735 train windows, median distance 0.32). The expert's action differs by more than 1 mm in 7.7% of pairs and by more than 5 mm in 0.7%. These pairs concentrate in CLOSE (69% above 1 mm), TIGHTEN and LIFT_SETTLE of the empty can (39% and 25%), TRIGGER (29%) and release (19–23%), which are the ramp phases. In all other phases the rate is below 2%. The distance weights the finger as 1 of 21 features per reading. In the pairs above 1 mm, the finger readings differ by a median of 0.36 mm (against 0.0005 mm for all pairs), and the top conflicts differ by 4–8 mm in finger. So most "conflicts" are windows the metric calls close while the input that carries the target differs. About half (53%) have fingers within 0.5 mm; they sit at the ramp starts, where the script's timing is not yet visible in the readings.

## 4. First errors (R1 and handovers, against R0 on the same seed; `first_error.csv`, `first_error_summary.csv`, figure `fig_first_error_timeline.svg`)
Empty can (the first can, where branching is exact), median over 100 seeds, in seconds from the can's start:

| condition | checkpoint | grip error > 0.5 mm | > 2 mm | pad force differs > 1 N | obs diverges (n) | pad > 20 N | error before obs divergence |
|---|---|---|---|---|---|---|---|
| R1 | F0 e2 | 0.01 | 0.20 | 3.37 | 3.22 (78) | 3.50 | 100% |
| R1 | F0 e10 | 0.07 | 3.16 | 4.12 | 3.45 (7) | 5.50 (75) | 100% |
| R1 | F2 e5 | 0.03 | 0.38 | 3.25 | 3.25 (93) | 3.46 | 100% |
| HO:CLOSE | F0 e2 | 4.08 (handover 4.07) | 4.15 | 4.41 | — | 5.14 | 100% |
| HO:CLOSE | F0 e10 | 4.19 | 4.69 | 4.54 | — | 6.16 (61) | 100% |
| HO:LIFT_SETTLE | F0 e2 | 8.66 (handover 8.53) | 9.02 | 8.74 | — | 9.04 (61) | 100% |

R0 phase starts (median): DESCEND 2.10 s, CLOSE 4.07 s, SETTLE 5.07 s, LIFT 5.57 s, LIFT_SETTLE 8.53 s. The first grip difference comes within one or two ticks of the BC taking over. An error of 2 mm follows within 0.05–0.6 s. The pad force and then the observation change only after the finger has moved. No rollout shows the sensors moving before the action. **The action error comes before the sensor shift**, as expected if BC drives the shift and unobserved disturbances play no part. For the full (second) can, "first observation difference" is at 0 s by construction, because its start depends on the first can's rollout; its timings are in the CSV but not used here.

## 5. Open loop vs closed loop (`open_vs_closed.csv`, figure `fig_open_vs_closed.svg`)
Pooled over the 10 checkpoints and both cans. Error e = BC − expert (mm). Over = e < −0.5 mm, under = e > +0.5 mm.

| phase | open loop on R0 states: MAE / signed / over / under | closed loop R1 (label `g_planned`): MAE / RMSE / signed / max / over / under |
|---|---|---|
| approach | 0.18 / −0.18 / 0.14 / 0.00 | 3.43 / 8.86 / −3.43 / 40 / 0.42 / 0.00 |
| DESCEND | 0.18 / −0.18 / 0.14 / 0.00 | 8.25 / 14.86 / −8.25 / 40 / 0.52 / 0.00 |
| CLOSE | 0.51 / +0.12 / 0.16 / 0.28 | 9.89 / 14.62 / −3.83 / 40 / 0.50 / 0.41 |
| SETTLE | 0.38 / −0.17 / 0.21 / 0.07 | 8.93 / 13.09 / +1.51 / 40 / 0.29 / 0.54 |
| LIFT | 0.28 / +0.03 / 0.09 / 0.11 | 6.72 / 11.09 / +0.35 / 40 / 0.25 / 0.43 |
| LIFT_SETTLE | 0.23 / +0.14 / 0.02 / 0.14 | 7.67 / 11.28 / +1.85 / 40 / 0.20 / 0.49 |
| TIGHTEN | 0.28 / −0.01 / 0.13 / 0.10 | 7.76 / 11.99 / −0.10 / 40 / 0.23 / 0.45 |
| TRANSPORT | 0.35 / +0.16 / 0.06 / 0.16 | 5.84 / 10.16 / −0.67 / 40 / 0.31 / 0.41 |
| release | 0.48 / −0.27 / 0.18 / 0.08 | 2.64 / 7.68 / −2.28 / 40 / 0.28 / 0.05 |

On the train and validation demonstrations the open-loop errors match the table's first column: MAE 0.17–0.57 mm, validation only 0.0–0.2 mm above train. The open-loop bias before contact is negative (−0.2 mm, tighter) in every checkpoint. Closed loop, that side grows into an early close in approach and DESCEND (signed −3.4 and −8.3 mm). R3x (BC trigger too) is in the same CSV and gives the same picture (DESCEND 8.1, CLOSE 9.8 mm MAE).

**Loop gain** (`loop_gain.csv`; R0 states, steps where the output is not clipped, median over the checkpoints, empty can): CLOSE 1.05, SETTLE 0.90, LIFT 0.87, LIFT_SETTLE 0.94, TIGHTEN 0.93, TRANSPORT 0.65. The gain through the last reading alone is about 0.1, so the policy spreads the copy over the whole window. In approach and DESCEND most outputs are clipped at 40 mm (70–93%). The finger-copy shows where the target is 40 mm and the reading falls below it: the policy then follows the finger down.

## 6. Counterfactual handovers (`task_summary.csv`, `paired.csv`)
Expert until the controller first enters the phase, BC grip and trigger after that. Mean over the 10 checkpoints, with the [min, max] range:

| handover | empty sorted | empty crushed | empty not moved | full sorted | both |
|---|---|---|---|---|---|
| R0 (expert throughout) | 1.00 | 0.00 | 0.00 | 0.85 | 0.85 |
| start (R3x) | 0.08 [0.00, 0.38] | 0.59 | 0.33 | 0.60 [0.19, 0.94] | 0.06 |
| DESCEND | 0.08 [0.00, 0.37] | 0.57 | 0.33 | 0.71 [0.34, 0.97] | 0.07 |
| CLOSE | 0.14 [0.00, 0.45] | 0.52 | 0.34 | 0.83 [0.36, 1.00] | 0.11 |
| SETTLE | 0.13 [0.00, 0.46] | 0.57 | 0.29 | 0.89 [0.62, 1.00] | 0.11 |
| LIFT_SETTLE | 0.30 [0.00, 0.69] | 0.30 | 0.37 | 0.91 [0.89, 0.95] | 0.26 |

Before the handover, every one of the 6,000 first-can branches matched R0 bit for bit (observations and commands). A later handover helps the full can most; for it, the close is where BC loses it. For the empty can even the latest handover still fails in 70% of cases on average. With BC taking over after the can is lifted, it crushes the can in TIGHTEN (the planned tightening to 28.6 mm overshoots) or loosens it in TRANSPORT. The paired tests against the start handover (McNemar, per checkpoint) show LIFT_SETTLE better for the empty can in 7 of 10 checkpoints (p < 0.05). Against R0, every handover is worse for the empty can in every checkpoint (p < 10⁻⁹). **No single phase explains the failure.** The grip head fails in every phase where the target must be held against the finger feedback.

## 7. Offset sensitivity (`offset_summary.csv`, `offset_cans.csv`, figure `fig_offset.svg`)
The expert grip plus a constant δ at every step, with the expert trigger (negative = tighter):

| δ (mm) | −4 | −2 | −1 | −0.5 | −0.25 | −0.1 | 0 (R0) | +0.1 | +0.25 | +0.5 | +1 | +2 | +4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| empty sorted | 0.68 | 0.98 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 0.98 | 0.98 | 0.96 | 0.00 |
| empty crushed | 0.32 | 0.02 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| empty peak force, median (N) | 19.3 | 16.6 | 15.3 | 14.6 | 14.3 | 14.1 | 14.0 | 13.8 | 13.6 | 13.3 | 12.6 | 11.3 | 8.7 |
| full sorted | 0.96 | 0.95 | 0.91 | 0.98 | 0.90 | 0.87 | 0.85 | 0.93 | 0.91 | 0.92 | 0.85 | 0.80 | 0.92 |

The ±2 and ±4 mm columns go beyond the spec's grid, to find where the outcome changes. Within the spec's ±1 mm the empty can never crushes, and its peak force moves by about 1.3 N per mm, as the 1.4 N/mm servo stiffness predicts. The task tolerates roughly −2 to +2 mm. At −4 mm a third of the empty cans crush; at +4 mm the empty can slips (98% not lifted). The full can's failures (4–20% dropped to the floor) show no trend with δ and include R0's own 15%. They are the expert's baseline heavy-can drop, not an effect of the offset.

**Force vs error** (`force_vs_error.csv`, figure `fig_force_vs_error.svg`): for the empty can in R1, the largest over-grip in contact correlates with peak pad force at r = 0.86 (offset runs: r = 0.98). R1 empty cans with an over-grip above 15 mm (545 of 974 with contact) crush 99% of the time. Between 0 and 10 mm the crush rate is 0–17%.

## 8. Hypotheses
| | hypothesis | verdict | evidence |
|---|---|---|---|
| H1 | representation: an absolute target is the wrong action | **inconclusive** | Not tested without retraining. The trained policy already behaves like a delta on the finger (loop gain 0.87–1.06), so a delta action would make that explicit but not remove the integrator. |
| H2 | partial observability: the window lacks the information | **contradicted** (on expert states) | A linear map from the window predicts the grip at 0.15 mm (validation) and the MLP reaches 0.2–0.5 mm. The information is there, but it runs through the finger reading, which the policy itself moves. |
| H3 | multimodality: the same observation, different actions | **mostly contradicted** | 7.7% of cross-episode 1-NN pairs differ by > 1 mm, only in ramp phases, and mostly with different finger readings. A unimodal linear fit reaches 0.15 mm. A minority at the ramp starts (timing not yet visible) is ambiguous. |
| H4 | covariate shift | **supported** | Open loop 0.2–0.5 mm vs closed loop 3–10 mm MAE. The error comes first in 100% of empty-can rollouts. A loop gain near 1 turns a sub-millimetre bias into drift. Even a handover after the lift fails. |
| H5 | loss imbalance: the trigger BCE drowns the grip | **contradicted** | On the train windows, the grip term is 12–92% of the loss depending on the checkpoint (`loss_balance.csv`), and 93–100% in DESCEND and TIGHTEN (73–99% in approach), where the drift starts. Only in TRIGGER and (for some checkpoints) LIFT and SETTLE does the BCE dominate. Huber is quadratic for every error below 16 mm, and a 1 mm error costs 2.0e-3, at or above the mean trigger BCE of every checkpoint (5e-5 to 7.9e-3). Also, the open-loop grip error is already sub-millimetre, so the loss did fit the grip. |
| H6 | physical sensitivity: sub-mm errors already fail | **contradicted** at the spec's scale | The expert ± 1 mm never crushes and sorts 98–100% of empty cans. The margin is about ±2 mm. BC failures come from errors an order of magnitude larger. |
| H7 | timing: obs/action misaligned | **contradicted** | The audit finds the same reading in demonstration and rollout. Ridge error grows monotonically with lag from −3 to +3 (0.10 → 0.22 mm) and shows no offset peak. |

## 9. Recommendation
**DAgger first.** The failure appears only in closed loop (H4). The expert can be queried exactly in any BC state (`g_planned`, §2.1), so labels for the states BC visits cost no new script. More demonstrations (from the expert's own distribution) would mainly add more states where the policy is already at 0.2–0.5 mm. A longer history or a GRU adds information the window does not lack (H2, H7). Loss reweighting addresses an imbalance that is not there (H5). A delta action (H1) is the second candidate: it changes the parametrisation of the copy behaviour without adding any correction signal. Test it after DAgger or alongside it, as a controlled comparison.

Before any new training, the DAgger plan (iterations, β schedule, number of rollouts, stop rule) goes into a spec for approval, as for every step.

## 10. Limits
- One simulator, one gripper stiffness (kp 1400 N/m), one friction (μ 0.2), one empty and one full can, 100 evaluation seeds. No real robot, and no sim-to-real claim.
- The expert is a time script. Querying it in BC states gives its scripted answer, which need not be the best action in a state it never visits (for example, when the finger has already closed to 15 mm in DESCEND it still answers 40 mm).
- Exact branching holds for the first (empty) can only. Full-can first-event timings and handover outcomes also include differences in the second can's start.
- The nearest-neighbour metric is the policy's normalised input distance. Another metric (for example, finger-weighted) would count conflicts differently. §3 reports the finger difference for this reason.
- H1 is not tested (no retraining allowed in this step).
- The `pre_handover_obs_equal` gate was written as [equal, total] = [6000, 6000] by the run and is relabelled [compared, mismatched] = [6000, 0] in `metrics.json` (same data). The script now writes the latter.

## 11. Reproduce
```
python scripts/l2_grip.py run --n 100             # rollouts + analysis (~45 min on 7 workers)
python scripts/l2_grip.py analyse runs/<RUN>      # re-analyse results.pkl
python scripts/l2_grip.py plots runs/<RUN>        # the seven figures (SVG; data in the CSVs)
pytest tests/test_l2_grip.py
```
`results.pkl` (41 MB) and `r0_traces/` (63 MB) are not committed; `run` recreates them deterministically.
