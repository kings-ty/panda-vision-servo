# L2-D — Why the pilot BC policy fails in closed loop (diagnosis)

**Status:** run on 2026-12-31. Diagnosis only: no training, and the checkpoints, threshold (0.5), model, sampler and data are unchanged. The test split is not used. Plan context: [DATA_CENTRIC_IMITATION_LEARNING.md](DATA_CENTRIC_IMITATION_LEARNING.md) (pilot results).

## 1. Can grip and trigger be replaced independently? (checked in the code first)
The grasp machine (`panda_core/grasp/machine.py`, `PoseGrasp.step`) has two separate hooks:
- `grip_controller(ctl, g_planned)` is called before every command. Returning `None` sends the machine's planned grip, which is the expert's grip; a number replaces it.
- `lift_trigger(ctl)` is asked after the tick, only in LIFT and only until it fires. A non-None value pauses the arm (TRIGGER_TIGHTEN, TRIGGER_SETTLE) and sets the planned grip to that value.

So the two can be swapped one at a time. One additive hook was needed: `crush.EXTERNAL_ATTACH[name].base` wires a built-in strategy first, and the attached agent then replaces parts of it. No strategy was changed.

**A difference found in the pilot wiring.** When the expert's trigger fires (`LiftLoad.trigger`), it also sets `rec["triggered"]` (the expert's after-lift grip then stays fully closed) and `cfg.empty_finger = 0.010` (a closed finger is not taken as an empty hand). The pilot's `GripAgent.trigger` does neither, and its after-lift grip is the gentle target. R3x below controls for this.

## 2. Conditions (exact interventions)
| | grip | trigger | wiring |
|---|---|---|---|
| R0 | expert (`grip_controller` returns None) | expert (`LiftLoad.trigger`, torque, tared in TARE, 0.18 kg) | `early_max_tare` |
| R1 | policy grip | expert | `early_max_tare` |
| R2 | expert | policy p > 0.5; on firing: the expert trigger's effects (`rec.triggered`, `empty_finger` 0.010, target 0.0) | `early_max_tare` |
| R3 | policy grip | policy p > 0.5, pilot semantics (target = policy grip; no other effect) | the pilot `GripAgent`, unchanged |
| R3x | policy grip | as R2 | `early_max_tare` |
| R4 | `fixed_gentle` | none | built-in |
| R5 | `fixed_max` | none | built-in |

- **Checkpoints:** F0 and F2, epochs 1, 2, 3, 5, 10 (training seed 42), each in R1, R2, R3 and R3x.
- **Seeds:** 11600–11699, μ 0.2, one full and one empty can per seed. 4,300 rollouts.
- **Same exogenous randomness:** every condition reads the 21-value observation at the start of every step but the episode's first, as the recorder and `GripAgent` do. The sensor noise is drawn sequentially per read time, so all conditions draw the same noise at the same sim times. The streams stay identical until the states differ.
- **Shadow expert:** where the expert's load estimate exists (all but R4 and R5), its value and decision (load > 0.18 kg) are logged at every trigger query, also where the policy decides (a passive copy in R3). This is the expert's decision on the condition's own state, the reference label for tick-level trigger metrics.
- **Passive policy probabilities:** in R0 the policy does not act. Its p is computed afterwards, for all 10 checkpoints, from the logged observations (batched forward, checked equal to the rollout policy). In R1 the live policy's p is logged but does not act.

### Gates (all pass)
| gate | result |
|---|---|
| R0 = recorded expert (`expert_episode`, seed 11600) | identical outcomes, phases and commands; observations equal to float32 rounding (`tests/test_l2_diag.py`) |
| R3 = pilot `GripAgent` | 2,000 of 2,000 can rows identical (outcome, attempts, peak force, time) to the pilot evaluation |
| base hook = built-in strategy under the same reading schedule | R4 equals `fixed_gentle` with the demo recorder (test) |
| live p = offline p | asserted at every query in R2, R3, R3x |

**Measured caveat.** The reading schedule changes the noise realisation. Plain `fixed_gentle` without per-step reads places can 1 of seed 11600 0.02 s earlier (same outcome), because the PLACE_GUARDED contact check sees different torque noise. So the pilot's expert row (no recorder) and R0 here are different noise realisations of the same expert. Within L2-D every condition uses one schedule.

## 3. Definitions
- **Decision window:** trigger queries in attempt 0 (LIFT, before the trigger fires). In R2, R3 and R3x the window ends at the policy's first firing; in R0 and R1 it ends at the expert's.
- **Tick-level confusion:** policy p > 0.5 against the shadow expert's decision at the same query.
- **Can-level:** a full can should trigger and an empty can should not. Precision, recall and FPR are computed over cans.
- **Phase-wise error:** on R0 and R1 states (labels from the expert's own trigger, as in training: "has triggered before step k in this attempt"), for every step in every phase.
- **First action error:** the first step where the condition's grip command differs from R0's (same seed, same can) by more than 0.5 mm, while the phase timelines still agree.
- **Pad force:** the magnitude of the two noisy tactile3 pad vectors, summed. **Force onset:** first step above 20 N (F_crush). The scored crush uses the simulator's pad meter, not this.

## 4. Results
Run: [`runs/2026-12-31_l2_diag_s11600_n100/`](../runs/2026-12-31_l2_diag_s11600_n100/) (4,300 rollouts, 7-process pool, 29.5 min; `log.txt` has the heartbeat log). Every number below is read from its CSV files:
- `episodes.csv`, `task_summary.csv`, `paired.csv`: task level and McNemar;
- `trigger_summary.csv`, `phase_errors.csv`, `p_hist.csv`, `trigger_queries.csv.gz`: trigger;
- `shift.csv`, `divergence.csv`, `divergence_curves.csv`, `examples.csv.gz`: distribution shift.

`results.pkl` (330 MB) and `r0_traces/` (per-step R0 observations) stay local; `python scripts/l2_diag.py analyse RUN` rebuilds the CSVs from them.

### 4.1 Task level (100 seeds; percentages of 100 cans)
References: R0 (expert) full 85, empty 100, balanced 92.5, both 85; R4 (`fixed_gentle`) full 0, empty 100; R5 (`fixed_max`) full 99, empty 0 (100 crushed).

**Empty cans sorted**
| | F0:1 | F0:2 | F0:3 | F0:5 | F0:10 | F2:1 | F2:2 | F2:3 | F2:5 | F2:10 |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 BC grip + expert trigger | 38 | 0 | 14 | 4 | 19 | 1 | 0 | 0 | 0 | 0 |
| R2 expert grip + BC trigger | 88 | 84 | 96 | 99 | 91 | 68 | 63 | 69 | 91 | 90 |
| R3 BC + BC (pilot) | 38 | 0 | 16 | 3 | 19 | 1 | 0 | 0 | 0 | 0 |
| R3x BC + BC, expert wiring | 38 | 0 | 16 | 3 | 19 | 1 | 0 | 0 | 0 | 0 |

**Full cans sorted**
| | F0:1 | F0:2 | F0:3 | F0:5 | F0:10 | F2:1 | F2:2 | F2:3 | F2:5 | F2:10 |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 92 | 20 | 87 | 89 | 93 | 91 | 92 | 39 | 36 | 23 |
| R2 | 85 | 89 | 82 | 89 | 90 | 87 | 89 | 95 | 91 | 88 |
| R3 | 92 | 23 | 49 | 86 | 94 | 85 | 92 | 37 | 29 | 19 |
| R3x | 92 | 19 | 49 | 86 | 94 | 85 | 92 | 37 | 29 | 19 |

**Balanced success** ((full + empty) / 2)
| | F0:1 | F0:2 | F0:3 | F0:5 | F0:10 | F2:1 | F2:2 | F2:3 | F2:5 | F2:10 |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 65 | 10 | 50 | 46 | 56 | 46 | 46 | 20 | 18 | 12 |
| R2 | 86 | 86 | 89 | 94 | 90 | 78 | 76 | 82 | 91 | 89 |
| R3 | 65 | 12 | 32 | 44 | 56 | 43 | 46 | 18 | 14 | 10 |

**How the empty cans fail** (crushed / not moved, of 100)
| | F0:1 | F0:2 | F0:3 | F0:5 | F0:10 | F2:1 | F2:2 | F2:3 | F2:5 | F2:10 |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 49 / 11 | 100 / 0 | 4 / 80 | 21 / 73 | 75 / 5 | 33 / 66 | 95 / 5 | 1 / 98 | 98 / 2 | 100 / 0 |
| R2 | 12 / 0 | 14 / 0 | 3 / 0 | 1 / 0 | 8 / 0 | 32 / 0 | 37 / 0 | 30 / 0 | 9 / 0 | 10 / 0 |
| R3 | 50 / 11 | 100 / 0 | 5 / 79 | 24 / 70 | 75 / 5 | 39 / 59 | 96 / 4 | 1 / 97 | 98 / 2 | 100 / 0 |

- **Full cans not moved** (R1 / R3): up to 78 / 76 (F0:2) and 73 / 74 (F2:10); 0 in R2 and R0.
- **Both cans sorted:** R2 54–88; R1 and R3 0–34; R0 85.
- **Full dropped:** R0 15, R2 5–18, R1 2–13, R3 1–13.
- **Peak pad force and time** are in `task_summary.csv`: R2 empty-can median 14.0 N, as R0; R3 up to 51 N. Median episode time: R0 19.8 s, the other rows 15.1–22.5 s (shortest where most empty cans are retried, crushed or left).

**Paired McNemar on the same seeds** (`paired.csv`):
- R3 vs R1 on empty cans: at most 2 discordant cans per checkpoint, all p ≥ 0.5.
- R3x vs R3 on empty cans: 0 discordant at every checkpoint. On full cans only F0:2 differs (4 cans, p = 0.12).
- R3 vs R2 on empty cans: R2 better in 50–96 discordant cans, against 0–1 the other way; p ≤ 1.8e-15 at every checkpoint.
- One non-additive case: F0:3 full, R3 vs R1, 5 vs 43 discordant (p = 1.4e-8).

### 4.2 Trigger
Can level. "Passive" means p > 0.5 at any query, without acting. R0 and R1 windows end at the expert's trigger; R2 and R3 windows end at the policy's own firing.

| checkpoint | R0 states, passive: full / empty | R2 live: full / empty, precision | R1 states, passive: full / empty | R3 live: full / empty, precision | tick FPR, empty, R0 states | tick FPR, empty, R1 states |
|---|---|---|---|---|---|---|
| F0:1 | 11 / 12 | 100 / 12, 0.89 | 58 / 39 | 97 / 39, 0.71 | 0.13% | 25.7% |
| F0:2 | 27 / 14 | 100 / 14, 0.88 | 17 / 52 | 18 / 52, 0.26 | 0.16% | 65.1% |
| F0:3 | 2 / 3 | 100 / 3, 0.97 | 0 / 4 | 65 / 4, 0.94 | 0.01% | 1.6% |
| F0:5 | 10 / 1 | 100 / 1, 0.99 | 2 / 19 | 99 / 19, 0.84 | 0.00% | 12.3% |
| F0:10 | 61 / 8 | 100 / 8, 0.93 | 81 / 73 | 100 / 73, 0.58 | 0.04% | 61.9% |
| F2:1 | 100 / 32 | 100 / 32, 0.76 | 92 / 40 | 94 / 40, 0.70 | 0.60% | 20.6% |
| F2:2 | 67 / 37 | 100 / 37, 0.73 | 97 / 94 | 100 / 94, 0.52 | 0.63% | 84.8% |
| F2:3 | 90 / 30 | 100 / 30, 0.77 | 33 / 1 | 46 / 1, 0.98 | 0.43% | 1.0% |
| F2:5 | 61 / 9 | 100 / 9, 0.92 | 20 / 49 | 37 / 49, 0.43 | 0.04% | 39.1% |
| F2:10 | 70 / 10 | 100 / 10, 0.91 | 19 / 46 | 16 / 46, 0.26 | 0.06% | 41.7% |

- **The expert rule:** fires on 100 of 100 full and 0 of 100 empty cans in R0, and on 0 empty cans in R1 at every checkpoint.
- **R2 empty-can crushes equal R2 empty-can firings** at every checkpoint (for example F2:2: 37 fired, 37 crushed). All are crushed in TRIGGER_TIGHTEN.
- **Onset on full cans in R2:** median |error| 0.00–0.10 s against the shadow expert (F2:1 has no comparable onset: all 100 fire early). Early triggers (before the expert's load passes 0.18 kg) range from 0 of 100 (F0:3) to 100 of 100 (F2:1).
- **Maximum p, crossings, first crossing and longest false-positive run** per condition are in `trigger_summary.csv`. On R0 states the longest false-positive run is ≤ 21 ticks. On R1 states it reaches 296 ticks, the whole LIFT.
- **Phase-wise** (`phase_errors.csv`), F0:10, empty cans: trigger FPR on R0 states 0.000 in DESCEND, CLOSE, SETTLE, LIFT and TRANSPORT. On R1 states: 0.005, 0.073, 0.317, 0.618 and 0.206. Offline grip error on R0 states, empty cans, over all phases: 0.08–0.49 mm (F0:10), 0.05–0.48 mm (F2:2), 0.00–0.71 mm (F2:10).

### 4.3 Distribution shift and first errors
- **Sensor distributions, empty cans** (`shift.csv`; p10 / p50 / p90):
  - LIFT pad force: R0 13.75 / 13.75 / 13.75 N; R3 F0:10 13.75 / 36.25 / 43.75 N.
  - LIFT grip command: R0 22.5 mm (all ticks); R3 F0:10 0.5 / 5.5 / 22.5 mm.
  - F2:10 moves already in the approach: grip command p10 17.5 mm (R0 39.5 mm). In SETTLE its torque norm p50 is 25.5 Nm (R0 0.5 Nm).
- **First action error > 0.5 mm** (`divergence.csv`): for 8 of 10 checkpoints in TO_PREGRASP or OBSERVE_SETTLE, a median 5.0–5.6 s before the lift. For F0:3 and F2:3 it is in CLOSE, a median 1.4–1.5 s before the lift.
- **Pad force above 20 N on crushed empty cans:**

  | condition | before the lift | phase |
  |---|---|---|
  | R3 F2:10 | 99 of 100 | DESCEND |
  | R3 F2:5 | 87 of 98 | |
  | R3 F0:2 | 59 of 100 | DESCEND 74 |
  | R3 F0:10 | 41 of 75 | CLOSE 26, TRIGGER_TIGHTEN 22 |

  So in these crushes the force passes the limit before any trigger query exists.
- **Observation distance from R0** (same seed, train-normalised RMS), empty cans, in the 3 s after the first action error: F0:10 stays below 0.05; F2:10 grows from 0.005 to 2.9 (`divergence_curves.csv`).
- **The heads move together** (`examples.csv.gz`, 5 example seeds, empty cans, SETTLE and LIFT ticks): p > 0.5 and grip command < 15 mm coincide in 461 of 466 ticks (R1 F0:10) and 557 of 568 (R1 F2:2). On R0 states neither occurs (865 of 865 ticks).

### 4.4 Figures
In the run directory:
- `fig_success.svg`: R0–R5 success;
- `fig_offline_vs_closed.svg`: offline accuracy vs closed-loop success;
- `fig_trigger_prob.svg`: trigger probability over time;
- `fig_tactile.svg`, `fig_grip.svg`: expert vs BC force and grip trajectories, seed 11600;
- `fig_failure_timeline.svg`: empty-can failure timeline;
- `fig_shift.svg`: observation distribution shift and divergence.

All are drawn by `scripts/l2_diag_plots.py` from the CSVs.

## 5. Hypotheses
Observed facts first, then what they suggest. Nothing below is shown to be a cause beyond what the controlled swap isolates.

| | hypothesis | observed | assessment |
|---|---|---|---|
| H1 | trigger classification failure | With the expert's grip (R2), the policy's trigger fires on 1–37% of empty cans, and each firing crushes. Full cans always trigger (100%), early in 0–100 of 100 depending on the checkpoint. Balanced success is 76–94 (R0 92.5). | **Contributes, secondary.** It explains R2's losses (up to 37 points on empty cans, F2 epochs 1–3 worst), not R3's: once the policy grips, the trigger adds ≤ 2 discordant empty cans (R3 vs R1). |
| H2 | continuous grip control failure | With the expert's trigger, which never fires on an empty can (R1), empty success is 0–38%, equal to R3. Two modes: squeezing (crush up to 100%) and not holding (not moved up to 98% empty, 78% full). Pad force passes 20 N before the lift in up to 99 of 100 crushed cans. | **Main failure, isolated by the swap.** R1 ≈ R3 and R2 ≫ R3 on the same seeds. |
| H3 | compounding errors | The first grip error > 0.5 mm comes ~5 s before the lift; offline per-step grip error on expert states is ≤ 0.71 mm in every phase. Observation distance after the first error grows to 2.9 std within 3 s for F2:10, but stays < 0.05 for F0:10 over the same window. | **Consistent, not shown.** No experiment here separates a single wrong step from accumulation. |
| H4 | closed-loop covariate shift | The same checkpoint's trigger FPR on empty LIFT ticks: 0.0–0.6% on expert states, 1–85% on its own grip's states. LIFT pad force p50 13.75 N (R0) vs 36.25 N (R3 F0:10). | **Supported for the trigger head:** a large, measured shift with a large error change. For the grip head, the shift is a consequence of its own output; the cause of the first grip error is not identified. |
| H5 | grip and trigger interaction | The two heads flip together on BC states (p > 0.5 with grip < 15 mm in 461 of 466 and 557 of 568 ticks, 5 seeds). Outcomes are non-additive at one checkpoint (F0:3 full: R1 87, R2 82, R3 49). The wiring difference (R3x) changes nothing on empty cans. | **Coupling observed.** The policy acts as if it had entered the post-trigger regime (close fully) without the trigger event. That the shared hidden layers cause it is inference. |
| H6 | class imbalance, misleading offline accuracy | Offline all-tick validation trigger error ≤ 0.35% for every checkpoint, with no visible relation to closed-loop empty success (0–38%). A tick FPR of 0.0–0.6% becomes 1–37% of empty cans firing, because each empty can has ~300 LIFT decisions. The trigger label is 1 on 34.9% of windows, mostly after the decision (post-trigger phases). | **Supported as a measurement problem:** tick accuracy does not predict task success. Whether reweighting or relabelling would fix it is not tested here (no new training). |

**What this does not show.**
- Only one training seed, 20 demonstrations, one task, and simulation only.
- The grip head's first error is located (phase, time), not explained here. The follow-up [L2_GRIP_FAILURE_ANALYSIS.md](L2_GRIP_FAILURE_ANALYSIS.md) (L2-D2) explains it as closed-loop drift: the policy copies its own finger reading.
- The 0.5 threshold and the absence of hysteresis were held fixed by design, so their effect is not measured.

## 6. Reproduce
```
python scripts/l2_diag.py run --n 100                       # 30 min on the Mac, 7 processes
python scripts/l2_diag.py analyse runs/2026-12-31_l2_diag_s11600_n100
python scripts/l2_diag.py plots   runs/2026-12-31_l2_diag_s11600_n100
python -m pytest tests/test_l2_diag.py
```
