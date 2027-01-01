# L2-F — does the policy lack phase and time? (plan and criteria, draft)

**Status:** approved and run on 2027-01-01. Results: [L2_OBS.md](L2_OBS.md) (negative; final seeds not run, see there).

## Question
L2-E ([L2_DAGGER.md](L2_DAGGER.md)) ended with an untested hypothesis. The expert's grip target follows a *time script*: when a ramp starts and how far it has run. The policy's observation (joints, finger, τ_ext, pad force over 0.1 s) does not show that. In the demonstrations the finger was the only cue that tracked the script. When DAgger removed that shortcut, the policy could no longer tell which target to follow.

This experiment keeps the two-can task, the data, the training seeds and the update count unchanged. **Only the policy input changes.**

| Condition | Policy input |
|---|---|
| A | The current window: H = 10 observations, 0.1 s (210 numbers). This is the existing BC. |
| B | A + the arm controller's current phase (one-hot over the 18 phases in the train demos, plus one "other" slot) |
| C | B + time since the controller entered that phase, s |

Phase and elapsed time are added for the current step only, not per row of the window.

## Is this information available when the robot runs?
- **Yes, for both.** The arm is run by our own state machine (`PoseGrasp`). It knows its current state and when it entered it (`ctl.state`, the segment start time). No expert grip internals are passed: not the ramp's start, not the planned grip `g_planned`, not the trigger label.
- **One confound is named before the run.** Two phases, `TRIGGER_TIGHTEN` and `TRIGGER_SETTLE`, exist only after a lift trigger has fired.
  - In R1 (expert trigger), B and C therefore see that the *expert* has triggered. That is an arm-controller fact at run time, but it carries the expert's decision.
  - In R3x (BC trigger), the same phases follow the *policy's own* trigger, so there is no leak.
  - R1 is the first comparison, as asked; R3x is the check that the result does not depend on that leak.

## Fixed across A, B, C
- **Data:** the 14 base train episodes (seeds 11000–11019 split as before), 57,735 windows. Validation on the same 3 val episodes; test episodes stay unloaded.
- **Training:**
  - F0 uniform sampler, 10 epochs, 2,260 steps, Adam lr 1e-3, batch 256, Huber + BCE.
  - Training seeds 42, 123 and 2026.
  - **The same sampled batches:** the sampler's draws depend only on the seed, and `idx_sha256` is checked equal across A, B and C.
- **Model:** MLP 256-256-2. Only the first layer's input width differs (210, 229, 230).
  - Initial weights cannot be identical across input widths.
  - The weights shared with A (everything except the new first-layer columns) are copied from A's initialisation for the same seed, and the new columns are initialised to zero.
  - At step 0, B and C therefore output exactly what A outputs.
- **Normalisation:** the observation part is frozen, as in L2-E. Elapsed time is scaled by the train mean and std; the one-hot is not scaled.
- **A is not retrained.** It is the round-0 model of L2-E (`runs/2027-01-01_l2_dagger`), which reproduces `policy_e10` of the L2 train run exactly (`tests/test_l2_dagger.py`).

## Evaluation
- **Seeds:** development seeds 11600–11699 for all checkpoints (epochs 3, 5, 10). **Final seeds 11800–11899**, still unused, only for epoch 10, after the development results are written down.
- **Modes, in order:**
  1. **R1:** BC grip + expert trigger. This is the grip-only comparison.
  2. **R3x:** BC grip + BC trigger, same wiring as L2-E.
- **Metrics, per condition, training seed and checkpoint:**
  - both cans sorted (primary);
  - empty can crushed (pad > 20 N);
  - full can dropped;
  - empty can not moved;
  - closed-loop grip MAE against `g_planned` on BC states;
  - loop gain (as L2-D2);
  - validation grip MAE and trigger accuracy.
- **Statistics:** paired McNemar per training seed on the same evaluation seeds, for C vs B, B vs A and C vs A.

## Success criteria (frozen before any B/C training)
1. **"Time helps"** (the question asked): in R1 at epoch 10, C > B in both-sorted with McNemar p < 0.05 for at least 2 of 3 training seeds on the development seeds, and the same direction on the final seeds for those seeds.
2. **"Phase helps"**: B > A, by the same rule.
3. **It holds with the BC trigger:** in R3x at epoch 10, the winner of 1 or 2 is not worse than its reference (C vs B, or B vs A) in both-sorted for any training seed (no McNemar p < 0.05 against it). Empty-can crush and full-can drop are reported side by side.
4. If neither 1 nor 2 holds, the hypothesis of L2-E is **not supported** in this form, and the doc says so.

## Tests before the run
1. Windows plus phase and elapsed time built in training equal what the policy receives in a rollout (atol 1e-6) for one seed and all phases.
2. The sampler draws are identical across A, B and C for each training seed.
3. B and C at step 0 output exactly A's output.
4. A unseen phase at run time maps to the "other" slot (tested with a forced `RECOVER_*` state).
5. Seed sets are disjoint (train / val / test / development / final).

## Cost (Mac, pool of 7)
- Training: 6 new models (B, C × 3 seeds) × 2,260 steps, a few minutes.
- Development evaluation: 3 conditions × 3 seeds × 3 checkpoints × 2 modes × 100 seeds = 5,400 rollouts, about 30 min (L2-E: 5,400 rollouts plus collection in 34 min).
- Final: 3 × 3 × 1 × 2 × 100 = 1,800 rollouts, about 10 min.

## Not claimed
No real-robot or sim-to-real claim. A positive result would show that this information helps *this* policy copy *this* time-scripted expert. It would not show that time is needed for grip control in general.
