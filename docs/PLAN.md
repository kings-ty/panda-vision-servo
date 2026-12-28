# panda-vision-servo development plan v2

Dec 16, 2026 · @leo

## Purpose and scope

The existing repository is kept and the work is split into three tracks. Track A is completed first and serves as a job-application portfolio. Track B is the core of PhD research, and Track C is for gaining RL experience.

| Track | Research question | Use | Order |
| --- | --- | --- | --- |
| A — CV & Manipulation | How much more accurate and robust is model-based 6D pose than an HSV pixel servo? | industry CV and robotics applications | 1 |
| B — Physical property estimation | Can physical properties of objects that look the same be estimated from interaction signals, and can that estimate improve control? | PhD and Embodied AI applications | 2 |
| C — RL active exploration | Is RL better than heuristics at choosing exploration actions? | Robot Learning applications | 3 |

Not done:

- benchmarks that learn pick-and-place with PPO/SAC and compare
- defence applications
- sim-to-real or real-world performance claims without real hardware validation
- adding technology unrelated to the research questions (FoundationPose and VLMs are optional)
- refactoring for its own sake

## Facts and constraints confirmed in the code

Perception today is only a 2D pixel error, and the Panda is a position servo, so impedance control is not possible right away. The following was checked on a shallow clone of the main branch as of 2026-12-16. Unchecked items are checked in Phase 0.

| Item | What was found | Effect on the plan |
| --- | --- | --- |
| Perception | `detection.py` (39 lines) masks red with HSV inside an ROI and returns only the pixel error of the largest contour's bbox centre and its width | no 6D pose. Kept as is as Track A's baseline |
| Control interface | `sim_node` writes `joint_commands` straight into `data.ctrl` | the structure uses joint position commands only |
| Actuators | actuator1–7 in `panda.xml` are `general` + `gainprm`/`biasprm` (position servos with built-in PD), and the three wrist joints have forcerange ±12 | torque or impedance control is impossible. A separate model is needed |
| Scene | `sim_node` loads `mjx_single_cube.xml`. Cup and bottle scenes also exist | evaluation scenes are defined anew |
| Sensors | `mjx_single_cube.xml` and `scene.xml` define no sensors | F/T sensors and contact measurement must be added |
| Target mesh | `object_h150mm_rot_x.stl` is at the root, and `reconstruction/align_object.py` handles alignment, scale and inertia | usable as a CAD reference. Units, origin and symmetry unchecked |
| ROS2 nodes | `sim_node` 107 lines, `vision_node` 60 lines, `servo_node` 155 lines (scan → servo → grasp → lift → move → place) | small, so easy to wrap |
| Tests | the README describes how to run pytest | whether test files actually exist is unchecked |
| `legacy/`, `docs/` | mentioned in the README | existence and contents unchecked |

## Architecture

New code goes into `panda_core`, which does not depend on ROS. The existing ROS2 nodes are not touched until the Track A integration stage.

*Diagram: ROS2 only wraps panda\_core, and experiments run in panda\_core (panda\_core structure · 4 ROS2 wrappers, 4 modules, 1 interface)*

The CV side (perception) and the robot-learning side (control, envs) are connected only through `PoseEstimate`. So the two sides are developed separately and integrated by switching the source.

### Interfaces

- `PoseEstimate`: `T_world_obj` (4×4), `confidence` (0–1), `valid`, `source` (`gt` | `gt_noise` | `perception`), `stamp`
- `InteractionTrace`: probe type, and time series of q, dq, joint torques, wrist F/T, contact forces and EE pose recorded at a fixed rate
- `PhysEstimate`: mean and standard deviation per parameter (starting with mass), number of probes used
- `pose_source` is one of `gt`, `gt_noise` and `perception`. The noise model of `gt_noise` is built from the real error distribution measured in the Track A evaluation. Every result file records which source was used.

### Minimal-change principles

1. Add `panda_core` as a new package. Existing files are changed at most at the level of import paths.
2. Do not move `detection.py`. `panda_core.perception.hsv` wraps the existing function as is.
3. ROS integration adds a new `pose_node`. The existing `vision_node` stays, and a launch argument chooses between them.
4. The behaviour of the existing `demo.launch.py` is pinned by a regression test.

### Experiment infrastructure (minimal from the start)

- Config: YAML and dataclasses. Each run saves the final config, the git commit hash and the seeds.
- Results go under `runs/<date>_<name>/` as `config.yaml`, `metrics.json` and `raw.csv` (per trial).
- The scene generator is fixed by seed. Results that involve learning are reported over at least 5 seeds.
- pytest checks: HSV detection on fixed images, simulation determinism, pose error within threshold on fixed scenes, Track B controller sanity checks.
- On a Mac, `panda_core` must run entirely without ROS. ROS2 is used only inside Docker for the integration demo.

## Phase 0 — audit (2–3 days)

No code changes; the only output is `docs/AUDIT.md`. Branch: `audit/phase0`.

- [ ] Run the existing demo in Docker and record baseline success and duration
- [ ] Map the topics, messages and TF structure, including camera name, fovy and resolution
- [ ] Check the `servo_node` state machine's transition conditions, how success is judged, and whether IK is used
- [ ] Check the STL's units, origin, watertightness, symmetry and size (diagonal length), and record the object's mass and contact parameters in the scene
- [ ] Check that depth rendering and GT pose extraction (body xpos/xquat) work
- [ ] Measure actuator and gripper types, timestep, and simulation speed on a Mac (real-time factor)
- [ ] Check whether the existing tests, `legacy/` and `docs/` actually exist
- [ ] Check whether the Adaptive Impedance coursework files were received (the list is in Track B)
- [ ] List where this plan and the code disagree

## Track A — CV & Manipulation

A1–A4 are the job-application MVP. The key deliverable is one table comparing the HSV pixel servo and the 6D pose grasp on the same seeded scenes.

1. **A1 RGB-D and GT**: `panda_core.sim` returns RGB, depth, intrinsics, camera extrinsics and the object's GT pose.
   - Done when: positions back-projected from depth for a known object match GT. The tolerance is set after Phase 0.
2. **A2 Model-based 6D pose**: the pipeline is HSV mask → object point cloud → voxel downsample → FPFH + RANSAC → point-to-plane ICP. A surface-sample point cloud is built from the STL.
   - Confidence comes from ICP fitness and inlier RMSE. Below the threshold, `valid=false`.
   - Symmetric objects are evaluated with ADD-S, and ambiguous axes are stated in the report.
   - GT is used only for evaluation, never as pipeline input.
   - If it fails, consider these alternatives in order: ICP from several initial poses, a table-plane constraint, render-and-compare with the MuJoCo renderer.
3. **A3 Evaluation harness**: condition axes are orientation (ranges seen and unseen in training), depth noise level, occlusion ratio and camera distance.
   - Metrics: translation (mm), rotation (deg), ADD/ADD-S, success rate (ADD-S < 10% of the object diameter), latency on the M2
4. **A4 Pose-based grasp**: define the grasp in the object frame. The sequence is pre-grasp → approach → grasp → lift → transport → place. Reuse the existing state-machine structure.
   - Estimate the pose once more just before the grasp to correct it. Detect failure from gripper width and object height after lift, and retry once after re-estimating.
   - Compare with the HSV servo on the same seeded scenes. Metrics: pick-and-place success rate, grasp success rate, placement error, duration, number of collisions, recovery success rate.
   - IK is needed to turn Cartesian targets into joint targets. Whether the existing code has IK is checked in Phase 0.
5. **A5 Synthetic data**: domain randomization covers lighting, camera pose, object pose, textures, backgrounds, distractors, occlusion and RGB/depth noise. Outputs are RGB, depth, mask, bbox, 6D pose and intrinsics/extrinsics.
   - Leakage prevention: split by scene seed. The test set keeps textures and backgrounds not used in training.
6. **A6 Learned segmentation**: train a lightweight model of the yolov8n-seg class on the M2's MPS. Compare mask IoU against HSV, and evaluate how the difference propagates to pose and grasp metrics.
   - Deliberately include conditions where HSV fails (same-colour distractors, lighting changes).
   - Ultralytics is AGPL-licensed, so check whether it can be used in a public repository.

## Track B — Interaction-Based Physical Property Estimation

Build and validate the torque model first, then take one quantity, mass estimation, through the whole pipeline (probe → estimator → ablation → control). Friction and compliance come after.

> **Order changed on 2026-12-25 (user decision).** Mass and friction are first estimated from contact with the existing position-servo arm, before the torque model. The order is: mass from joint torques, then creep without noslip, then a touch-sensor grid. Criteria are in [`docs/track-b/B1.md`](track-b/B1.md). The torque model, the F/T sensor and the push/press probes below come later.

1. **B1 Torque-controlled Panda**: copy `panda.xml` to `panda_torque.xml` and change actuator1–7 to `motor` (ctrl = torque). The gripper stays as is, and the original model is not modified.
   - Implement a task-space impedance (OSC) controller with gravity and Coriolis compensation (`qfrc_bias`) in `panda_core.control`.
   - Done when: it holds its posture under gravity, its step response is stable, and it does not diverge in contact. The next step starts only after this passes.
2. **B2 Sensors**: add a force/torque sensor at a site between link7 and the hand. Joint torques are read from actuator forces, and contact forces are computed with `mj_contactForce` for gripper–object pairs.
   - F/T values include the hand's weight, so bias compensation is needed.
3. **B3 Object variants**: same mesh, same visual material, only the mass changes. Friction and solref/solimp change later.
   - Parameter ranges are split in advance into train, held-out interpolation and extrapolation.
   - MuJoCo contact parameters are not interpreted as physical quantities such as real material stiffness.
4. **B4 Scripted probes**: lift (grasp, raise slightly and hold), push (push across the plane at constant speed), press (vertical press with a force cap). Every probe has force and speed caps. Results are saved as an `InteractionTrace` dataset with the hidden parameter labels.
5. **B5 Estimator ladder**: (1) analytic baseline: F\_z / g − hand mass in a quasi-static lift; (2) hand-made features + MLP; (3) temporal encoder (1D CNN or GRU). Outputs are a mean and an uncertainty (Gaussian NLL head or ensemble), and calibration is checked.
   - In a clean static lift, the analytic method alone nearly solves mass. The value of learned models has to show under noise, short or dynamic probes, mass and friction unknown together, and partial information. If there is no difference from analytic, that is reported as is.
   - Ablation: vision-only, proprio-only, proprio + F/T, + history length, oracle (true parameters) upper bound. Vision-only must be at chance. Anything higher means visual cues are leaking, so it serves as a leakage check.
   - Evaluation: in-distribution, held-out interpolation, extrapolation. At least 5 seeds, reported as mean ± standard deviation with confidence intervals.
6. **B6 Adaptive control**: set grip force and impedance gains from the estimates, clipped to physically plausible ranges.
   - Compare fixed impedance, the coursework's adaptive impedance and estimate-based control.
   - Metrics: slip, peak force, tracking error, success rate, disturbance recovery, stability

### Files needed from the coursework

- the full source of the adaptive impedance control law implementation
- the robot and simulation models and environment setup used (MATLAB or Python, which simulator)
- the report or notes with the adaptation-law derivation and stability argument
- gain and parameter configuration files, and test and plotting scripts
- a short note: degrees of freedom, control rate, whether torque control was assumed
- confirmation that reusing personal coursework is allowed (usually fine for one's own work, but check)

## Track C — RL-Based Active Physical Exploration

RL is adopted only if it beats the strongest heuristic. If it does not, "a heuristic is enough" is reported as the result. It can start only once the Track B5 estimator produces calibrated uncertainty.

### Problem definition

- Episode: one object with hidden physical parameters and a budget of K probes
- State: the estimator's mean and std, the number of probes used so far, cumulative interaction cost. The true parameters are not included
- Action: push, lift, press, stop (later, parametric variants such as probe strength or direction). On stop, manipulation runs with a controller set from the estimates
- Reward: manipulation success − estimation error at stop − λ · interaction cost (number of probes, duration, peak force)

### Baselines

| Method | Description |
| --- | --- |
| Random | random probes, stop at a random time |
| Fixed sequence | run every probe once |
| Best fixed sequence | the best fixed order found by offline search |
| Uncertainty heuristic | greedily pick the probe that most reduces the predicted std, stop when std falls below a threshold |
| PPO | discrete actions, small MLP, trained on CPU |
| Oracle | a controller that knows the true parameters (upper bound) |

### Design cautions

- If each probe independently reveals one parameter, the greedy heuristic is nearly optimal. RL only has room when a probe's information depends on hidden state, for example when push gives friction information only if the object moves, or a heavy object slips during lift. Such task variants may be chosen, but the reason is stated in the report.
- For speed, training can use a surrogate environment that samples probe outcomes from the traces collected in B4. But the final evaluation must be in physics simulation, and held-out parameters must not leak into the surrogate's data.
- Go/no-go criteria are fixed before the experiment: on held-out parameters, over at least 5 seeds, it must beat the strongest heuristic by a margin set in advance.
- Residual RL is an optional extension after this verdict.

## ARM Challenge–style self benchmark (added 2026-12-28)

The user asked (2026-12-27) to extend the work toward a task like RoboCup ARM Challenge 2026 (MathWorks; arm.robocup.org): recycling objects on a table, sorted into two bins.

- **Our own benchmark.** Objects, scene and scoring are our own. Nothing is copied from the challenge, and results are reported as an "ARM Challenge–style self benchmark", not as competition results.
- **Steps.** Each step gets its own branch and a criteria doc in `docs/arm/`:
  1. two bins + one can, GT pose
  2. add objects one at a time: can → bottle → cube → marker
  3. layout conditions
  4. perception from RGB + depth only
  5. B1 mass and friction adaptation, including torque-based weighing
- **Relation to the tracks.** It reuses Track A's grasp pipeline and Track B's estimates. It does not replace Track C.

## Integration

The final demo runs in this order: Track A pose → approach → probe selection by the Track C policy (or heuristic) → Track B estimation → grip force and impedance adjustment → pick-and-place. The same demo is run with `pose_source=gt` and with `perception`, and the performance difference is reported.

## Compute

| Task | Mac M2 Pro 16GB | KCL HPC |
| --- | --- | --- |
| MuJoCo simulation, data generation, ICP pose | yes (CPU) | not needed |
| lightweight segmentation training | yes (MPS, small scale) | only for large models or sweeps |
| temporal estimator training | yes | not needed |
| PPO (low-dimensional state, discrete actions) | yes | only to run seeds in parallel |
| FoundationPose (optional) | no (needs CUDA) | needed |
| ONNX latency (optional) | — | measured on a Jetson AGX Xavier |

The torque model may need a smaller timestep, which slows the simulation. After measuring speed in Phase 0, this table is revised if needed. The whole MVP must be reproducible on a Mac without HPC access.

## Schedule and gates

Durations are estimates assuming near full-time work. No step moves on before passing its gate.

*Diagram: when the Track A MVP passes G1, applications start; B and C follow in order (roadmap · 7 steps, 3 gates, not to scale)*

The whole is roughly 3–4 months of work. Steps after G1 run in parallel with applications.

## MVP and final goals

| Area | MVP | Final goal |
| --- | --- | --- |
| Jobs (Track A) | A1–A4, comparison table against HSV, GIF | A5–A6, the downstream effect of learned segmentation |
| PhD (Track B) | mass estimation, ablation, oracle, held-out evaluation | friction and compliance, B6 adaptive control |
| Robot Learning (Track C) | heuristic comparison and go/no-go result (a negative result is a result) | parametric actions, residual RL |

## Risks

| Risk | Response |
| --- | --- |
| FPFH fails on close-range partial views | multi-start ICP, plane constraint, render-and-compare |
| STL symmetry makes the pose ambiguous | evaluate with ADD-S and state the ambiguous axis |
| torque control is unstable | do not move on before passing the B1 completion criteria |
| mass estimation is too easy analytically | show value under noise, dynamic probes and combined unknowns |
| RL does not beat the heuristic | report it as a valid result |
| ROS2 is hard to use on a Mac | use ROS2 only in the Docker integration demo |
| scope keeps growing | no next track without a gate |

## CLI operating rules

1. Each stage gets its own branch (`audit/phase0`, `track-a/a1-rgbd` and so on).
2. Each stage first writes its completion criteria and tests in `docs/`, and is implemented only after approval.
3. All of `mujoco_menagerie/`, including the original `panda.xml` and `mjx_*.xml`, the existing nodes and `demo.launch.py` are not modified before the integration stage (widened 2026-12-16). Regression tests must always pass.
4. Numbers in the README come only from `runs/` results with a saved config, and link that run directory.
5. Failures and limits are recorded. Nothing unverified is claimed as a result.
6. Each added dependency gets a one-line reason.
