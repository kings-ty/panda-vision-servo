# Phase 0 — Repository & Feasibility Audit

- Date: 2026-12-16
- Scope: this repository (`kings-ty/panda-vision-servo`, `main` = `ffef409`) + `~/Documents/taeyeonglee*/` (Robot Dynamics coursework, outside the repository)
- Measurements were taken in the local working copy (`~/k25032974_sensing/mujoco_ros2_ws`) before moving to this repository. The node Python sources, `params.yaml`, the four model XMLs and the STL were checked to be **byte-identical** to this repository (only a launch-argument description string and the README differ), so the results hold as they are.
- Principle: **no code changes.** The numbers below were measured by running the existing code unchanged in a separate scratch venv (MuJoCo 3.3.6, arm64 Python 3.12). Small samples are marked "observation" and must not be used as benchmarks.
- Reference plan: [`docs/PLAN.md`](PLAN.md) (development plan v2, Tracks A/B/C). §0 answers the plan v2 Phase 0 checklist, and §1 onward is supporting material. The Phase numbers (1–8) in §6–§14 follow plan v1; v2 reorganised them into Tracks A/B/C. Priorities and schedule follow v2.

---

## 0. Plan v2 Phase 0 checklist

### 0.1 Running the existing demo in Docker — baseline success and duration

Environment: `ros:humble-ros-base` (arm64), `mujoco==3.3.6`, `MUJOCO_GL=egl` (Mesa software rendering), `ros2 launch panda_vision_servo demo.launch.py headless:=true`. A recording subscriber logs `servo/state` transitions and `sim/object_pose` (GT). The repository code was not modified. The commands used are in §0.10.

Results (default scene, object initial position (0.70, 0, 0.03), yaw 0, n = 3, 2026-12-16, same code as commit `ffef409`):

| run | final state | GRASP entry (sim s) | DONE (sim s) | wall time (s) | peak object z during lift (m) | final object position (m) | final tilt (°) | final yaw (°) |
|---|---|---|---|---|---|---|---|---|
| 1 | DONE | 3.68 | 14.68 | 271 | 0.515 | (0.778, −0.282, −0.0026) | 3.6 | −15.4 |
| 2 | DONE | 3.64 | 14.64 | 264 | 0.519 | (0.779, −0.283, −0.0026) | 3.6 | −15.8 |
| 3 | DONE | 3.66 | 14.66 | 307 | 0.517 | (0.778, −0.283, −0.0026) | 3.6 | −15.7 |

- **3/3 succeed on the default scene.** The object was lifted more than 0.5 m and still stands after placing. The 3.6° tilt equals the initial tilt after settling (the convex hull's bottom is not perfectly flat).
- Duration: **sim time 14.6–14.7 s**. Wall time is 264–307 s. Software EGL rendering in Docker runs in the same single-threaded executor as the 30 Hz camera timer, so it is about 18–20× slower than real time. This wall time is a property of the Docker environment, not the algorithm's duration.
- **Determinism**: not bit-identical. The GRASP entry time varies between 3.64 and 3.69 s, and the final position differs by about 1 mm and yaw by about 0.4°, because of wall-clock timers and inter-node message timing. The outcome (success/failure) was the same in all 3 runs.
- This result is for the single default initial pose. For other initial poses there is only the headless replay in §2.2 (observation).

### 0.2 Topics, messages, TF, camera

- Topics and messages: see the table in §1. All are standard messages; no custom msg.
- **TF: none.** There is no `robot_state_publisher`, URDF or `tf2` broadcaster. The image's `frame_id='hand_cam'` is a frame that does not exist in any TF tree.
- `CameraInfo`, a depth topic, `/clock`: none.
- Camera: named `hand_cam`, fixed to the `hand` body (pos `0 0 0.04`, looking along hand +z). The XML fovy is 75°, but `sim_node` overrides it with the parameter `camera_fovy` (default 60°). 640×480 `rgb8`, 30 Hz wall-clock timer, stamps in sim time.
- The MuJoCo camera frame looks along −z with +y up. The ROS optical frame has +z forward and +y down. The conversion between them is `R = diag(1, −1, −1)`.

### 0.3 `servo_node` state machine

| State | Transition condition | Next |
|---|---|---|
| PRE_GRASP | 3 s cosine interpolation done | SCAN |
| SCAN | `width > 0` in an image stamped after entering SCAN | SERVO |
| SCAN | not found after descending to the LOWER pose over 5 s | FAILED |
| SERVO | `width ≥ 120 px` and `abs(err_x) < 20` and `abs(err_y) < 5` | GRASP |
| SERVO | detection lost while the last width > 100 px ("it is under the hand") | GRASP |
| SERVO | 4 s timeout: if the last width > 100 | GRASP, otherwise FAILED |
| GRASP → LIFT → MOVE → PLACE → RELEASE → RETREAT | fixed-time interpolation (1, 2, 3, 2, 1, 2 s) | DONE |

- Control law: J1 += k₁·err_x·dt, J2 += k₂·err_y·dt, J6 += k₆·err_y·dt (pixel → joint velocity, proportional). **J7 (yaw) is fixed.**
- **IK: none.** Every waypoint is a joint-space constant (`PRE_GRASP`, `LOWER`, `LIFT`, `SIDE`, `PLACE`, `RETREAT`).
- **Success judgement: none.** `DONE` only means "the sequence was played to the end". Grasp success is not checked (§2.2).

### 0.4 The STL and the object in the scene

| Item | Value |
|---|---|
| Units | m (bounds 0.227 × 0.052 × 0.150) |
| Origin | bottom face centre: bounds min z = 0, x·y bbox centre = (0, 0). The centre of mass is not at the origin (mesh centroid ≈ (−8.5, 3.4, 67.7) mm) |
| Watertight | no |
| Faces / verts | 141,291 / 71,988 |
| Size | 227 × 52 × 150 mm, bbox diagonal 277 mm, **diameter (max vertex distance, on the convex hull) 253.4 mm** |
| Symmetry | the shape is nearly a cuboid. It renders in plain red (`rgba 1 0 0 1`), so it is a cuboid visually too. Standing, a **180° turn about z** is ambiguous; in free poses, the cuboid's D2 symmetry (three 180° rotations) is ambiguous. COLMAP surface noise makes the symmetry inexact |
| Mass / inertia | `mass 0.1`, `inertial pos 0 0 0.06`, `diaginertia 0.00005 0.0001 0.0001` (set by hand; the trimesh values are not used) |
| Contact | `condim 3`, `friction 1 0.03 0.003`, `solref 0.01 1`, `contype 2 conaffinity 1`. The collision shape is the mesh's convex hull |
| Initial pose | (0.70, 0, 0.03) in keyframe `home`. After settling, body z = −2.6 mm (slightly through the floor) |

### 0.5 Depth rendering and GT pose

- `mujoco.Renderer` depth and segmentation rendering work (§2.3).
- Depth of object pixels compared with `mj_ray`: median error 0.0 mm, p95 0.2 mm.
- GT pose: readable from `data.body('box').xpos / xquat`. `sim_node` already publishes it as `sim/object_pose`.

### 0.6 Actuators, gripper, timestep, speed

| Item | The model actually loaded (`mjx_single_cube` → `mjx_scene` → `mjx_panda.xml`) |
|---|---|
| arm actuators 1–7 | `<position>`, kp = 1000 / 1000 / 750 / 750 / 300 / 300 / 300, kv = 20 / 20 / 4 / 4 / 2 / 2 / 2, forcerange ±100 (J1–4) / ±12 (J5–7) |
| gripper | `<general>` on `finger_joint1`, ctrl 0–0.04 m, gainprm 350, biasprm `0 −350 −10`, forcerange ±200. `finger_joint2` is coupled by an equality |
| timestep | 5 ms, `implicitfast`, iterations 5, ls_iterations 8 (MJX settings) |
| sim_node rate | 2 `mj_step`s every 10 ms, camera at 30 Hz |
| speed (M2 Pro, no rendering) | 5 ms: ~80,500 steps/s (**RTF ~400×**), 2 ms: ~82,000 (RTF ~164×), 1 ms: ~83,000 (RTF ~83×). Measured with the object resting on the floor in contact |
| rendering (M2 Pro) | 640×480 RGB ~40 fps |

The first measurement in §2.3 (9,200 steps/s) did not reproduce in three repeats under the same conditions (~80,000 each time). The first measurement is assumed to have had other load and is discarded. In conclusion, **even with the torque model's timestep reduced to 1 ms, physics runs ~80× real time**, and rendering is the bottleneck.

### 0.7 Existing tests, `legacy/`, `docs/`

- `src/panda_vision_servo/test/test_detection.py`: 4 tests (no detection, ignores other colours, centred, error sign). `pytest` on a Mac: 4 passed.
- `legacy/`: `panda_cube_demo_with_graspnet.py` and `panda_ros2_simple/` (`demo_node.py`, `mujoco_node.py`, `run_demo.py`, one copy of the same demo). They contain `/home/ty` absolute paths and do not run as they are.
- `docs/`: report PDF, demo videos (mp4, webm), GIF, hand camera image, report preview.

### 0.8 Coursework files

Received. Location: `~/Documents/taeyeonglee/` (`taeyeonglee 2`–`6` are copies with the same md5). Put in `docs/reference/robot_dynamics_coursework/` on the `chore/lfs-assets` branch. Compared with the Track B list in plan v2:

| Plan requirement | Present? | Content |
|---|---|---|
| control law implementation source | yes | `Coursework_student.py` (491 lines) |
| robot / simulation model, environment | yes | `simulator_setup.py`: **Drake**, Python, a 2-link planar elastic-joint arm + a wall with spring and friction |
| adaptation-law derivation and stability argument | **not applicable** | there is a report (`dynamics_report.pdf`, 13 pages). But the "adaptive" part implemented is **gain scheduling** on time and contact state; there is no parameter-adaptation law or stability proof for one |
| gains, parameters, plotting scripts | yes | gains are constants in the source, `plotting.py` |
| DOF / control rate / torque assumption | yes | 2 DOF, `dt = 0.001` s, torque control (±200 N·m clip) |
| permission to reuse | confirmed | own work. On 2026-12-16 the user confirmed it may be included in the public repository |

### 0.9 Where plan v2 and the code disagree

1. **The actuator file differs.** The plan says "actuator1–7 in `panda.xml` are `general` + `gainprm`/`biasprm`". That is true of `panda.xml` (gainprm 4500…2000). But **the model `sim_node` loads is `mjx_panda.xml`**, where they are `<position>` actuators (kp 1000…300). The gripper also differs (`panda.xml`: tendon `split`, ctrl 0–255 / `mjx_panda.xml`: `finger_joint1`, ctrl 0–0.04 m). Either way it is a position servo, so the conclusion is the same.
   → **B1 must copy `mjx_panda.xml` to make `mjx_panda_torque.xml`,** because `hand_cam` and the finger collision groups (`contype 1 conaffinity 2`) exist only in this file. Operating rule 3's "do not modify the original `panda.xml`" must also be widened to include `mjx_panda.xml`, `mjx_scene.xml` and `mjx_single_cube.xml`.
2. **Which file to check for sensors**: the plan names `scene.xml`, but the load chain uses `mjx_scene.xml`. Neither has sensors.
3. **There is no IK.** A4 must include an IK implementation (Jacobian-based damped least squares).
4. **There is no success judgement.** A GT-based evaluator is needed before the A4 comparison: grasp success from the object's z rising during lift, place success from position error to the target and whether it is upright.
5. **A3's success criterion is too loose for grasping.** ADD-S < 10% of the diameter is 25.3 mm. The gripper opens to 80 mm and the object is 52 mm thick, so the grasp margin is 14 mm per side. An ADD-S of 25 mm easily includes grasp failures. → Keep the 10% criterion for comparison with the literature, and also report **a grasp criterion (e.g. position error along the 52 mm axis ≤ 10 mm, yaw (mod 180°) error ≤ 10°)**.
6. **A3 "ranges seen and unseen in training"**: A2 is a method without training. It should be defined as "orientation ranges used and not used for tuning (thresholds, voxel size)".
7. **A `demo.launch.py` regression test cannot be bit-deterministic.** Because of wall-clock timers and inter-node communication, transition times and final poses vary slightly between runs (§0.1: GRASP time ±25 ms, final position ~1 mm). One episode takes 4–5 minutes in Docker. → The regression should use conditions with tolerances (reaches DONE, lift height > 0.3 m, final position within 1 cm of the reference, upright), and deterministic regression goes through `panda_core`'s headless path.
8. **There is no TF.** A1's completion criteria include camera extrinsics, so `panda_core.sim` computes extrinsics directly from MuJoCo. ROS TF is added in the integration stage's `pose_node`.
9. **B6's "the coursework's adaptive impedance" baseline does not exist** (§0.8). Either rename the baseline to "contact-state gain scheduling (coursework style)" or define a new variable-impedance law based on contact-force error.
10. **B5 analytic baseline**: with the F/T site between link7 and the hand, the measurement includes the hand and fingers (0.76 kg). As planned, the hand mass must be subtracted, and it must be checked that the object is held up by finger–object contact alone (if floor contact remains, the analytic estimate is wrong).
11. **Compute table**: physics runs at RTF ~80× even at 1 ms, so the worry that "a smaller timestep slows it down" is not realistic. Instead, RGB-D rendering (~40 fps on a Mac, much slower with software rendering in Docker) is the bottleneck for data generation and the ROS demo.
12. **License**: there is no `LICENSE` at the repository root. The repository license must be chosen before deciding whether to use Ultralytics (AGPL-3.0) in A6. The vendored Menagerie Panda model is Apache-2.0 (`mujoco_menagerie/franka_emika_panda/LICENSE`).
13. **COLMAP input photos**: some of the 35 show a third party (part of a body) and a monitor screen. There is no EXIF or GPS. Whether to publish them in the public repository is on hold. Without these photos, the STL's creation cannot be reproduced from the repository alone.

### 0.10 Reproduction commands

Docker baseline (from the repository root; the recording script `record.py` is outside the repository):

```bash
docker run --rm -v "$PWD":/repo:ro -v <dir with run.sh, record.py>:/rec:ro ros:humble-ros-base bash /rec/run.sh
# run.sh: apt install libegl1 libegl-mesa0 libgl1 libgles2; pip install mujoco==3.3.6 "numpy<2" opencv-python-headless
#         colcon build; MUJOCO_GL=egl ros2 launch panda_vision_servo demo.launch.py headless:=true workspace:=/ws
#         + record.py: logs servo/state transitions and sim/object_pose, exits on DONE/FAILED or at 600 s
```

These two scripts should go into the repository properly as `docker/` in the Track A integration stage (Phase 0 forbids code changes, so they are not added now).

## 1. Features currently implemented and the actual code structure

```
panda-vision-servo/
├── README.md, .gitignore           (excludes *.ply, *.pt, resized_images)
├── docs/                           report PDF, demo video/GIF, hand camera image, this document
├── src/panda_vision_servo/         ★ the ROS2 package that actually works (ament_python)
│   ├── sim_node.py                 MuJoCo step (10 ms), RGB 30 Hz publish, joint_states, GT object pose
│   ├── vision_node.py              HSV red detection → target/error (PointStamped: x,y = px error, z = bbox width)
│   ├── servo_node.py               state machine (below)
│   ├── detection.py                ROS-free HSV detection
│   ├── config/params.yaml, launch/demo.launch.py
│   └── test/test_detection.py      4 tests → 4 passed locally
├── mujoco_menagerie/franka_emika_panda/   only this model vendored from Menagerie (+ hand_cam, collision groups, extra scenes)
├── object_h150mm_rot_x.stl         output of COLMAP → align_object (the sim object)
├── reconstruction/                 COLMAP pipeline (run_pipeline.py, run_pipeline_ver3.py, enhanced_sfm/, align_object.py)
└── legacy/                         early standalone demos, panda_ros2_simple (/home/ty hard-coded, for reference)
```

**Not in the repository**: `final_mesh.ply` (gitignored `*.ply`), the COLMAP input photos (`resized_images/` excluded). So the STL's creation cannot be reproduced from the repository alone → decide whether to add the input photos via LFS or an external link, and `final_mesh.ply` via LFS (it has vertex colours, so it could also serve the Phase 3 texture experiments).

### ROS2 topic structure (`panda_vision_servo`)

| Topic | Type | Pub → Sub | Notes |
|---|---|---|---|
| `camera/image_raw` | sensor_msgs/Image rgb8 640×480 | sim → vision | frame_id `hand_cam` |
| `target/error` | geometry_msgs/PointStamped | vision → servo | z=0 means not detected |
| `target/debug_image` | Image | vision | only when subscribed |
| `joint_states` | JointState (7 arm + finger_joint1) | sim → servo | sim time stamp |
| `joint_commands` | Float64MultiArray (8) | servo → sim | **joint angle targets** → `data.ctrl` |
| `servo/state` | String | servo | |
| `sim/object_pose` | PoseStamped (world) | sim | GT, not used by the controller (good) |

**Missing:** TF (no robot_state_publisher, URDF or camera optical frame at all), `CameraInfo`, depth, `/clock`. All messages are standard types; no custom msg.

### Grasp state machine (`servo_node.py`)

`PRE_GRASP → SCAN → SERVO → GRASP → LIFT → MOVE → PLACE → RELEASE → RETREAT → DONE` (+ `FAILED`)

- SERVO: J1 ← x error, J2·J6 ← y error (pixel-based proportional control in joint space). **No J7 (yaw) control.**
- Later steps are cosine interpolations between fixed joint waypoints (open loop).
- Success condition: **none.** `DONE` means "the sequence was played to the end".

### MuJoCo model

- Based on `mjx_scene.xml`: timestep 5 ms, implicitfast, iterations 5 (MJX settings).
- Actuators: 7 arm = `<position>` (kp 1000/1000/750/750/300/300/300), gripper = `<general>` (gainprm/biasprm). **All position servos → no torque control.**
- **0 sensors** (`nsensordata = 0`).
- Camera: one, `hand_cam` (hand body, pos 0 0 0.04, along hand +z, XML fovy 75, overridden to 60 by sim_node). The fingers block both sides of the view (checked by rendering).
- Object: freejoint, mass 0.1 kg set by hand, inertia set by hand (trimesh values not used), friction 1, `solref 0.01 1`.
- The mesh path in `mjx_single_cube.xml` is still an absolute `/home/ty/...` path. `sim_node` works around it with MjSpec, but other tools that open the XML directly (e.g. `python -m mujoco.viewer`) break. The same goes for `legacy/` (reference only, not to be fixed).

### What the "GraspNet" feature really is (portfolio caution)

There is **no** GraspNet in `legacy/panda_cube_demo_with_graspnet.py`. (The repository README already says so. The wording in `docs/SensingAndPerception.pdf` and the legacy README still needs checking and correcting.)
- `create_synthetic_depth()`: reads the GT object position and draws a fixed-size rectangle of depth in the centre of the image.
- `compute_enhanced_grasps()`: five top-down grasps at 0/45/90/135/180° above the point-cloud mean, with hard-coded quality.
- The portfolio does not call this step "GraspNet". If needed, rename it `heuristic_grasp_viz`.

## 2. Measurements (scratch venv, existing code unchanged)

### 2.1 Object / mesh

| Item | Value |
|---|---|
| STL size (x, y, z) | **227 × 52 × 150 mm** (box-shaped; a cereal box by name) |
| Faces / verts | 141,291 / 71,988 |
| Watertight | **no** → volume and exact inertia cannot be computed |
| MuJoCo collision | uses the mesh's convex hull |
| Scale basis | the COLMAP result is not metric; `--height 0.15` is an **assumed value**, not a measured dimension |
| Height after settling | body origin z = −2.6 mm (slightly through the floor) |

Implications:
- The Panda gripper opens to 80 mm at most → **only the 52 mm face can be grasped.** Grasping a rotated object requires J7 yaw alignment.
- A uniformly coloured cuboid standing upright has **180° yaw symmetry** → ADD-S and a symmetry-aware rotation error are required.
- The mesh rendered in sim and the reference mesh for pose estimation are **the same file**. Pose accuracy in sim is an optimistic number with zero model mismatch. → The evaluation needs an ablation with a separate decimated/noisy reference.

### 2.2 Headless reproduction of the baseline state machine (n=8, observation)

The `servo_node` logic was reproduced without ROS, with its constants, timing and `detect_red` unchanged.

> **Caution (added after §0.1):** this replay gives different results from the ROS run. At the default pose (0, 0, 0) the replay knocked the object over after placing it, while the real ROS nodes in Docker placed it standing 3/3. The replay models camera frame arrival (30 Hz wall clock vs sim time) differently, so the servo trajectory differs. The table below therefore shows only the tendency "weak to rotation and offsets, and blind to grasp failure". The quantitative baseline is measured again in A3/A4 with `panda_core` on the same seeded scenes.

| Initial offset (dx, dy, yaw) | state machine result | actually lifted? (z at end of MOVE) | final |
|---|---|---|---|
| (0, 0, 0) | DONE | yes (0.50 m) | **falls over sideways** after placing (z=0.026 = thickness/2) |
| (0, 0, 0.5 rad) | FAILED | — | pushed away |
| (0, 0, 1.57) | FAILED | — | |
| (+3 cm, 0, 0) | DONE | yes | standing |
| (−3 cm, 0, 0) | DONE | yes | tilted |
| (0, +3 cm, 0) | **DONE** | **no** (0.025) | does not know the grasp failed |
| (0, −5 cm, 0) | **DONE** | **no** | does not know the grasp failed |
| (0, +8 cm, 0) | FAILED | — | |

- Of 8, 3 actually lifted and 1 was placed upright. Even a small yaw offset fails.
- The **"DONE ≠ success"** problem is a precondition for the Phase 2 comparison. Evaluation metrics must be computed separately from GT (grasp success = object z rising during lift; place success = target position error + whether upright).

### 2.3 Rendering / physics speed (M2 Pro, single core)

| Item | Value |
|---|---|
| model compile | 0.62 s |
| physics | **~80,000 steps/s** (real-time factor ~400× at 5 ms steps, ~80× at 1 ms). The first measurement of 9,200 steps/s did not reproduce and is discarded (§0.6) |
| RGB render 640×480 | **~40 fps** (offscreen, macOS) |
| depth accuracy (object pixels, vs mj_ray) | median 0.0 mm, p95 0.2 mm (edge outliers up to 50 mm) |
| segmentation render | works (per geom id) |

macOS prints an `ARB_clip_control unavailable` warning, but at 0.26 m there is no real problem with depth accuracy.

### 2.4 Local environment

- The system `python3` is an x86_64 build → **cannot import MuJoCo.** The conda envs `robot` and `ros2_env` (arm64) have no mujoco/rclpy/torch installed.
- No ROS2 on the Mac. COLMAP is installed via Homebrew.
- The Open3D 0.19+ arm64 wheel needs `brew install libusb` (import failure confirmed).

## 3. Reusable modules

| Module | Reuse | Notes |
|---|---|---|
| `detection.py` (HSV) | as is | Phase 1 mask input, Phase 3 baseline |
| `servo_node` state machine | extract the logic | `panda_core/control/statemachine.py` after separating the ROS dependency |
| `sim_node` MjSpec path patch | as is | generalise into a model loader |
| `mjx_single_cube.xml`, `mjx_panda.xml` | base | add sensors; torque variant as a separate file |
| `object_h150mm_rot_x.stl` | as is | + a decimated version (for the pose reference) |
| `align_object.py` | as is | the coordinate-frame definition needs documenting |
| `final_mesh.ply` vertex colours | usable | useful for Phase 3 experiments that make HSV harder with a textured object |
| `reconstruction/enhanced_sfm` | portfolio description only | not needed in the pipeline |
| `legacy/` | keep only | not developed further |
| Robot Dynamics coursework | **concepts only** | see §8 |

## 4. Parts of the existing code to change (Phase 0 refactoring scope)

1. ~~version control, vendoring menagerie, separating legacy~~ → solved in this repository. Remaining: record the vendored Menagerie's upstream commit in the README; whether large binaries (STL 7 MB, docs videos) go to LFS.
2. **Paths**: the `/home/ty` absolute path in `mjx_single_cube.xml` → a path relative to the XML (`../../object_h150mm_rot_x.stl`).
3. **Extract a ROS-free core** (§11 architecture below).
4. **Add sensors**: `force`/`torque` sensors at the hand site (wrist F/T), `touch` sensors on the finger pads, contact forces via `mj_contactForce`. Joint torques from `qfrc_actuator`.
5. **Torque model variant**: `mjx_panda_torque.xml` — `<motor>` actuators (forcerange 87/87/87/87/12/12/12 Nm). Gravity and Coriolis compensation directly via `qfrc_bias`. The existing position model stays as the baseline.
6. **Success judgement**: a GT-based evaluator (separate from the state machine's `DONE`).
7. **ROS2 additions** (for the Docker integration demo): `CameraInfo`, depth `32FC1`, TF (`world → panda_link0 → … → hand → hand_cam → hand_cam_optical`). The MuJoCo camera looks along −z with +y up; the ROS optical frame has +z forward and +y down → the fixed transform `R = diag(1, −1, −1)`.
8. Object inertia: use a box approximation or values computed after making the mesh watertight, instead of hand-set values, and an initial z that does not go through the floor.
9. Correct the README / report wording ("GraspNet" etc.).

## 5. New modules and dependencies needed

| Use | Package | Local (M2) |
|---|---|---|
| sim | mujoco 3.3.x | ✅ (arm64 Python required) |
| point-cloud registration | open3d (+ `brew install libusb`) | ✅ |
| meshes | trimesh | ✅ |
| evaluation | scipy, numpy, pandas | ✅ |
| config/seed | hydra-core or plain YAML + dataclass | ✅ |
| env | gymnasium | ✅ |
| segmentation | ultralytics (yolov8n-seg), torch MPS | ✅ (training estimated at a few hours) |
| estimator | torch (1D-CNN / GRU / TCN) | ✅ |
| (optional) RL | stable-baselines3 SAC | ✅ |
| (optional) FoundationPose | CUDA, nvdiffrast | ❌ → HPC only |
| (optional) massively parallel MJX | jax[cuda] | ❌ → HPC only |
| deployment | ROS2 Humble in Docker (arm64 Linux image) | Docker only |
| deployment | onnx, onnxruntime | ✅ / Jetson recorded only when measured |

## 6. Feasibility per phase

| Phase | Verdict | Basis / main risks |
|---|---|---|
| 0 | ✅ | includes the refactoring above + the actuator and sensor audit |
| 1 | ✅ core | depth is accurate and GT extraction easy. **Risk: FPFH is weak on this object** — the cuboid's planes have nearly identical FPFH descriptors, and the close top-down wrist-camera view sees only the top face. **Recommended init: support-plane (table) prior + mask min-area-rect/PCA + depth → (x, y, yaw) → ICP**, with FPFH+RANSAC as a comparison baseline. Fallback: PPF (Drost) or render-and-compare. Symmetry via ADD-S + yaw mod 180°. |
| 2 | ✅ core | needs IK (none today): MuJoCo Jacobian-based damped least squares is enough. HSV servo vs pose grasp is the portfolio highlight. For a fair comparison, use the same initial pose distribution, seeds and GT evaluator. |
| 3 | ✅ | segmentation rendering can generate masks/bboxes/poses automatically. **Caution: HSV is already perfect on a red object over a blue floor,** so learned segmentation only shows value under texture (PLY vertex colours), red distractors and lighting changes. Leakage prevention: split by scene seed + keep object pose/background combinations separate per split. |
| 4 | ✂️ reduced | only the Gymnasium env and the `pose_source` switch. No PPO/SAC/classical comparison benchmark (low research value; sparse pick-place eats time). One SAC if needed. |
| 5 | ⚠️ | **torque model first.** Joint-space impedance → task-space OSC. Stability risk: high-stiffness OSC may oscillate at 5 ms steps + implicitfast → a 2 ms timestep or a gain cap is needed. Variable impedance gets safety constraints via passivity/energy tank or limits on the K, D range. |
| 6 | 🎯 research core | **estimator-first**: fixed probing actions (press, lift, push) → F/T + proprioception time series → temporal encoder → estimate (mass, μ, CoM offset, compliance) → adjust grip force / impedance. RL extends only as a "probe selection policy" or residual RL. See §6.1 below. |
| 7 | ✅ | if config, seeds and result storage are laid down in Phase 0, later cost is nearly zero. |
| 8 | ✅ | Jetson ONNX recorded only when actually measured. No sim-to-real claim without real hardware validation. |

### 6.1 Cautions for the Phase 6 research design (from the code's side)

- **Mass is too easy in sim.** During lift, the z component of joint torque/F/T shows mg almost directly. Estimating mass alone is a result that "obviously works", so the ablation contrast is weak.
- **The informative variables are friction μ, CoM offset and compliance.** In particular, a task like "lift with the minimum grip force without slip", where the required grip force ∝ mg/μ, directly measures "does the estimate actually change manipulation success" (oracle = force set from the true parameters → upper bound).
- **Stiffness**: MuJoCo `solref/solimp` is not a physical quantity like material stiffness. Compliance experiments are defined separately with `flexcomp` (MuJoCo 3 deformables) or a "compliant object" built from an internal slide joint + spring, and the definition is stated in the report.
- **Keep variables hidden**: the env's internal `PhysParams` must not be on the estimator's input path (structural separation + verified by tests).
- **Held-out**: exclude some combinations of the parameter grid (e.g. the high-mass × low-friction corner) entirely from training → OOD evaluation.
- **Novelty framing**: this topic is covered by interactive perception and RMA-style work (Kumar et al. 2021). Write it not as a "new discovery" but as **"analysing the contribution of each modality — vision / proprio / force / history — through controlled ablation"**. Baselines: vision-only / proprio-only / +F/T / +history / oracle.

## 7. What is feasible on a Mac M2 Pro 16GB (estimates, marked as not measured)

| Task | Basis | Expected |
|---|---|---|
| 1,000 pose-estimation evaluation trials | ICP tens of ms + render 25 ms | a few minutes (to be measured) |
| synthetic dataset of 20k RGB-D+mask images | render ~40 fps × 3 passes | ~30 min (estimate) |
| yolov8n-seg training (MPS) | 20k images, 50 epochs | a few hours (estimate) |
| 10k Track B probing episodes | 3 s probe, 1 ms step = 3,000 steps, ~80k steps/s | ~6 min/core (estimate, no rendering) |
| estimator training (GRU/TCN) | small time series | minutes |
| state-based SAC (optional) | 1M steps, CPU/MPS | hours to a day (estimate) |

**Conclusion: every core experiment (Phases 0–2, 3, 5, the Phase 6 estimator) is designed to be reproducible locally.** Results must reproduce without HPC.

## 8. Experiments that need HPC

| Experiment | Required? | Expected cost |
|---|---|---|
| FoundationPose comparison backend | optional | a few H100 GPU-hours for inference only (estimate) |
| large-scale parallel RL with MJX | optional | tens of GPU-hours (estimate) |
| sweeps over many seeds | optional (possible on CPU, just slower) | |

HPC results are kept as "additional comparisons" only, so the main results stay valid if HPC access ends.

## 9. Reusability of the Adaptive Impedance Control coursework

Found at: `~/Documents/taeyeonglee/` (and copies with identical content `taeyeonglee 2`–`6`, same md5)
- `Coursework_student.py` (491 lines), `simulator_setup.py`, `plotting.py`, `dynamics_report.pdf`

Contents:
- A **Drake**-based **2-DOF planar elastic-joint** manipulator, with a wall-contact sliding task.
- Controller: an "ESP-PID" cascade (link PD + gravity compensation + `Jᵀ F_contact` feedforward + motor torque from the spring relation).
- The "adaptive" part is **gain scheduling by time phase + contact state**. There is no parameter estimation law (Slotine–Li etc.) and no impedance adaptation law.
- Analytical 2-DOF FK/IK/Jacobian, hard-coded phase times.

Verdict: **porting the code is close to impossible; only the concepts are reused** (gravity compensation + Jᵀ F, contact-state gain scheduling, safety brake logic). For the 7-DOF Panda, writing OSC/impedance fresh with MuJoCo's `mj_jac`, `mj_fullM` and `qfrc_bias` is faster. To include a real "adaptive impedance" baseline, a K/D adaptation law based on contact-force error (e.g. force-tracking variable impedance) must be defined anew. Whether to put the coursework files in the repo is optional (keeping them as reference material under `docs/reference/` is recommended).

## 10. Technical risks and expected bottlenecks

1. **FPFH on a box-like object** (§6) → prepare the support-plane prior init.
2. **sim mesh = reference mesh** → optimistic pose accuracy. Ablation with a decimated/noisy reference.
3. **Finger occlusion + close range** → partial observation. The camera may need to move back from the wrist, or the scan height may need adjusting.
4. **Gripper 80 mm vs object 52 mm** → 28 mm of grasp margin, so little tolerance for position error (which makes pose accuracy matter, actually good for the Phase 1–2 comparison).
5. **The object can fall over when placed** → it is tall (150 mm high on a 52 mm base). In the ROS run at the default pose it stood 3/3 (§0.1), but in the replay with offsets it tilted (§2.2). Upright is included in the evaluation metrics.
6. **Torque control stability** (5 ms step).
7. **Mac environment**: mixed x86 Python, Open3D libusb, no ROS2 → `panda_core` is pure Python + `requirements-mac.txt`, and ROS2 is only for the Docker integration demo.
8. **macOS offscreen renderer**: multi-process rendering may have context problems → one renderer per process for data generation.
9. **Over-building risk**: doing all phases at once grows the scope to over half a year → approve each phase's completion criteria first.

## 11. Architecture: develop CV and robot learning independently, then integrate

```
panda_core/                 no ROS dependency, pure Python, all runs on a Mac
  sim/        model loader (path patch), renderer (RGB / depth / seg / intrinsics), GT pose, sensors (F/T, contact), PhysParams (hidden)
  perception/ HSV (existing detection.py), learned seg, FPFH/RANSAC/ICP, plane-prior init  →  PoseEstimate
  control/    existing state machine (baseline), IK, pose-based grasp, joint impedance, OSC
  estimation/ probing primitives, temporal encoder (Phase 6)
  envs/       Gymnasium env (pose_source switch)
  eval/       GT evaluator, metrics (ADD/ADD-S, success, force), result writer
src/panda_vision_servo/     ROS2 nodes = thin wrappers around panda_core (existing nodes keep working as they are)
experiments/  configs/*.yaml, seeds, results/<run_id>/{config.yaml, raw.csv, summary.json}
```

**The only contract between the two pipelines:**

```python
@dataclass(frozen=True)
class PoseEstimate:
    T_world_obj: np.ndarray   # 4x4
    confidence: float         # 0..1
    valid: bool
    t: float                  # sim time
```

- The robot-learning/control side can swap `pose_source ∈ {gt, gt+noise_model, perception}`.
- `noise_model` is built from **the real error distribution from the Phase 1 evaluation** (translation/rotation errors + failure rate).
- Learning and tuning use the cheap `gt+noise`; only the final evaluation puts `perception` in the loop → "trained on GT" and "evaluated with perception" are structurally separated, and GT-leakage prevention can be enforced by tests (the perception module cannot access the object qpos in `MjData`; its only inputs are rendered images, intrinsics and robot state).

## 12. Expected development time per phase (full-time estimates)

| Phase | Duration |
|---|---|
| 0 refactoring + sensors + GT evaluator | 3–5 days |
| 1 RGB-D + 6D pose + evaluation | 1–1.5 weeks |
| 2 pose-based grasp + HSV comparison | 1 week |
| **one pass 0→1→2 (numbers for applications)** | **2–3 weeks** |
| 3 synthetic data + yolov8n-seg | 1.5–2 weeks |
| 4 Gymnasium env only | 3–4 days |
| 5 torque model + impedance/OSC | 2–3 weeks |
| 6 probing + estimator + ablation | 4–8 weeks |
| 7 | built into each phase, 1 week to finish |
| 8 Docker/ROS2 integration, README, video, report | 1–2 weeks |

## 13. MVP vs final research goals

**MVP (job portfolio, 2–3 weeks)**
- `panda_core` + GT evaluator + sensors
- RGB-D + plane-prior/ICP 6D pose (+ FPFH comparison), table of ADD-S, errors, latency and robustness to noise/occlusion
- pose-based grasp (including J7 yaw) vs the existing HSV servo: the same initial pose distribution, N ≥ 100, fixed seeds, table of success/placement/time
- before/after numbers in the README

**Final research goals (PhD SOP)**
- torque model + impedance/OSC
- objects with the same appearance and different physical parameters, a probing-based estimator, modality ablation, oracle upper bound, OOD evaluation on held-out parameters
- adjust grip force/impedance from the estimates → measure improvement in manipulation success and peak force
- (extension) a probe selection policy or residual RL

## 14. Priorities

1. Phase 0 (the premise of everything, especially the GT evaluator)
2. Phase 1 → Phase 2 (numbers for applications, highest ROI)
3. The Phase 6 research question is **written into the SOP now**; implementation after the Phase 5 torque model
4. Phase 5 → the Phase 6 estimator
5. Phase 3 (segmentation training only makes sense after first creating conditions where HSV fails)
6. Phase 4 env (when the Phase 6 RL extension becomes necessary)
7. Phase 8 wrap-up; Jetson only when measured

## 15. Decisions and open questions

Decided (2026-12-16):
- The working repository is `kings-ty/panda-vision-servo`, with a branch per stage.
- `final_mesh.ply` and the coursework go into the public repository via Git LFS → `chore/lfs-assets` branch.

- The 35 COLMAP input photos are also published as they are (user decision, §0.9 item 13) → `chore/lfs-assets`.
- The repository license is Apache-2.0 (§0.9 item 12) → `LICENSE` on `chore/lfs-assets`.
- Operating rule 3's protected set is widened to all of `mujoco_menagerie/`, including `mjx_panda.xml`, `mjx_scene.xml` and `mjx_single_cube.xml` (§0.9 item 1). New models are made only as copies.
- A1 completion criteria (`docs/track-a/A1.md`) approved. For `runs/`, only small results (config, metrics, csv) go into git; large files do not.
