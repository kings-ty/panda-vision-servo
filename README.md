# Panda Vision Servo

Vision-guided pick-and-place for a simulated Franka Emika Panda in MuJoCo. The target is a
mesh reconstructed from smartphone photos with COLMAP. The project started as a ROS2 HSV
visual servo. It now has a ROS-free core (`panda_core`) with a model-based 6D pose estimator,
inverse kinematics, a grasp state machine with torque-based contact placing, and a seeded
evaluation harness. The original servo is kept as the baseline.

**Simulation only.** Every number below comes from a committed run in `runs/`. No sim-to-real
claim is made.

**Full write-up:** [technical report](docs/REPORT.md) ([PDF](docs/REPORT.pdf)): vision, then touch and joint torque, then an LLM as the grip policy.

## Demo

**LLM as the grip-force policy (L1).** gpt-6.3-astra decides how hard to squeeze two cans that look identical. On the crush-limit task at μ 0.2 it told them apart every time, but crushed 14 of 100 empty cans; the engineered rule crushed none ([L1](docs/track-c/L1.md)).

<a href="docs/media/l1_astra_full.mp4"><img src="docs/media/l1_astra_preview.gif" width="320" alt="L1 preview"></a>

**A4: pose-based grasp against the original servo.**

[![A4 demo](docs/media/a4_demo_preview.gif)](docs/media/a4_demo.mp4)

[Watch the 38 s MP4](docs/media/a4_demo.mp4). It has three clips from the A4 extension judge
run. The seeds are the run's first seeds, not picked for their outcome.

1. **Seed 6000, 6D pose.** The A2 pose estimate drives IK. The arm stops placing when the
   joint torque shows table contact. Success.
2. **Seed 6000, original HSV servo**, replayed outside ROS. It closes without holding the
   object.
3. **Seed 6001, 6D pose, a failure.** The object is placed 59 mm off target, outside the
   50 mm tolerance.

`scripts/a4_demo_video.py` regenerates the video and checks each clip against the judge run.

## Results

| Stage | What was built | Result (100 seeds unless noted) | Run |
|---|---|---|---|
| A1 | ROS-free RGB-D camera model and ground truth | Back-projection error median ≤ 0.0003 mm, 150 observations. This checks the camera conventions, not sensor accuracy | [run](runs/2026-12-16_a1_backprojection/) |
| A2 | 6D pose: HSV mask → depth points → table-plane PCA init → point-to-plane ICP (Open3D) | Translation 1.5 mm, rotation 0.34° (medians), grasp-tolerance 99.5%, false-valid 0.5%, 60 ms. FPFH+RANSAC init failed on this object and is reported | [run](runs/2026-12-17_a2_pose_eval_s3000/) |
| A3 | Seeded stress harness: position, depth noise, occlusion, camera distance | The confidence score breaks before accuracy: false-valid passes 2% at σ = 1 mm depth noise, while grasp-tolerance stays ≥ 90% until σ = 4 mm | [run](runs/2026-12-19_a3_eval_s4000/) |
| A4 | IK + grasp state machine, fingertip TCP with 10 mm palm clearance, contact-stop placing from external joint torque | Pick-and-place **96% [90, 98]** with the 6D pose, 100% with ground-truth pose, **2% [1, 7]** with the original HSV servo. No pre-close collisions and no palm penetration with the pose | [run](runs/2026-12-20_a4_ext_eval_s6000/) |

Brackets are Wilson 95% intervals. The full tables, the failures and the reasoning are in
[A1](docs/track-a/A1.md), [A2](docs/track-a/A2.md), [A3](docs/track-a/A3.md) and
[A4](docs/track-a/A4.md).

Where 6D-pose pick-and-place falls below 90% (A4, one axis at a time):

| Axis | First level below 90% |
|---|---|
| Object position | 6–9 cm from the nominal spot (88%) |
| Depth noise | σ 4 mm (81%) |
| Occlusion | 40% of the object mask (81%) |
| Re-estimation viewpoint | between pre-grasp and the lowest pose (48%) |

## Limits

- One object, one simulator, 100 judge seeds per condition.
- Holding the object relies on MuJoCo `noslip_iterations = 5` during manipulation. Without
  it the object creeps down the fingers at about 3–4 mm/s. This is a simulator setting, not
  a control solution.
- The placement error is about 23 mm. It comes from a ~7° tilt of the object in the grip,
  which nothing senses yet. The next stage (tactile sensing) targets this.
- The contact threshold (1.5 Nm) is only 0.1–0.2 Nm above the torque noise during descent.
- The HSV servo numbers come from a replay of its nodes, not a ROS run. A Docker ROS check
  agreed with the replay on the 3 demo runs but on only 6 of 10 seeded scenes (9 of 13,
  criterion 12 of 13). [Run](runs/2026-12-20_a4_ros_check/). The cause is not investigated.
- The palm has no collision with the object in this model. Palm penetration is measured
  geometrically.

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[test,video]"        # Mac arm64: brew install libusb first (open3d)
pytest                                # 94 tests
python scripts/a4_ext_eval.py         # A4 judge run, ~65 min on an M2 Pro (7 workers)
python scripts/a4_demo_video.py docs/media/a4_demo.mp4
```

Each script writes `runs/<date>_<name>/` with `config.yaml` (commit hash, dirty flag),
`metrics.json` and `raw.csv`. The Docker ROS check is `docker build -t pvs-ros docker/`
followed by `scripts/a4_ros_check.py` (see [A4](docs/track-a/A4.md)).

## How the work is staged

Every stage gets its own branch. Its completion criteria and tests are written in
`docs/track-a/` and approved before implementation. Failed criteria are recorded, not
dropped. The original model, nodes and launch file are not modified. The plan and the
initial audit are in `docs/PLAN.md` and `docs/AUDIT.md`.

Next: tactile sensing on one object (finger-pad touch grid, slip detection, grip-force
regulation), then multiple YCB objects with object-level recognition.

## Sensing and Perception Report

[![Report first page](docs/report-preview.jpg)](docs/SensingAndPerception.pdf)

[Read the full report (PDF)](docs/SensingAndPerception.pdf)

## Original ROS2 Demo

The first version, kept unchanged as the baseline. Recording:
[GIF](docs/demo-preview.gif), [MP4](docs/demo.mp4), [WebM](docs/test.webm).

```
sim_node --camera/image_raw--> vision_node --target/error--> servo_node
   ^  \------------------------joint_states---------------------^  |
   \---------------------------joint_commands----------------------/
```

| Node | Role |
|---|---|
| `sim_node` | Steps MuJoCo, publishes the wrist camera and joint states |
| `vision_node` | Detects the red target (HSV) and publishes its pixel error |
| `servo_node` | State machine: scan, servo, grasp, lift, move, place |

### Run the ROS2 demo

Requires ROS2 Humble. From the repository root:

```bash
pip install mujoco==3.3.6
source /opt/ros/humble/setup.bash
colcon build --packages-select panda_vision_servo
source install/setup.bash
ros2 launch panda_vision_servo demo.launch.py     # headless:=true for no viewer
```

Detection tests: `cd src/panda_vision_servo && python3 -m pytest test`

## Layout

- `panda_core/`: ROS-free core: `sim` (scene, camera, robot), `perception` (6D pose),
  `control` (IK), `grasp` (state machine), `eval` (metrics, conditions, HSV replay)
- `scripts/`: one script per evaluation; each writes `runs/<date>_<name>/`
- `runs/`: committed results (config with commit hash, metrics, raw rows)
- `docs/track-a/`: per-stage criteria (written and approved before implementation) and results
- `docker/`: ROS2 Humble image and the seeded ROS check
- `ros/panda_core_ros/`: `panda_core`'s can sort as two lockstep ROS 2 nodes (`sim_node`, `sorter_node`); identical to the no-ROS run on 40 cans ([R1](docs/ros/R1.md))
- `tests/`: regression and stage tests
- `src/panda_vision_servo/`: the original ROS2 package (unchanged)
- `reconstruction/`: COLMAP SfM/MVS pipeline with GPU SIFT (Kornia) and mesh alignment
- `mujoco_menagerie/franka_emika_panda/`: Panda model from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (see its `LICENSE`),
  with added scenes
- `legacy/`: earlier standalone demos, kept for reference. They contain absolute paths from the
  original machine, and the "GraspNet" step there is a geometric heuristic, not the GraspNet model.
- `reconstruction/resized_images/`: the 35 input photos for the COLMAP reconstruction (Git LFS)

## License

Apache License 2.0, see [`LICENSE`](LICENSE). The Panda model under `mujoco_menagerie/` keeps its
own license.
