# Panda Vision Servo

Vision-guided pick-and-place for a simulated Franka Emika Panda, built with ROS2 Humble and
MuJoCo. The target object is a mesh reconstructed from smartphone photos with COLMAP.

![Hand camera view](docs/hand_camera.jpg)

## Demo Video

Recording from the original sensing project:

[![Demo animation](docs/demo-preview.gif)](https://raw.githubusercontent.com/kings-ty/panda-vision-servo/main/docs/demo.mp4)

[Watch or download the compressed MP4](https://raw.githubusercontent.com/kings-ty/panda-vision-servo/main/docs/demo.mp4)
| [Original WebM](https://raw.githubusercontent.com/kings-ty/panda-vision-servo/main/docs/test.webm)

## A4 Demo: 6D Pose Grasp vs. the Original Servo

[![A4 demo](docs/media/a4_demo_preview.gif)](docs/media/a4_demo.mp4)

[Watch the 38 s MP4](docs/media/a4_demo.mp4). It has three clips, all from the
A4 extension judge run (seeds are not picked for their outcome):

1. **Seed 6000, 6D pose.** The arm uses the A2 pose estimate and IK, and stops
   placing when the joint torque shows table contact. Pick-and-place succeeds.
2. **Seed 6000, original HSV visual servo** (replayed outside ROS). It closes
   without holding the object.
3. **Seed 6001, 6D pose, a failure.** The object is placed 59 mm off target,
   outside the 50 mm tolerance.

Over seeds 6000–6099, pick-and-place succeeds 96% [90, 98] of the time with the
6D pose and 2% [1, 7] with the HSV servo
([run](runs/2026-12-20_a4_ext_eval_s6000/), details in
[docs/track-a/A4.md](docs/track-a/A4.md)). This is in simulation only. The HSV
numbers come from a replay, not a ROS run. A Docker ROS check agreed on 9 of 13
scenes, below its 12 of 13 criterion.

Regenerate the video with `PYTHONPATH=. python scripts/a4_demo_video.py docs/media/a4_demo.mp4`.
Each clip's result is checked against the judge run.

## Sensing and Perception Report

[![Report first page](docs/report-preview.jpg)](docs/SensingAndPerception.pdf)

[Read the full report (PDF)](docs/SensingAndPerception.pdf)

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

## Run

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

- `src/panda_vision_servo/`: the ROS2 package
- `reconstruction/`: COLMAP SfM/MVS pipeline with GPU SIFT (Kornia) and mesh alignment
- `mujoco_menagerie/franka_emika_panda/`: Panda model from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (see its `LICENSE`),
  with added scenes
- `legacy/`: earlier standalone demos, kept for reference. They contain absolute paths from the
  original machine, and the "GraspNet" step there is a geometric heuristic, not the GraspNet model.
