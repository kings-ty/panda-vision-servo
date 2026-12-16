# Panda Vision Servo

Vision-guided pick-and-place for a simulated Franka Emika Panda, built with ROS2 Humble and
MuJoCo. The target object is a mesh reconstructed from smartphone photos with COLMAP.

![Hand camera view](docs/hand_camera.jpg)

## Demo Video

Recording from the original sensing project:

[![Demo animation](docs/demo-preview.gif)](https://raw.githubusercontent.com/kings-ty/panda-vision-servo/main/docs/demo.mp4)

[Watch or download the compressed MP4](https://raw.githubusercontent.com/kings-ty/panda-vision-servo/main/docs/demo.mp4)
| [Original WebM](https://raw.githubusercontent.com/kings-ty/panda-vision-servo/main/docs/test.webm)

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
- `reconstruction/resized_images/`: the 35 input photos for the COLMAP reconstruction (Git LFS)

## License

Apache License 2.0, see [`LICENSE`](LICENSE). The Panda model under `mujoco_menagerie/` keeps its
own license.
