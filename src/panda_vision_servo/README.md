# panda_vision_servo

Vision-guided pick-and-place for a simulated Franka Panda (ROS2 Humble + MuJoCo).

```
sim_node --camera/image_raw--> vision_node --target/error--> servo_node
   ^  \------------------------joint_states---------------------^  |
   \---------------------------joint_commands----------------------/
```

`target/error` is a `PointStamped`: x, y = pixel error, z = box width (0 = not visible).
`servo/state` reports the current step. `sim/object_pose` is ground truth for checking
results only; the controller does not use it.

## Run

```bash
pip install mujoco==3.3.6
cd /path/to/panda-vision-servo
source /opt/ros/humble/setup.bash
colcon build --packages-select panda_vision_servo
source install/setup.bash
ros2 launch panda_vision_servo demo.launch.py          # add headless:=true for no viewer
```

Run it from the repository root, or pass `workspace:=/absolute/path/to/panda-vision-servo`.

Unit tests: `python3 -m pytest src/panda_vision_servo/test`
