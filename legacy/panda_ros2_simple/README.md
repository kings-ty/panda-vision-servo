# Panda ROS2 Demo Project

## Current Status 📋

### Implemented
✅ **Basic ROS2 pick-and-place**
- `demo_node.py`: 7-step pick-and-place sequence (every 5 s)
- `mujoco_node.py`: MuJoCo simulation + ROS2 communication
- `run_demo.py`: combined launcher

✅ **Advanced vision + GraspNet demo**
- `panda_cube_demo_with_graspnet.py`: standalone script
- real-time object detection + visual servoing
- GraspNet visualisation (Open3D) - `vis.run()` applied
- optical flow tracking + motion analysis

### Not connected yet
❌ **ROS2 ↔ GraspNet integration**
- the ROS2 nodes do simple pick-and-place only
- the GraspNet feature works only in the standalone script
- real-time vision control is not integrated into ROS2

## File structure

### ROS2 nodes
- `mujoco_node.py` - MuJoCo simulation node
- `demo_node.py` - basic pick-and-place controller
- `run_demo.py` - whole-system launcher

### Standalone demo
- `panda_cube_demo_with_graspnet.py` - advanced vision + GraspNet features

## How to run

### 1. Basic ROS2 pick-and-place
```bash
cd panda_ros2_simple
python run_demo.py
```
- predefined 7-step sequence
- ROS2 topic communication
- advances automatically every 5 s

### 2. Advanced vision + GraspNet demo
```bash
cd panda_ros2_simple
python panda_cube_demo_with_graspnet.py
```
- real-time object detection
- visual servoing control
- GraspNet 3D visualisation (the window stays open for a long time)
- optical flow tracking

### 3. Running nodes individually (for debugging)
```bash
# terminal 1: MuJoCo simulation
python mujoco_node.py

# terminal 2: demo controller
python demo_node.py
```

## Future work (TODO)

🔄 **Integration**
- [ ] add the GraspNet feature to the ROS2 nodes
- [ ] implement real-time vision control over ROS2 topics
- [ ] create a new `graspnet_node.py`, or
- [ ] integrate vision into `demo_node.py`

🎯 **Improvements**
- [ ] support more objects
- [ ] more refined grasp planning
- [ ] connect to real robot hardware

## Tech stack

- **ROS2 Humble** - robot communication
- **MuJoCo** - physics simulation
- **OpenCV** - computer vision
- **Open3D** - 3D visualisation
- **NumPy** - numerics

## Summary

There are currently two separate systems:
1. **ROS2**: stable basic pick-and-place ✅
2. **Standalone demo**: advanced vision + GraspNet ✅

**Next goal**: integrate the two so the advanced vision features work in ROS2 too 🎯

> Note (2026): the "GraspNet" step here is a geometric heuristic, not the GraspNet model. See `docs/AUDIT.md` §1.
