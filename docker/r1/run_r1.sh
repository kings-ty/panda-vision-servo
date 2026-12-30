#!/bin/bash
# R1 inside the pvs-r1 container: /repo = a clone of this repository (writable; runs/ lands there).
# 1) the no-ROS reference, 2) the two-node ROS launch (lockstep), 3) a one-episode run recorded
# with ros2 bag and the topic list, 4) the comparison into runs/.
set -e
source /opt/ros/humble/setup.bash
export PYTHONPATH=/repo:$PYTHONPATH
WS=/tmp/ws; mkdir -p $WS/src /out && cp -r /repo/ros/panda_core_ros $WS/src/ && cd $WS
colcon build --packages-select panda_core_ros > /out/colcon.log 2>&1
source install/setup.bash
cd /repo
SEED=${SEED:-9600}; N=${N:-10}
python3 scripts/r1_compare.py ref --out /out/ref_rows.json --seeds $SEED:$N
ros2 launch panda_core_ros sort.launch.py seed:=$SEED n:=$N mu:=0.2 strategies:=early_max_tare,fixed_gentle \
    out:=/out/ros_rows.json > /out/launch.log 2>&1
# one episode with the bag and the topic list
ros2 bag record -o /out/bag /sim/request /sim/response /joint_states /grasp_state /episode_result > /out/bag.log 2>&1 &
BAG=$!
sleep 3
ros2 launch panda_core_ros sort.launch.py seed:=9600 n:=1 mu:=0.2 strategies:=early_max_tare \
    out:=/out/ros_rows_bag.json > /out/launch_bag.log 2>&1 &
L=$!
sleep 15; ros2 topic list > /out/topics.txt
wait $L
kill -INT $BAG; wait $BAG || true
ros2 bag info /out/bag > /out/bag_info.txt 2>&1 || true
python3 - <<'PY'
import json, platform, subprocess
info = open("/out/bag_info.txt").read()
json.dump(dict(host=f"Jetson AGX Xavier, {platform.machine()}, container ros:humble + pvs-r1",
               topics=open("/out/topics.txt").read().split(), bag_info=info.splitlines()[:40],
               python=platform.python_version()), open("/out/extra.json", "w"))
PY
python3 scripts/r1_compare.py compare /out/ref_rows.json /out/ros_rows.json --extra /out/extra.json
