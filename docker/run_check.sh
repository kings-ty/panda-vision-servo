#!/bin/bash
# Inside the container: /repo (read-only) = the worktree, /out = results. Args: job names,
# "demoN" (the unmodified launch file) or a state file name in /out/states/ (seeded scene).
set -e
source /opt/ros/humble/setup.bash
cp -r /repo /ws && cd /ws
colcon build --packages-select panda_vision_servo >/dev/null
source install/setup.bash
PARAMS=/ws/install/panda_vision_servo/share/panda_vision_servo/config/params.yaml
TIMEOUT=${TIMEOUT:-1500}
for job in "$@"; do
  echo "=== $job"
  if [[ "$job" == demo* ]]; then
    ros2 launch panda_vision_servo demo.launch.py headless:=true workspace:=/ws > /out/$job.launch.log 2>&1 &
  else
    ( python3 /repo/docker/seeded_sim.py /out/states/$job.json --ros-args --params-file $PARAMS \
        -p workspace:=/ws -p headless:=true -r __node:=sim_node &
      ros2 run panda_vision_servo vision_node --ros-args --params-file $PARAMS &
      ros2 run panda_vision_servo servo_node --ros-args --params-file $PARAMS &
      wait ) > /out/$job.launch.log 2>&1 &
  fi
  L=$!
  python3 /repo/docker/record.py $TIMEOUT | grep RESULT | sed 's/^RESULT //' > /out/$job.json
  kill -INT $L 2>/dev/null || true; sleep 3
  pkill -f seeded_sim.py || true; pkill -f sim_node || true; pkill -f servo_node || true
  pkill -f vision_node || true; sleep 1
  cat /out/$job.json | head -c 200; echo
done
