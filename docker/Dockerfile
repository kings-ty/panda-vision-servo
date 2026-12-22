# ROS 2 Humble with the original panda_vision_servo package, for checking the headless HSV replay
# (panda_core.eval.hsv_replay) against the real three-node ROS run. Phase 0 (AUDIT.md §0.1/§0.10)
# used the same base image and packages.
FROM ros:humble-ros-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get -o Acquire::Retries=5 -o Acquire::http::No-Cache=true update -qq && apt-get -o Acquire::Retries=5 -o Acquire::http::No-Cache=true install -y -qq python3-pip libegl1 libegl-mesa0 libgl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*
# same versions as the host venv and Phase 0
RUN pip3 install -q mujoco==3.3.6 "numpy<2" opencv-python-headless==4.10.0.84
ENV MUJOCO_GL=egl
