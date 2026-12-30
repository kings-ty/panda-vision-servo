# R1 (docs/ros/R1.md): ROS 2 Humble with panda_core's Python dependencies, for the lockstep
# two-node run. Built on the Jetson (arm64). Rendering uses OSMesa (no GPU runtime needed).
FROM ros:humble-ros-base
ENV DEBIAN_FRONTEND=noninteractive
# The Jetson's network blocks plain HTTP (port 80): Ubuntu ports over HTTPS, and the ROS apt list
# (not needed here; its HTTPS certificate does not match) set aside during the install
RUN sed -i 's#http://ports.ubuntu.com#https://ports.ubuntu.com#g' /etc/apt/sources.list \
    && mkdir /tmp/aptlists && mv /etc/apt/sources.list.d/* /tmp/aptlists/ \
    && apt-get -o Acquire::Retries=5 update -qq && apt-get -o Acquire::Retries=5 install -y -qq \
      python3-pip libosmesa6 libgl1 libegl1 libgles2 libglib2.0-0 \
    && mv /tmp/aptlists/* /etc/apt/sources.list.d/ && rm -rf /var/lib/apt/lists/*
# mujoco as on the Mac; numpy is what pip resolves for Python 3.10 (the Mac has 2.5.5 on 3.12)
RUN pip3 install -q mujoco==3.3.6 numpy opencv-python-headless trimesh rtree pyyaml pytest
# open3d is needed only for the perception pose estimator, not for pose_gt; best effort on arm64
RUN pip3 install -q open3d==0.18.0 || echo "open3d not installed"
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
WORKDIR /ws
