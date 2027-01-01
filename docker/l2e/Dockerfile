# L2-E (docs/L2_DAGGER_PLAN.md): the R1 image plus torch (CPU) for BC training on the Jetson.
# torch 2.5.1 as on the Mac, the PyPI aarch64 wheel (CPU is enough for a 210-256-256-2 MLP).
# Build with host networking (the default bridge has no route out on this Jetson):
#   docker build --network host -t pvs-l2e docker/l2e
FROM pvs-r1:latest
RUN pip3 install -q torch==2.5.1
WORKDIR /ws
