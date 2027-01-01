# ROS 2 for programs written by a model. Build once (needs internet, about 1.5 GB on disk):
#   docker build -t skydive-ros2 skydive_plus/code_runners/ros2_image
# The platform starts it without network access, see code_runners/ros2.py.
FROM ros:jazzy-ros-base
COPY skydive_interfaces /ws/src/skydive_interfaces
RUN . /opt/ros/jazzy/setup.sh && cd /ws && colcon build --merge-install --install-base /opt/skydive \
    && rm -rf /ws
# the base image's entrypoint sources /opt/ros/jazzy only
ENTRYPOINT ["/bin/bash", "-c", ". /opt/ros/jazzy/setup.bash && . /opt/skydive/setup.bash && exec \"$@\"", "--"]
