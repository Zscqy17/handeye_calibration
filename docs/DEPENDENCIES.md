# Dependencies

## System

- Ubuntu 22.04
- ROS 2 Humble
- Python 3.10
- RealSense D435/D435I, or any RGB camera publishing `sensor_msgs/Image` and `sensor_msgs/CameraInfo`
- A robot arm driver or SDK bridge publishing end-effector pose

## APT Packages

Install the common runtime packages:

```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  python3-pip \
  python3-numpy \
  python3-scipy \
  python3-opencv \
  python3-pyqt5 \
  ros-humble-rclpy \
  ros-humble-cv-bridge \
  ros-humble-sensor-msgs \
  ros-humble-geometry-msgs \
  ros-humble-std-msgs \
  ros-humble-realsense2-camera \
  librealsense2-utils
```

Notes:

- Prefer APT `python3-opencv` on ROS Humble. Avoid mixing pip OpenCV with `cv_bridge`.
- Keep GUI runtime on NumPy 1.x. `run_handeye.sh` defaults to `PYTHONNOUSERSITE=1` for the GUI to avoid user-site NumPy/OpenCV conflicts.

## Optional Python Packages

Only install what you need:

```bash
# Optional camera backend, used by CAM_BACKEND=pyrealsense2
python3 -m pip install pyrealsense2

# Optional Piper backend, used by PIPER_BACKEND=sdk
python3 -m pip install piper_sdk
```

If `piper_sdk` is installed under `~/.local`, keep it available to the bridge.
The startup script only disables user-site packages for the GUI, not for the SDK bridge.

## ROS Topics Required By The GUI

Camera:

```text
/cam_onarm/camera/color/image_raw   sensor_msgs/Image
/cam_onarm/camera/color/camera_info sensor_msgs/CameraInfo
```

Robot:

```text
/end_pose            geometry_msgs/Pose
/joint_states_single sensor_msgs/JointState
/joint_states        sensor_msgs/JointState
```

`/joint_states` is used as the automatic replay command topic.

## ChArUco Board

Default board parameters:

```text
squares_x     = 14
squares_y     = 9
square_length = 0.020 m
marker_length = 0.015 m
aruco_dict    = DICT_5X5_100
```

Change these in the GUI if your printed board differs.

## RealSense Options

Use ROS driver:

```bash
CAM_BACKEND=ros ./run_handeye.sh
```

Use direct Python bridge:

```bash
CAM_BACKEND=pyrealsense2 ./run_handeye.sh
```

Specify a camera:

```bash
CAM_SERIAL=406122070888 ./run_handeye.sh
```

## Piper Options

Use the included SDK bridge:

```bash
PIPER_BACKEND=sdk CAN_PORT=can1 ./run_handeye.sh
```

Use an external Piper ROS package:

```bash
PIPER_BACKEND=ros CAN_PORT=can1 ./run_handeye.sh
```
