# Migrating To Another Robot Arm

The calibration GUI and math are robot-agnostic. The robot-specific part is only
the adapter that publishes the required pose/feedback topics and accepts replay
commands.

## Required Interface

Publish current end-effector pose:

```text
Topic: /end_pose
Type : geometry_msgs/Pose
Frame: base -> end-effector pose
Unit : meters, quaternion xyzw
```

Publish current joint feedback:

```text
Topic: /joint_states_single
Type : sensor_msgs/JointState
Unit : radians
```

Accept automatic replay commands:

```text
Topic: /joint_states
Type : sensor_msgs/JointState
Unit : radians
```

The command message should contain the same joint names as feedback. The current
implementation expects 7 entries by default: 6 arm joints plus `gripper`.
For arms without a gripper, publish a dummy `gripper` entry or adjust
`auto_calibration.py` and the adapter together.

## Pose Convention

For `eye_in_hand`, `/end_pose` should be the robot base to end-effector transform.
The calibration result is `end -> camera`.

For `eye_to_hand`, the node internally inverts the received end pose before
calling OpenCV. The user-facing result is `base -> camera`.

## If Your Robot Already Has ROS Topics

If your driver already publishes compatible topics, no new bridge is needed.
Open the GUI and set:

```text
piper 末端位姿 = your end-effector Pose topic
```

For automatic replay, set these node parameters if needed:

```text
joint_feedback_topic = your JointState feedback topic
joint_command_topic  = your JointState command topic
```

The current GUI exposes the end pose topic directly. If you need to expose joint
topic fields in the GUI, add fields in `main_window.py` and pass them to
`HandEyeCalibNode.apply_params()`.

## If Your Robot Only Has An SDK

Create a bridge similar to:

```text
handeye_calibration_ros/piper_sdk_bridge.py
```

Your bridge should:

1. Connect to the robot SDK.
2. Read current joint positions and publish `/joint_states_single`.
3. Read current end-effector pose and publish `/end_pose`.
4. Subscribe `/joint_states`.
5. Convert commanded joint radians to the SDK command units.
6. Keep SDK exceptions inside callbacks so one failed read does not kill the bridge.

Recommended structure:

```python
class MyRobotBridge(Node):
    def __init__(self):
        super().__init__('my_robot_bridge')
        self.joint_pub = self.create_publisher(JointState, '/joint_states_single', 10)
        self.pose_pub = self.create_publisher(Pose, '/end_pose', 10)
        self.create_subscription(JointState, '/joint_states', self._command_cb, 10)
        self.create_timer(0.02, self._publish_feedback)
```

Register it in `setup.py`:

```python
'my_robot_bridge = handeye_calibration_ros.my_robot_bridge:main',
```

Then launch it before or inside `run_handeye.sh`.

## Automatic Calibration Safety

Automatic calibration sends joint commands and moves the real arm.

Before running:

- Verify the command topic controls the intended robot only.
- Start with low speed.
- Keep emergency stop available.
- Check workspace clearance.
- Test one or two waypoints before running a full set.

## What To Reuse Without Changes

These files normally do not need robot-specific changes:

```text
charuco_detector.py
pose_math.py
calibration_report.py
handeye_node.py
main_window.py
gui_app.py
realsense_py_bridge.py
```

Robot-specific code should stay in a bridge file.

## Quality Settings

Current defaults:

```text
min_charuco_corners  = 30
min_charuco_coverage = 0.08
drop_worst_fraction  = 0.40
settle_sec           = 5.0
```

If your robot is less repeatable or the camera is noisy, collect more points.
For a typical run, record 18-30 poses so removing the worst 40% still leaves
enough good samples.
