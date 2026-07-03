# Hand-Eye Calibration

ROS 2 Humble 手眼标定工具，面向 RealSense D435/D435I + 机械臂末端位姿输入。

本仓库是独立项目目录，可以直接上传 GitHub；不依赖原来的
`handeye_calibration_ros` 工作目录。运行时只依赖系统 ROS/Python/相机/机械臂 SDK 包。

## 功能

- PyQt5 GUI 实时显示相机画面和 ChArUco 检测结果。
- 支持两种模式：
  - 眼在手上：输出 `end -> camera`
  - 眼在手外：输出 `base -> camera`
- 自动记录机械臂点位，并一键回放采样。
- 每个点位到位后默认静止 5 秒再采样。
- 采样前质量门槛：角点数和画面覆盖率不足会拒绝采样。
- 像素级重投影质量评估。
- 重投影 refine 优化。
- 自动剔除最差 40% 样本后重算。
- 保存完整 JSON 结果，包含相机内参、样本、逐点 RMS、最终结果。
- 内置两个可选 bridge：
  - `realsense_py_bridge`：不用 `realsense2_camera` 时，用 `pyrealsense2` 发布彩色图和内参。
  - `piper_sdk_bridge`：不用 Piper ROS 节点时，用 `piper_sdk` 发布末端位姿和关节反馈。

## 目录

```text
handeye_calibration/
  handeye_calibration_ros/     # ROS2 Python package
  launch/                      # launch 文件
  tests/                       # 单元测试
  docs/                        # 依赖、迁移和接口说明
  result/                      # 标定结果输出目录
  run_handeye.sh               # 推荐启动脚本
  package.xml
  setup.py
```

## 安装依赖

详见 [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md)。

最小系统假设：

- Ubuntu 22.04
- ROS 2 Humble
- Python 3.10
- OpenCV 带 `cv2.aruco`

常用安装：

```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  python3-numpy python3-scipy python3-opencv python3-pyqt5 \
  ros-humble-rclpy ros-humble-cv-bridge \
  ros-humble-sensor-msgs ros-humble-geometry-msgs \
  ros-humble-realsense2-camera \
  librealsense2-utils
```

可选 Python 包：

```bash
python3 -m pip install pyrealsense2
python3 -m pip install piper_sdk
```

## 快速启动

推荐直接从仓库根目录运行：

```bash
cd /home/jetson/Desktop/handeye_calibration
./run_handeye.sh
```

常用环境变量：

```bash
CAN_PORT=can1 ./run_handeye.sh
CAM_SERIAL=406122070888 ./run_handeye.sh
START_CAM=0 ./run_handeye.sh
START_PIPER=0 ./run_handeye.sh
CAM_BACKEND=pyrealsense2 ./run_handeye.sh
PIPER_BACKEND=ros ./run_handeye.sh
DRY_RUN=1 ./run_handeye.sh
```

默认行为：

- 自动清理旧的相机、Piper、GUI 进程。
- 自动选择第一台 RealSense。
- 默认用 `realsense2_camera` 发布 `/cam_onarm/camera/color/image_raw`。
- 默认用 `piper_sdk_bridge` 发布 `/end_pose` 和 `/joint_states_single`。
- 直接启动 GUI。

## Colcon 构建方式

也可以按标准 ROS2 包构建：

```bash
cd /home/jetson/Desktop/handeye_calibration
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 run handeye_calibration_ros handeye_calibration_gui
```

## GUI 操作

1. 确认右侧话题：
   - 图像：`/cam_onarm/camera/color/image_raw`
   - 内参：`/cam_onarm/camera/color/camera_info`
   - 末端位姿：`/end_pose`
2. 按实际标定板设置：
   - 默认棋盘 `14 x 9`
   - 方格边长 `0.020 m`
   - ArUco 码边长 `0.015 m`
   - 字典 `DICT_5X5_100`
3. 状态点 `图像 / 内参 / piper / 标定板` 全绿后开始采样。
4. 手动采样：移动机械臂到不同姿态，点击「采集样本」。
5. 自动采样：
   - 先手动移动到多个姿态，点击「记录当前点」。
   - 点「保存点位 JSON」保存。
   - 点「一键标定」自动回放、等待静止、采样、计算。
6. 点「计算」后结果区显示：
   - 四元数
   - RPY
   - 4x4 齐次矩阵
   - 像素级重投影质量
   - 逐样本 RMS
   - 被剔除样本
   - 相机在 base 下的位置

## 迁移到其他机械臂

详见 [docs/MIGRATION.md](docs/MIGRATION.md)。

最小适配要求：

- 发布末端位姿：`geometry_msgs/Pose`
- 发布关节反馈：`sensor_msgs/JointState`
- 自动回放时接收关节命令：`sensor_msgs/JointState`

默认话题：

```text
/end_pose            geometry_msgs/Pose
/joint_states_single sensor_msgs/JointState
/joint_states        sensor_msgs/JointState
```

如果新机械臂已有 ROS driver，只要在 GUI 中把话题改成对应话题即可。
如果没有，参考 `handeye_calibration_ros/piper_sdk_bridge.py` 写一个同样接口的 bridge。

## 测试

```bash
cd /home/jetson/Desktop/handeye_calibration
PYTHONNOUSERSITE=1 /usr/bin/python3 -m pytest -q
PYTHONNOUSERSITE=1 /usr/bin/python3 -m compileall -q handeye_calibration_ros tests
bash -n run_handeye.sh
```

## GitHub 上传建议

```bash
cd /home/jetson/Desktop/handeye_calibration
git init
git add .
git commit -m "Initial standalone hand-eye calibration package"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```
