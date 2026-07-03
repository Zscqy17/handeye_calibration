#!/usr/bin/env bash
# 一键启动：手眼标定 GUI（D435 /cam_onarm + Piper can1）
#
# 自动拉起缺失的节点（已运行则跳过，不重复启动）：
#   - 相机  realsense2_camera_node @ /cam_onarm   (serial 默认 406122070888)
#   - 机械臂 piper_single_ctrl @ can1 (auto_enable)
# 然后启动 GUI；退出（Ctrl-C）时自动停止「本脚本启动的」相机/piper。
#
# 用法:
#   ./run_handeye.sh                  # 自动补齐缺失节点 + GUI
#   START_CAM=0 ./run_handeye.sh      # 不自动启动相机
#   CAM_BACKEND=pyrealsense2 ./run_handeye.sh  # 用 pyrealsense2 color-only 桥接相机
#   START_PIPER=0 ./run_handeye.sh    # 不自动启动 piper
#   CAN_PORT=can1 ./run_handeye.sh    # 指定 CAN 口（默认 can1）
#   CAM_SERIAL=xxxxxxxx ./run_handeye.sh   # 指定相机序列号
#   DRY_RUN=1 ./run_handeye.sh        # 只检查环境，不启动任何节点/GUI
#
# 注: 不使用 set -u（ROS 的 setup.bash 不是 -u 安全的）。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_SETUP="/opt/ros/humble/setup.bash"
PIPER_WS="${PIPER_WS:-/home/jetson/Desktop/piper_ros_hamble/piper_ros}"
CAN_PORT="${CAN_PORT:-can1}"
START_CAM="${START_CAM:-1}"
CAM_BACKEND="${CAM_BACKEND:-ros}"     # ros=realsense2_camera color-only；pyrealsense2=Python color-only bridge
START_PIPER="${START_PIPER:-1}"
PIPER_BACKEND="${PIPER_BACKEND:-sdk}"   # sdk=本仓库轻量桥接；ros=agilex piper_single_ctrl
DRY_RUN="${DRY_RUN:-0}"
IMAGE_TOPIC="/cam_onarm/camera/color/image_raw"
PIPER_TOPIC="/end_pose"
CAM_SERIAL="${CAM_SERIAL:-}"   # 留空=自动枚举+交互选择；也可 CAM_SERIAL=xxxxxxxx ./run_handeye.sh
# 必须用系统 python3.10；conda(base) 的 python3.13 加载不了 rclpy 的 C 扩展（_rclpy_pybind11）
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
# GUI 默认屏蔽 ~/.local，避免用户目录里的 NumPy 2.x / pip OpenCV 破坏 ROS Humble 的 cv_bridge。
# 只作用于 GUI；piper_single_ctrl 通常需要 ~/.local 里的 piper_sdk。
GUI_PYTHONNOUSERSITE="${GUI_PYTHONNOUSERSITE:-1}"
if [ -d /usr/lib/aarch64-linux-gnu/qt5/plugins ]; then
  QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-/usr/lib/aarch64-linux-gnu/qt5/plugins}"
  export QT_QPA_PLATFORM_PLUGIN_PATH
fi

C_G=$'\033[32m'; C_Y=$'\033[33m'; C_R=$'\033[31m'; C_0=$'\033[0m'
info(){ printf "%s[info]%s  %s\n" "$C_G" "$C_0" "$*"; }
warn(){ printf "%s[warn]%s  %s\n" "$C_Y" "$C_0" "$*"; }
err (){ printf "%s[error]%s %s\n"  "$C_R" "$C_0" "$*" >&2; }

# --- 0. 硬清理：杀掉所有残留的 相机/piper/GUI，保证本次是干净的单实例 ---
# （本脚本进程 cmdline 是 "bash run_handeye.sh"，不含下面的模式串，pkill 不会杀到自己）
if [ "${NO_CLEAN:-0}" != "1" ] && [ "$DRY_RUN" != "1" ]; then
  info "清理已有的 相机/piper/GUI 实例..."
  pkill -9 -f realsense2_camera_node 2>/dev/null
  pkill -9 -f handeye_calibration_ros.realsense_py_bridge 2>/dev/null
  pkill -9 -f piper_single_ctrl 2>/dev/null
  pkill -9 -f handeye_calibration_ros.gui_app 2>/dev/null
  sleep 1
fi

# --- 1. source ---
if [ -f "$ROS_SETUP" ]; then source "$ROS_SETUP"; else err "未找到 $ROS_SETUP"; exit 1; fi
[ -f "$PIPER_WS/install/setup.bash" ] && source "$PIPER_WS/install/setup.bash"
[ -f "$SCRIPT_DIR/install/setup.bash" ] && source "$SCRIPT_DIR/install/setup.bash"

CHILD_PIDS=()
cleanup() {
  for pid in "${CHILD_PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    info "退出：停止子进程 $pid ..."
    pkill -P "$pid" 2>/dev/null
    kill "$pid" 2>/dev/null
  done
}
trap cleanup EXIT INT TERM

topic_exists() { ros2 topic list 2>/dev/null | grep -q -- "$1"; }
start_bg() {  # name <cmd...>
  local name="$1"; shift
  "$@" >/tmp/${name}_handeye.log 2>&1 &
  CHILD_PIDS+=("$!")
  info "$name 已后台启动 (pid $!，日志 /tmp/${name}_handeye.log)"
}
check_python_runtime() {
  PYTHONNOUSERSITE="$GUI_PYTHONNOUSERSITE" "$PYTHON_BIN" - <<'PY'
import importlib
import numpy as np

major = int(np.__version__.split(".", 1)[0])
if major >= 2:
    raise SystemExit(
        f"NumPy {np.__version__} ({np.__file__}) 与 ROS Humble cv_bridge 不兼容；"
        "请保持 PYTHONNOUSERSITE=1，或安装 NumPy 1.x / 重建 cv_bridge。"
    )

for name in ("rclpy", "cv_bridge", "PyQt5", "cv2"):
    importlib.import_module(name)

print(f"Python运行环境 OK: numpy {np.__version__} @ {np.__file__}")
PY
}

# --- 2. 等 ROS 发现机制就绪 ---
ros2 topic list >/dev/null 2>&1 || true
sleep 1

if ! python_runtime_msg="$(check_python_runtime 2>&1)"; then
  err "$python_runtime_msg"
  exit 1
fi
info "$python_runtime_msg"

if [ "$DRY_RUN" = "1" ]; then
  info "DRY_RUN=1：跳过 相机/piper/GUI 启动"
  info "相机在线?  $(topic_exists "$IMAGE_TOPIC" && echo 是 || echo 否)   piper在线?  $(topic_exists "$PIPER_TOPIC" && echo 是 || echo 否)"
  exit 0
fi

# 列出已连接的 RealSense 相机: "<serial>\t<product>"
detect_realsense() {
  if command -v rs-enumerate-devices >/dev/null 2>&1; then
    local rs_out
    rs_out=$(rs-enumerate-devices -s 2>/dev/null | awk '
      {
        line=$0
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
        if (line == "" || line ~ /^Device Name[[:space:]]+/) next
        n=split(line, parts, /[[:space:]][[:space:]]+/)
        if (n >= 3 && parts[2] != "") print parts[2] "\t" parts[1]
      }')
    if [ -n "$rs_out" ]; then
      printf '%s\n' "$rs_out"
      return
    fi
  fi

  while IFS= read -r line; do
    local bus dev ser prod
    bus=$(printf '%s' "$line" | awk '{print $2}')
    dev=$(printf '%s' "$line" | awk '{print $4}' | tr -d ':')
    prod=$(printf '%s' "$line" | cut -d' ' -f7-)
    ser=$(lsusb -s "$bus:$dev" -v 2>/dev/null | awk -F' +' '/iSerial/{print $4; exit}')
    [ -n "$ser" ] && printf '%s\t%s\n' "$ser" "$prod"
  done < <(lsusb 2>/dev/null | grep -iE "ID 8086:")
}

# 若 CAM_SERIAL 为空：自动选相机；多台时默认选第 1 个相机，不交互阻塞启动。
select_camera() {
  [ -n "$CAM_SERIAL" ] && return
  local cams=()
  while IFS=$'\t' read -r s p; do
    [ -n "$s" ] && cams+=("$s|$p")
  done < <(detect_realsense)
  if [ "${#cams[@]}" -eq 0 ]; then
    warn "未通过 lsusb 检测到 RealSense 相机（realsense2_camera 会尝试连任意一台）"
    return
  fi
  if [ "${#cams[@]}" -eq 1 ]; then
    CAM_SERIAL="${cams[0]%|*}"
    info "检测到 1 个相机: ${cams[0]#*|} (serial=$CAM_SERIAL)"
    return
  fi
  info "检测到 ${#cams[@]} 个 RealSense 相机，默认选第 1 个相机:"
  local i=1
  for c in "${cams[@]}"; do printf "  [%d] %s  (serial=%s)\n" "$i" "${c#*|}" "${c%|*}"; i=$((i+1)); done
  CAM_SERIAL="${cams[0]%|*}"
  info "已选: ${cams[0]}"
}

# --- 3. 相机 ---
if [ "$START_CAM" = "1" ]; then
  if topic_exists "$IMAGE_TOPIC"; then
    info "相机已在运行 ($IMAGE_TOPIC)，跳过"
  elif [ "$CAM_BACKEND" = "ros" ]; then
    if pgrep -f realsense2_camera_node >/dev/null 2>&1; then
      info "检测到已有 realsense2_camera_node 进程（你的机器人系统在管相机），跳过自动启动，避免抢 D435"
    elif ! ros2 pkg list 2>/dev/null | grep -qx "realsense2_camera"; then
      warn "未找到 realsense2_camera 包，无法自动启动相机 — 请先启动 D435，或用 CAM_BACKEND=pyrealsense2"
    else
      select_camera
      info "启动相机 (realsense2_camera color-only @ /cam_onarm, serial=${CAM_SERIAL:-自动}) ..."
      cat > /tmp/cam_onarm.yaml <<YAML
/**:
  ros__parameters:
    serial_no: "$CAM_SERIAL"
    camera_name: "camera"
    enable_color: true
    enable_depth: false
    align_depth.enable: false
    pointcloud.enable: false
    enable_infra1: false
    enable_infra2: false
    rgb_camera.color_profile: "640x480x30"
YAML
      start_bg cam_onarm ros2 run realsense2_camera realsense2_camera_node --ros-args \
          -r __ns:=/cam_onarm --params-file /tmp/cam_onarm.yaml
      info "等待相机就绪 ..."
      for i in $(seq 1 20); do topic_exists "$IMAGE_TOPIC" && break; sleep 1; done
      topic_exists "$IMAGE_TOPIC" && info "相机就绪 ✓" || warn "相机仍未发布 $IMAGE_TOPIC — 检查 USB 连接/序列号(CAM_SERIAL)/日志 /tmp/cam_onarm_handeye.log；也可试 CAM_BACKEND=pyrealsense2"
    fi
  elif [ "$CAM_BACKEND" = "pyrealsense2" ]; then
    select_camera
    if ! env -u PYTHONNOUSERSITE "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import pyrealsense2
PY
    then
      warn "未找到 pyrealsense2，无法启动 Python 相机 bridge；请安装 pyrealsense2 或用 CAM_BACKEND=ros"
    else
      info "启动相机 (pyrealsense2 color-only @ /cam_onarm, serial=${CAM_SERIAL:-自动}) ..."
      start_bg cam_onarm env -u PYTHONNOUSERSITE "$PYTHON_BIN" -m handeye_calibration_ros.realsense_py_bridge --ros-args \
          -p serial:="$CAM_SERIAL" \
          -p image_topic:="$IMAGE_TOPIC" \
          -p camera_info_topic:=/cam_onarm/camera/color/camera_info
      info "等待相机就绪 ..."
      for i in $(seq 1 20); do topic_exists "$IMAGE_TOPIC" && break; sleep 1; done
      if topic_exists "$IMAGE_TOPIC"; then
        info "pyrealsense2 相机就绪 ✓"
      else
        warn "pyrealsense2 仍未发布 $IMAGE_TOPIC — 检查 USB/序列号(CAM_SERIAL)/日志 /tmp/cam_onarm_handeye.log"
        tail -20 /tmp/cam_onarm_handeye.log 2>/dev/null
      fi
    fi
  else
    err "未知 CAM_BACKEND=$CAM_BACKEND（可选 ros/pyrealsense2）"
    exit 1
  fi
else
  info "START_CAM=0，跳过相机"
fi

# --- 4. piper ---
if [ "$START_PIPER" = "1" ]; then
  if topic_exists "$PIPER_TOPIC"; then
    info "piper 已在运行 ($PIPER_TOPIC)，跳过"
  elif [ "$PIPER_BACKEND" = "sdk" ]; then
    if pgrep -f piper_single_ctrl >/dev/null 2>&1; then
      warn "检测到 piper_single_ctrl 进程但没有 $PIPER_TOPIC 发布；停止失效进程后改用 SDK bridge"
      pkill -9 -f piper_single_ctrl 2>/dev/null
      sleep 1
    fi
    if ! env -u PYTHONNOUSERSITE "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import piper_sdk
PY
    then
      warn "未找到 piper_sdk，无法启动 SDK bridge；请安装 piper_sdk 或设置 PIPER_BACKEND=ros"
    else
      info "启动 piper SDK bridge (can_port=$CAN_PORT, auto_enable=true) ..."
      start_bg piper env -u PYTHONNOUSERSITE "$PYTHON_BIN" -m handeye_calibration_ros.piper_sdk_bridge --ros-args \
          -p can_port:="$CAN_PORT" -p auto_enable:=true -p joint_command_topic:=/joint_states
      for i in $(seq 1 10); do topic_exists "$PIPER_TOPIC" && break; sleep 1; done
      if topic_exists "$PIPER_TOPIC"; then
        info "piper SDK bridge 就绪 ✓"
      else
        warn "piper SDK bridge 仍未发布 $PIPER_TOPIC — 检查 CAN 口 $CAN_PORT / 日志 /tmp/piper_handeye.log"
        tail -20 /tmp/piper_handeye.log 2>/dev/null
      fi
    fi
  elif [ "$PIPER_BACKEND" = "ros" ]; then
    if pgrep -f piper_single_ctrl >/dev/null 2>&1; then
      info "检测到已有 piper_single_ctrl 进程（你的机器人系统在管机械臂），跳过自动启动"
    elif ! ros2 pkg list 2>/dev/null | grep -qx "piper"; then
      warn "未找到已构建的 piper 包，无法自动启动 piper"
    else
      info "启动 piper (piper_single_ctrl, can_port=$CAN_PORT, auto_enable=true) ..."
      start_bg piper env -u PYTHONNOUSERSITE ros2 run piper piper_single_ctrl --ros-args \
          -p can_port:="$CAN_PORT" -p auto_enable:=true \
          -r joint_ctrl_single:=/joint_states
      for i in $(seq 1 10); do topic_exists "$PIPER_TOPIC" && break; sleep 1; done
      if topic_exists "$PIPER_TOPIC"; then
        info "piper 就绪 ✓"
      else
        warn "piper 仍未发布 $PIPER_TOPIC — 检查：CAN 口 $CAN_PORT 是否 up（必要时先跑 piper 的 can_activate.sh）、机械臂是否上电"
        tail -6 /tmp/piper_handeye.log 2>/dev/null
      fi
    fi
  else
    err "未知 PIPER_BACKEND=$PIPER_BACKEND（可选 sdk/ros）"
    exit 1
  fi
else
  info "START_PIPER=0，跳过 piper"
fi

# --- 5. 检查图形显示 ---
if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
  warn "未检测到图形显示 (DISPLAY/WAYLAND_DISPLAY) — 请在桌面终端运行"
fi

# --- 6. 启动 GUI ---
# 避免重复开多个 GUI 窗口：先关掉已有的实例（pkill 不会杀自己，也不会杀本脚本）
if pgrep -f "handeye_calibration_ros.gui_app" >/dev/null 2>&1; then
  info "检测到已有 GUI 实例，先关闭它再启动新的..."
  pkill -9 -f "handeye_calibration_ros.gui_app" 2>/dev/null
  sleep 1
fi
cd "$SCRIPT_DIR"
info "启动手眼标定 GUI ...（Ctrl-C 退出并自动停止本脚本启动的 相机/piper）"
PYTHONNOUSERSITE="$GUI_PYTHONNOUSERSITE" "$PYTHON_BIN" -m handeye_calibration_ros.gui_app
