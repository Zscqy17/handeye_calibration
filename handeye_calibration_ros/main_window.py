#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PyQt5 main window for hand-eye calibration (D435 + Piper).

Dark "instrument console": graphite panels, monospace data, and an axis-triad
color system (X red / Y green / Z blue) matching the RGB axes drawn on the
ChArUco board in the live feed. See the plan's Visual Design System."""
import os
import json
import datetime
import numpy as np
import cv2
from PyQt5 import QtCore, QtGui, QtWidgets


# Axis-triad color system (matches cv2.aruco.drawAxis on the live feed).
X, Y, Z = '#FF5B5B', '#5BD66C', '#4D9CFF'


DARK_QSS = """
QMainWindow, QWidget { background: #15181D; color: #E6E9EE;
  font-family: "DejaVu Sans","Noto Sans","Arial"; font-size: 10pt; }
QFrame#panel, QFrame#card { background: #1E232B; border: 1px solid #333B45; border-radius: 8px; }
QLabel { color: #E6E9EE; }
QLabel#title { font-size: 13pt; font-weight: 600; }
QLabel#caption, QLabel#hint { color: #8A94A3; font-size: 9pt; }
QLabel#section { color: #8A94A3; font-size: 9pt; font-weight: 600;
  border: none; border-bottom: 1px solid #333B45; }
QLabel#mono, QLabel#data { font-family: "DejaVu Sans Mono","JetBrains Mono","monospace"; }
QLabel#chip { font-family: "DejaVu Sans Mono","monospace"; color: #8A94A3; font-size: 9pt; }
QLabel#chipOn { font-family: "DejaVu Sans Mono","monospace"; color: #5BD66C; font-size: 9pt; }
QLabel#chipOff { font-family: "DejaVu Sans Mono","monospace"; color: #FF5B5B; font-size: 9pt; }
QLabel#viewport { background: #000000; color: #8A94A3; border: 1px solid #333B45; border-radius: 6px; }
QScrollArea { background: #1E232B; border: none; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
  background: #272D36; color: #E6E9EE; border: 1px solid #333B45;
  border-radius: 4px; padding: 4px 6px;
  font-family: "DejaVu Sans Mono","monospace"; font-size: 9pt; }
QComboBox QAbstractItemView { background: #272D36; color: #E6E9EE;
  selection-background-color: #4D9CFF; border: 1px solid #333B45; }
QPushButton {
  background: #272D36; color: #E6E9EE; border: 1px solid #333B45;
  border-radius: 4px; padding: 6px 14px; font-weight: 500; }
QPushButton:hover { background: #333B45; }
QPushButton:pressed { background: #15181D; }
QPushButton#primary { background: #4D9CFF; color: #0E1116; border: none; font-weight: 600; }
QPushButton#primary:hover { background: #6BB0FF; }
QPushButton#modeIn, QPushButton#modeOut { background: #272D36; }
QPushButton#modeIn:checked, QPushButton#modeOut:checked { background: #4D9CFF; color: #0E1116; border: none; font-weight: 600; }
QPlainTextEdit#result { background: #15181D; color: #E6E9EE; border: 1px solid #333B45;
  border-radius: 6px; font-family: "DejaVu Sans Mono","monospace"; font-size: 10pt; }
QStatusBar { background: #1E232B; color: #8A94A3; }
QStatusBar QLabel { color: #8A94A3; }
"""


class SignalBridge(QtCore.QObject):
    frame_signal = QtCore.pyqtSignal(np.ndarray)
    status_signal = QtCore.pyqtSignal(dict)
    result_signal = QtCore.pyqtSignal(object)
    auto_status_signal = QtCore.pyqtSignal(dict)
    base_result_signal = QtCore.pyqtSignal(object)


def _axis_row(x, y, z, fmt='{:+.4f}'):
    """Rich-text axis-colored readout X / Y / Z."""
    return (f'<span style="color:{X}">X</span> {fmt.format(x)}&nbsp;&nbsp;'
            f'<span style="color:{Y}">Y</span> {fmt.format(y)}&nbsp;&nbsp;'
            f'<span style="color:{Z}">Z</span> {fmt.format(z)}')


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self._result_pose = None
        self.bridge = SignalBridge()
        # node calls on_frame(frame, live_pose) with 2 args; frame_signal carries
        # only the frame (live_pose is delivered via status_signal). Adapt here.
        node.on_frame = lambda frame, live_pose: self.bridge.frame_signal.emit(frame)
        node.on_status = self.bridge.status_signal.emit
        node.on_result = self.bridge.result_signal.emit
        node.on_auto_status = self.bridge.auto_status_signal.emit
        node.on_base_result = self.bridge.base_result_signal.emit
        self.bridge.frame_signal.connect(self._update_frame)
        self.bridge.status_signal.connect(self._update_status)
        self.bridge.result_signal.connect(self._update_result)
        self.bridge.auto_status_signal.connect(self._update_auto_status)
        self.bridge.base_result_signal.connect(self._update_base_result)

        self._build_ui()
        self._load_form_from_node()
        self._update_mode_hint()
        self.setWindowTitle('手眼标定 — D435 × Piper')
        self.setStyleSheet(DARK_QSS)
        self.resize(1180, 760)

    # ---------- UI construction ----------
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        # top bar
        top = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel('手眼标定 · D435 × Piper')
        title.setObjectName('title')
        self.live_badge = QtWidgets.QLabel('○ 等待图像')
        self.live_badge.setObjectName('caption')
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(self.live_badge)
        outer.addLayout(top)

        # middle: left viewport panel + right control rail
        middle = QtWidgets.QHBoxLayout()
        middle.setSpacing(10)

        # --- left panel ---
        left = QtWidgets.QFrame(); left.setObjectName('panel')
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(10, 10, 10, 10); ll.setSpacing(8)
        self.video_label = QtWidgets.QLabel('等待图像…')
        self.video_label.setObjectName('viewport')
        self.video_label.setMinimumSize(600, 320)
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        ll.addWidget(self.video_label, 1)
        self.live_t_label = QtWidgets.QLabel('t (m)  —'); self.live_t_label.setObjectName('data')
        self.live_rpy_label = QtWidgets.QLabel('RPY (rad)  —'); self.live_rpy_label.setObjectName('data')
        ll.addWidget(self.live_t_label)
        ll.addWidget(self.live_rpy_label)
        chips = QtWidgets.QHBoxLayout()
        self.chip_image = QtWidgets.QLabel('图像 ●'); self.chip_image.setObjectName('chipOff')
        self.chip_caminfo = QtWidgets.QLabel('内参 ●'); self.chip_caminfo.setObjectName('chipOff')
        self.chip_piper = QtWidgets.QLabel('piper ●'); self.chip_piper.setObjectName('chipOff')
        self.chip_board = QtWidgets.QLabel('标定板 ●'); self.chip_board.setObjectName('chipOff')
        for c in (self.chip_image, self.chip_caminfo, self.chip_piper, self.chip_board):
            chips.addWidget(c)
        chips.addStretch(1)
        self.count_label = QtWidgets.QLabel('已采集 0 / 10'); self.count_label.setObjectName('data')
        chips.addWidget(self.count_label)
        ll.addLayout(chips)
        btns = QtWidgets.QHBoxLayout()
        self.collect_btn = QtWidgets.QPushButton('采集样本'); self.collect_btn.setObjectName('primary')
        self.del_btn = QtWidgets.QPushButton('删除')
        self.compute_btn = QtWidgets.QPushButton('计算')
        self.reset_btn = QtWidgets.QPushButton('重置')
        self.collect_btn.clicked.connect(self._on_collect)
        self.del_btn.clicked.connect(self._on_delete)
        self.compute_btn.clicked.connect(self._on_compute)
        self.reset_btn.clicked.connect(self._on_reset)
        for b in (self.collect_btn, self.del_btn, self.compute_btn, self.reset_btn):
            btns.addWidget(b)
        ll.addLayout(btns)
        middle.addWidget(left, 3)

        # --- right control rail ---
        right = QtWidgets.QFrame(); right.setObjectName('panel')
        right_outer = QtWidgets.QVBoxLayout(right)
        right_outer.setContentsMargins(0, 0, 0, 0)
        right_outer.setSpacing(0)
        self.control_scroll = QtWidgets.QScrollArea()
        self.control_scroll.setWidgetResizable(True)
        self.control_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.control_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        control_content = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(control_content)
        rl.setContentsMargins(10, 10, 10, 10); rl.setSpacing(6)
        self.control_scroll.setWidget(control_content)
        right_outer.addWidget(self.control_scroll)

        rl.addWidget(self._section('标定模式'))
        mode_row = QtWidgets.QHBoxLayout()
        self.mode_in_btn = QtWidgets.QPushButton('眼在手上'); self.mode_in_btn.setObjectName('modeIn')
        self.mode_out_btn = QtWidgets.QPushButton('眼在手外'); self.mode_out_btn.setObjectName('modeOut')
        self.mode_in_btn.setCheckable(True); self.mode_out_btn.setCheckable(True)
        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_group.addButton(self.mode_in_btn); self.mode_group.addButton(self.mode_out_btn)
        self.mode_in_btn.setChecked(True)
        self.mode_in_btn.toggled.connect(lambda *_: self._update_mode_hint())
        mode_row.addWidget(self.mode_in_btn); mode_row.addWidget(self.mode_out_btn)
        rl.addLayout(mode_row)
        self.mode_hint = QtWidgets.QLabel(''); self.mode_hint.setObjectName('hint')
        self.mode_hint.setWordWrap(True)
        rl.addWidget(self.mode_hint)

        rl.addWidget(self._section('相机选择'))
        self.cam_combo = QtWidgets.QComboBox()
        self._populate_cam_combo()
        cam_row = QtWidgets.QHBoxLayout()
        cam_row.addWidget(self.cam_combo, 1)
        self.cam_switch_btn = QtWidgets.QPushButton('切换相机')
        self.cam_switch_btn.clicked.connect(self._on_switch_camera)
        cam_row.addWidget(self.cam_switch_btn)
        cam_w = QtWidgets.QWidget(); cam_w.setLayout(cam_row)
        rl.addWidget(cam_w)

        rl.addWidget(self._section('标定板 / 采集参数'))
        form = QtWidgets.QFormLayout()
        self.min_num_spin = self._spin(5, 1000, 10)
        form.addRow('采集组数 min_num', self.min_num_spin)
        self.min_charuco_corners_spin = self._spin(4, 500, 30)
        form.addRow('采样最少角点', self.min_charuco_corners_spin)
        self.min_charuco_coverage_spin = self._dspin(0.0, 1.0, 0.08, 3)
        form.addRow('采样最小覆盖率', self.min_charuco_coverage_spin)
        self.squares_x_spin = self._spin(1, 60, 14)
        form.addRow('棋盘横向格数', self.squares_x_spin)
        self.squares_y_spin = self._spin(1, 60, 9)
        form.addRow('棋盘纵向格数', self.squares_y_spin)
        self.square_len_spin = self._dspin(0.001, 1.0, 0.020, 4)
        form.addRow('方格边长 (m)', self.square_len_spin)
        self.marker_len_spin = self._dspin(0.001, 1.0, 0.015, 4)
        form.addRow('ArUco码边长 (m)', self.marker_len_spin)
        self.dict_combo = QtWidgets.QComboBox()
        for name in ['DICT_5X5_100', 'DICT_4X4_50', 'DICT_6X6_250', 'DICT_7X7_250', 'DICT_ARUCO_ORIGINAL']:
            self.dict_combo.addItem(name)
        form.addRow('ArUco 字典', self.dict_combo)
        rl.addLayout(form)

        rl.addWidget(self._section('ROS 话题'))
        tform = QtWidgets.QFormLayout()
        self.image_topic_edit = QtWidgets.QLineEdit(); tform.addRow('图像 image', self.image_topic_edit)
        self.caminfo_topic_edit = QtWidgets.QLineEdit(); tform.addRow('内参 camera_info', self.caminfo_topic_edit)
        self.piper_topic_edit = QtWidgets.QLineEdit(); tform.addRow('piper 末端位姿', self.piper_topic_edit)
        self.save_path_edit = QtWidgets.QLineEdit(); tform.addRow('结果保存路径', self.save_path_edit)
        rl.addLayout(tform)

        rl.addWidget(self._section('自动标定'))
        auto_btns1 = QtWidgets.QHBoxLayout()
        self.auto_record_btn = QtWidgets.QPushButton('记录当前点')
        self.auto_delete_btn = QtWidgets.QPushButton('删除点')
        auto_btns1.addWidget(self.auto_record_btn)
        auto_btns1.addWidget(self.auto_delete_btn)
        rl.addLayout(auto_btns1)

        auto_btns2 = QtWidgets.QHBoxLayout()
        self.auto_save_btn = QtWidgets.QPushButton('保存点位 JSON')
        self.auto_load_btn = QtWidgets.QPushButton('加载点位 JSON')
        auto_btns2.addWidget(self.auto_save_btn)
        auto_btns2.addWidget(self.auto_load_btn)
        rl.addLayout(auto_btns2)

        auto_btns3 = QtWidgets.QHBoxLayout()
        self.auto_run_btn = QtWidgets.QPushButton('一键标定')
        self.auto_run_btn.setObjectName('primary')
        self.auto_stop_btn = QtWidgets.QPushButton('停止')
        auto_btns3.addWidget(self.auto_run_btn)
        auto_btns3.addWidget(self.auto_stop_btn)
        rl.addLayout(auto_btns3)

        self.zero_refresh_btn = QtWidgets.QPushButton('移动到 joints=0 并刷新')
        rl.addWidget(self.zero_refresh_btn)
        self.auto_count_label = QtWidgets.QLabel('自动点位 0 / 10')
        self.auto_count_label.setObjectName('data')
        self.auto_status_label = QtWidgets.QLabel('自动标定空闲')
        self.auto_status_label.setObjectName('hint')
        self.auto_status_label.setWordWrap(True)
        rl.addWidget(self.auto_count_label)
        rl.addWidget(self.auto_status_label)

        self.auto_record_btn.clicked.connect(self._on_auto_record)
        self.auto_delete_btn.clicked.connect(self._on_auto_delete)
        self.auto_save_btn.clicked.connect(self._on_auto_save)
        self.auto_load_btn.clicked.connect(self._on_auto_load)
        self.auto_run_btn.clicked.connect(self._on_auto_run)
        self.auto_stop_btn.clicked.connect(self._on_auto_stop)
        self.zero_refresh_btn.clicked.connect(self._on_zero_refresh)

        self.apply_btn = QtWidgets.QPushButton('应用参数'); self.apply_btn.setObjectName('primary')
        self.apply_btn.clicked.connect(self._on_apply)
        rl.addWidget(self.apply_btn)
        rl.addStretch(1)
        middle.addWidget(right, 2)
        outer.addLayout(middle, 1)

        # --- bottom result console ---
        bottom = QtWidgets.QFrame(); bottom.setObjectName('card')
        bl = QtWidgets.QVBoxLayout(bottom)
        bl.setContentsMargins(12, 10, 12, 10); bl.setSpacing(6)
        head = QtWidgets.QHBoxLayout()
        self.result_title = QtWidgets.QLabel('标定结果 · 相机坐标位置'); self.result_title.setObjectName('title')
        head.addWidget(self.result_title)
        head.addStretch(1)
        self.save_btn = QtWidgets.QPushButton('保存为 JSON')
        self.copy_btn = QtWidgets.QPushButton('复制结果')
        self.save_btn.clicked.connect(self._on_save)
        self.copy_btn.clicked.connect(self._on_copy)
        head.addWidget(self.save_btn); head.addWidget(self.copy_btn)
        bl.addLayout(head)
        self.result_t_label = QtWidgets.QLabel('平移 (m)  —'); self.result_t_label.setObjectName('mono')
        bl.addWidget(self.result_t_label)
        self.result_edit = QtWidgets.QPlainTextEdit(); self.result_edit.setObjectName('result')
        self.result_edit.setReadOnly(True); self.result_edit.setMinimumHeight(110)
        self.result_edit.setPlaceholderText('采集足够样本后点「计算」，结果会显示在这里。')
        bl.addWidget(self.result_edit)
        outer.addWidget(bottom)

    @staticmethod
    def _section(text):
        lbl = QtWidgets.QLabel(text); lbl.setObjectName('section'); return lbl

    @staticmethod
    def _spin(lo, hi, val):
        s = QtWidgets.QSpinBox(); s.setRange(lo, hi); s.setValue(val); return s

    @staticmethod
    def _dspin(lo, hi, val, dec):
        s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi)
        s.setSingleStep(0.001); s.setDecimals(dec); s.setValue(val); return s

    def _update_mode_hint(self):
        if self.mode_in_btn.isChecked():
            self.mode_hint.setText('相机装在机械臂末端，标定板平放在桌面。移动机械臂让相机看到标定板。')
        else:
            self.mode_hint.setText('相机固定在外部，标定板装在机械臂末端。移动机械臂让相机看到标定板。')

    def _load_form_from_node(self):
        n = self.node
        (self.mode_in_btn if n.mode == 'eye_in_hand' else self.mode_out_btn).setChecked(True)
        self.min_num_spin.setValue(n.min_num)
        self.min_charuco_corners_spin.setValue(getattr(n, 'min_charuco_corners', 30))
        self.min_charuco_coverage_spin.setValue(getattr(n, 'min_charuco_coverage', 0.08))
        self.squares_x_spin.setValue(n.squares_x)
        self.squares_y_spin.setValue(n.squares_y)
        self.square_len_spin.setValue(n.square_length)
        self.marker_len_spin.setValue(n.marker_length)
        idx = self.dict_combo.findText(n.aruco_dict_name)
        self.dict_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.image_topic_edit.setText(n.image_topic)
        self.caminfo_topic_edit.setText(n.camera_info_topic)
        self.piper_topic_edit.setText(n.piper_topic)
        self.save_path_edit.setText(n.result_save_path)

    # ---------- camera selection ----------
    def _populate_cam_combo(self):
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        try:
            cams = self.node.enumerate_cameras()
        except Exception:
            cams = []
        if not cams:
            self.cam_combo.addItem('（未检测到 RealSense 相机）', '')
            return
        for serial, prod in cams:
            self.cam_combo.addItem(f'{prod}  ({serial})', serial)
        # if the node knows the current serial, select it
        if getattr(self.node, 'camera_serial', ''):
            for i in range(self.cam_combo.count()):
                if self.cam_combo.itemData(i) == self.node.camera_serial:
                    self.cam_combo.setCurrentIndex(i)
                    break
        self.cam_combo.blockSignals(False)

    def _on_switch_camera(self):
        serial = self.cam_combo.currentData()
        if not serial:
            self._flash(False, '没有可选的相机'); return
        self._flash(True, f'正在切换到 {serial} …')
        QtWidgets.QApplication.processEvents()
        ok, msg = self.node.relaunch_camera(serial)
        self._flash(ok, msg)

    # ---------- parameter apply ----------
    def _on_apply(self):
        mode = 'eye_in_hand' if self.mode_in_btn.isChecked() else 'eye_to_hand'
        self.node.apply_params(
            mode=mode,
            min_num=int(self.min_num_spin.value()),
            min_charuco_corners=int(self.min_charuco_corners_spin.value()),
            min_charuco_coverage=float(self.min_charuco_coverage_spin.value()),
            squares_x=int(self.squares_x_spin.value()),
            squares_y=int(self.squares_y_spin.value()),
            square_length=float(self.square_len_spin.value()),
            marker_length=float(self.marker_len_spin.value()),
            aruco_dict=self.dict_combo.currentText(),
            image_topic=self.image_topic_edit.text().strip(),
            camera_info_topic=self.caminfo_topic_edit.text().strip(),
            piper_topic=self.piper_topic_edit.text().strip(),
            result_save_path=self.save_path_edit.text().strip(),
        )
        self._flash(True, '参数已应用')

    # ---------- automatic calibration ops ----------
    def _waypoint_path(self):
        path = self.node.result_save_path or './result'
        os.makedirs(path, exist_ok=True)
        return os.path.join(path, 'auto_calibration_waypoints.json')

    def _on_auto_record(self):
        ok, msg = self.node.record_auto_waypoint()
        self._flash(ok, msg)

    def _on_auto_delete(self):
        ok, msg = self.node.remove_last_auto_waypoint()
        self._flash(ok, msg)

    def _on_auto_save(self):
        ok, msg = self.node.save_auto_waypoints(self._waypoint_path())
        self._flash(ok, msg)

    def _on_auto_load(self):
        ok, msg = self.node.load_auto_waypoints(self._waypoint_path())
        self._flash(ok, msg)

    def _on_auto_run(self):
        ok, msg = self.node.start_auto_calibration()
        self._flash(ok, msg)

    def _on_auto_stop(self):
        ok, msg = self.node.stop_auto_calibration()
        self._flash(ok, msg)

    def _on_zero_refresh(self):
        ok, msg = self.node.publish_zero_joint_command()
        self._flash(ok, msg)
        if ok:
            QtCore.QTimer.singleShot(1200, self._refresh_base_after_zero)

    def _refresh_base_after_zero(self):
        ok, msg = self.node.refresh_base_result()
        self._flash(ok, msg)

    # ---------- sample ops ----------
    def _on_collect(self):
        ok, msg = self.node.collect_sample()
        self._flash(ok, msg)

    def _on_delete(self):
        ok, msg = self.node.remove_last_sample()
        self._flash(ok, msg)

    def _on_reset(self):
        self.node.reset_samples()
        self.result_edit.clear()
        self.result_t_label.setText('平移 (m)  —')
        self._result_pose = None
        self._flash(True, '已重置')

    def _on_compute(self):
        ok, msg = self.node.compute()
        if not ok:
            self._flash(False, msg)
        # success path: result arrives via result_signal -> _update_result

    def _flash(self, ok, msg):
        self.statusBar().showMessage(('✓ ' if ok else '✗ ') + str(msg), 3000)

    # ---------- signal slots (run on GUI thread) ----------
    def _update_frame(self, frame_bgr):
        self.live_badge.setText('● 实时')
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    def _set_chip(self, label, on):
        label.setObjectName('chipOn' if on else 'chipOff')
        label.style().unpolish(label)
        label.style().polish(label)

    def _update_status(self, status):
        self._set_chip(self.chip_image, bool(status.get('image_ok')))
        self._set_chip(self.chip_caminfo, bool(status.get('cam_info_ok')))
        self._set_chip(self.chip_piper, bool(status.get('piper_fresh')))
        self._set_chip(self.chip_board, bool(status.get('board_ok')))
        self.count_label.setText(f"已采集 {status.get('collected', 0)} / {status.get('min_num', '?')}")
        lp = status.get('live_pose')
        if lp is not None:
            t = lp.translation; rpy = lp.rpy
            self.live_t_label.setText('t (m)  ' + _axis_row(t[0], t[1], t[2], '{:+.3f}'))
            self.live_rpy_label.setText('RPY (rad)  ' + _axis_row(rpy[0], rpy[1], rpy[2], '{:+.2f}'))
        else:
            self.live_t_label.setText('t (m)  —')
            self.live_rpy_label.setText('RPY (rad)  —')

    def _update_auto_status(self, status):
        count = status.get('waypoint_count', 0)
        min_num = status.get('min_num', '?')
        self.auto_count_label.setText(f'自动点位 {count} / {min_num}')
        msg = status.get('message', '')
        if 'max_joint_error' in status:
            msg = f'{msg} | 最大关节误差 {status["max_joint_error"]:.4f} rad'
        self.auto_status_label.setText(msg or '自动标定空闲')

    def _update_result(self, pose):
        if pose is None:
            return
        self._result_pose = pose
        ref = '末端坐标系' if self.node.mode == 'eye_in_hand' else '基座坐标系'
        self.result_title.setText(f'标定结果 · 相机坐标位置（{ref}）')
        t = pose.translation; q = pose.quaternion; rpy = pose.rpy
        self.result_t_label.setText('平移 (m)  ' + _axis_row(t[0], t[1], t[2]))
        lines = [
            f'四元数 (xyzw) : [{q[0]:+.5f}, {q[1]:+.5f}, {q[2]:+.5f}, {q[3]:+.5f}]',
            f'RPY (rad)    : [{rpy[0]:+.5f}, {rpy[1]:+.5f}, {rpy[2]:+.5f}]',
            '4x4 齐次矩阵 :',
        ]
        for row in pose.matrix4:
            lines.append('  ' + '  '.join(f'{v:8.4f}' for v in row))
        lines.extend(self._quality_summary_lines())
        self.result_edit.setPlainText('\n'.join(lines))
        self._flash(True, '标定完成')

    def _update_base_result(self, pose):
        if pose is None:
            return
        t = pose.translation
        rpy = pose.rpy
        text = self._result_text_without_base()
        base_lines = [
            '',
            '相机 @ base:',
            f'  平移 (m): [{t[0]:+.5f}, {t[1]:+.5f}, {t[2]:+.5f}]',
            f'  RPY (rad): [{rpy[0]:+.5f}, {rpy[1]:+.5f}, {rpy[2]:+.5f}]',
        ]
        prefix = '\n' if text and not text.endswith('\n') else ''
        self.result_edit.setPlainText(text + prefix + '\n'.join(base_lines))

    def _result_text_without_base(self):
        text = self.result_edit.toPlainText()
        for marker in ('\n相机 @ base:', '相机 @ base:'):
            index = text.find(marker)
            if index >= 0:
                return text[:index].rstrip()
        return text

    def _quality_summary_lines(self):
        try:
            report = self.node.build_calibration_report()
        except Exception:
            return []
        reproj = report.get('quality', {}).get('pixel_reprojection', {})
        if not reproj.get('available'):
            reason = reproj.get('reason', '不可用')
            return ['', f'质量评估: 像素重投影不可用 ({reason})']
        lines = [
            '',
            '质量评估 · 像素级重投影:',
            f"  RMS/mean/max/p95 (px): "
            f"{reproj.get('rms_px', 0.0):.3f} / "
            f"{reproj.get('mean_px', 0.0):.3f} / "
            f"{reproj.get('max_px', 0.0):.3f} / "
            f"{reproj.get('p95_px', 0.0):.3f}",
            f"  样本/角点: {reproj.get('sample_count', 0)} / {reproj.get('point_count', 0)}",
        ]
        refinement = report.get('refinement', {})
        if refinement.get('available') and refinement.get('accepted'):
            initial = refinement.get('initial_quality', {}).get('pixel_reprojection', {})
            refined = refinement.get('refined_quality', {}).get('pixel_reprojection', {})
            delta = refinement.get('delta', {})
            initial_rms = initial.get('rms_px')
            refined_rms = refined.get('rms_px')
            translation_mm = float(delta.get('translation_norm_m', 0.0)) * 1000.0
            rotation_deg = float(delta.get('rotation_angle_rad', 0.0)) * 180.0 / np.pi
            if initial_rms is not None and refined_rms is not None:
                lines.extend([
                    '重投影优化: 已采用优化结果',
                    f'  RMS: {initial_rms:.3f} -> {refined_rms:.3f} px',
                    f'  手眼变化: {translation_mm:.2f} mm / {rotation_deg:.3f} deg',
                ])
        elif refinement.get('available') is False:
            reason = refinement.get('reason')
            if reason:
                lines.append(f'重投影优化: 未执行 ({reason})')
        sample_filter = report.get('sample_filter', {})
        if sample_filter.get('available'):
            total_samples = sample_filter.get('total_samples', 0)
            drop_count = sample_filter.get('drop_count', 0)
            lines.append(f'自动剔除样本: {drop_count}/{total_samples}')
            lines.append('逐样本 RMS (px/角点):')
            for sample in sample_filter.get('per_sample', []):
                rms_px = sample.get('rms_px')
                point_count = sample.get('point_count', 0)
                if rms_px is None:
                    rms_text = '—'
                else:
                    rms_text = f'{float(rms_px):.3f}'
                suffix = '' if sample.get('used_in_final', True) else ' 剔除'
                lines.append(
                    f"  P{int(sample.get('display_index', 0)):02d}: "
                    f"{rms_text} / {point_count}{suffix}"
                )
        return lines

    # ---------- result save / copy ----------
    def _result_dict(self):
        pose = self._result_pose
        if pose is None:
            return None
        if hasattr(self.node, 'build_calibration_report'):
            try:
                return self.node.build_calibration_report()
            except Exception:
                pass
        return dict(position=pose.position, orientation=pose.quaternion, rpy=pose.rpy)

    def _on_save(self):
        result = self._result_dict()
        if result is None:
            self._flash(False, '无可保存结果'); return
        path = self.node.result_save_path
        os.makedirs(path, exist_ok=True)
        name = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        full = os.path.join(path, f'{name}_calibration.json')
        with open(full, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write('\n')
        self._flash(True, f'已保存 {full}')

    def _on_copy(self):
        result = self._result_dict()
        if result is None:
            self._flash(False, '无可复制结果'); return
        QtWidgets.QApplication.clipboard().setText(json.dumps(result, ensure_ascii=False, indent=2))
        self._flash(True, '已复制到剪贴板')
