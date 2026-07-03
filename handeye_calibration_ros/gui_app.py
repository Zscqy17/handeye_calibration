#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Entry point: ROS node + PyQt5 window + background rclpy.spin thread."""
import sys
import threading
import rclpy
from PyQt5 import QtWidgets

from handeye_calibration_ros.handeye_node import HandEyeCalibNode
from handeye_calibration_ros.main_window import MainWindow


def main(args=None):
    rclpy.init(args=args)
    node = HandEyeCalibNode()

    # Spin via an executor so shutdown() can stop the background spin thread
    # cleanly before the node is destroyed (avoids an rclpy teardown race that
    # core-dumps when destroy_node() runs while spin() is still active).
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow(node)
    window.show()

    try:
        exit_code = app.exec_()
    finally:
        node.stop_auto_calibration()
        executor.shutdown()
        spin_thread.join(timeout=2.0)
        node.stop_camera()
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
