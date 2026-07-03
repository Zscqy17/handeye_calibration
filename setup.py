from setuptools import setup
import os
import glob
from glob import glob


package_name = 'handeye_calibration_ros'

setup(
    name=package_name,
    version='0.0.0',  
    packages=[package_name], 
    install_requires=['setuptools'],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    zip_safe=True,
    author='Handeye Calibration Maintainers',
    author_email='maintainer@example.com',
    description='Standalone ROS2 GUI for camera-robot hand-eye calibration',
    license='Apache 2.0',
    entry_points={
        'console_scripts': [
            'handeye_calibration = handeye_calibration_ros.handeye_calibration:main',
            'handeye_calibration_gui = handeye_calibration_ros.gui_app:main',
            'piper_sdk_bridge = handeye_calibration_ros.piper_sdk_bridge:main',
            'realsense_py_bridge = handeye_calibration_ros.realsense_py_bridge:main',
        ],
    }
)
