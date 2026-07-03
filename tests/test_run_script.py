from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "run_handeye.sh"


def _script_text() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def test_run_script_isolates_user_site_packages_for_gui_by_default():
    text = _script_text()

    assert 'GUI_PYTHONNOUSERSITE="${GUI_PYTHONNOUSERSITE:-1}"' in text
    assert 'PYTHONNOUSERSITE="$GUI_PYTHONNOUSERSITE" "$PYTHON_BIN"' in text
    assert "export PYTHONNOUSERSITE" not in text


def test_run_script_allows_piper_to_import_user_site_sdk():
    text = _script_text()

    assert 'PIPER_BACKEND="${PIPER_BACKEND:-sdk}"' in text
    assert "env -u PYTHONNOUSERSITE" in text


def test_run_script_uses_sdk_piper_backend_by_default():
    text = _script_text()

    assert 'if [ "$PIPER_BACKEND" = "sdk" ]; then' in text
    assert "-m handeye_calibration_ros.piper_sdk_bridge" in text


def test_run_script_remaps_piper_joint_command_topic():
    text = _script_text()

    assert "-r joint_ctrl_single:=/joint_states" in text


def test_run_script_starts_realsense_ros_color_only_by_default():
    text = _script_text()

    assert 'CAM_BACKEND="${CAM_BACKEND:-ros}"' in text
    assert 'enable_color: true' in text
    assert 'enable_depth: false' in text
    assert 'align_depth.enable: false' in text
    assert 'depth_module.depth_profile' not in text


def test_run_script_has_pyrealsense2_camera_backend_with_user_site_enabled():
    text = _script_text()

    assert 'elif [ "$CAM_BACKEND" = "pyrealsense2" ]; then' in text
    assert "-m handeye_calibration_ros.realsense_py_bridge" in text
    assert 'start_bg cam_onarm env -u PYTHONNOUSERSITE "$PYTHON_BIN"' in text


def test_run_script_auto_selects_first_camera_without_prompt():
    text = _script_text()

    assert '默认选第 1 个相机' in text
    assert 'CAM_SERIAL="${cams[0]%|*}"' in text
    assert 'read -r -p "输入序号' not in text
