"""
tests/test_fixed_thresholds.py

The detection thresholds stopped being settings in 1.9.225, so the config class
defaults are what runs. Before that the analyser passed every one of them, and
a class default could disagree unnoticed: pose_visibility_min was 0.55 here
while every install ran 0.45.
"""
from dataclasses import asdict
from unittest.mock import MagicMock

from cameras.analyser import CameraAnalyser
from cameras.arm_tracker import ArmTrackerConfig
from config.settings import Settings
from core.state_machine import StateMachineConfig


def _entry(settings):
    a = CameraAnalyser(camera=MagicMock(), settings=settings,
                       on_candidate=MagicMock(), label="A")
    return a._make_person_entry(None, (0.0, 0.0), now=0.0)


def test_the_default_settings_run_the_class_defaults():
    e = _entry(Settings())
    assert asdict(e.arm_tracker.c) == asdict(ArmTrackerConfig())
    assert asdict(e.state_machine.c) == asdict(StateMachineConfig())


def test_what_is_still_a_setting_reaches_the_detector():
    s = Settings()
    s.raise_elevation_min, s.folded_nod_min_dip = 0.7, 0.3
    s.hold_duration_s, s.cooldown_s = 5.0, 1.0
    s.gesture_hold_enable = s.gesture_t_pose_enable = False
    e = _entry(s)
    assert e.arm_tracker.c.raise_elevation_min == 0.7
    assert e.arm_tracker.c.folded_nod_min_dip == 0.3
    assert not e.arm_tracker.c.detect_t_pose
    assert e.state_machine.c.hold_duration_s == 5.0
    assert e.state_machine.c.cooldown_s == 1.0
    assert not e.state_machine.c.enable_hold


def test_the_shipped_visibility_floor():
    assert ArmTrackerConfig().pose_visibility_min == 0.45
