"""
tests/test_fast_raise.py

A raise faster than flourish_max_rate counts once the arm has stayed up.

At ten samples a second a quick raise can go from down to up between two of
them and read 21/s, like the keypoint jumps the limit is there for. Before
1.9.227 it was refused, and the person had to raise the arm again.

tests/fast_raise/ holds recordings from the deployed camera. intended_* were
labelled by the person, whose first raise was refused. jump_* never fired under
the limit and must not now; nobody labelled them, but the arm reads as up for
0.14 s at most before it is down again.
"""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from cameras.analyser import _sweep_meets_flourish
from cameras.arm_tracker import (
    ArmReading, ArmState, ArmTracker, ArmTrackerConfig, Side,
)
from core.state_machine import Gesture, GestureStateMachine, StateMachineConfig
from tests.fake_landmarks import SYNTHETIC_BODY, arm_down, right_arm_up_vertical
from tests.test_captured import _YOLOLandmarks

DIR = Path(__file__).parent / "fast_raise"


def _first_snap(path, **cfg):
    z = np.load(path, allow_pickle=True)
    w, h = int(z["frame_w"]), int(z["frame_h"])
    tr, sm = ArmTracker(ArmTrackerConfig()), GestureStateMachine(StateMachineConfig(**cfg))
    for k, t in zip(z["keypoints"], z["t_offsets"]):
        t = float(t)
        if sm.tick(tr.classify(_YOLOLandmarks(k, w, h), w, h, now=t), t) is Gesture.SNAP:
            return t
    return None


@pytest.mark.parametrize("path", sorted(DIR.glob("intended_*.npz")), ids=lambda p: p.stem)
def test_the_first_fast_raise_fires(path):
    before = _first_snap(path, flourish_fast_hold_s=1e9)     # the old rule
    assert _first_snap(path) < before - 1.0


@pytest.mark.parametrize("path", sorted(DIR.glob("jump_*.npz")), ids=lambda p: p.stem)
def test_a_jump_that_drops_back_does_not_fire(path):
    assert _first_snap(path) is None
    assert _first_snap(path, flourish_fast_hold_s=0.0) is not None, "proves nothing"


def _up(up_for_s, rate=21.0, climb=1.9):
    return ArmReading(state=ArmState.SINGLE_UP, raised_side=Side.RIGHT,
                      elevation=0.97, extension=0.95,
                      sweep_climb=climb, sweep_rate=rate, up_for_s=up_for_s)


def test_a_fast_raise_waits_without_reporting_a_miss():
    missed = []
    sm = GestureStateMachine(StateMachineConfig(),
                             on_near_miss=lambda g, why, r: missed.append(why))
    assert sm.tick(_up(0.05), 0.05) is None
    assert sm.tick(_up(0.10), 0.10) is None
    assert sm.tick(_up(0.15), 0.15) is Gesture.SNAP
    assert missed == []


def test_a_fast_raise_that_drops_back_is_reported_once():
    missed = []
    sm = GestureStateMachine(StateMachineConfig(),
                             on_near_miss=lambda g, why, r: missed.append(why))
    for i, up in enumerate((0.05, 0.10, 0.0, 0.0)):
        assert sm.tick(_up(up), i / 10) is None
    assert len(missed) == 1 and "no_flourish" in missed[0]


def test_staying_up_does_not_excuse_a_slow_or_small_raise():
    sm = GestureStateMachine(StateMachineConfig())
    assert sm.tick(_up(5.0, rate=0.3), 0.0) is None
    assert sm.tick(_up(5.0, climb=0.3), 0.1) is None


def test_the_chime_follows_the_same_rule():
    assert not _sweep_meets_flourish(_up(0.10), 0.60, 0.80)
    assert _sweep_meets_flourish(_up(0.15), 0.60, 0.80)


def test_up_for_s_counts_only_frames_that_show_the_arm_up():
    tr = ArmTracker(ArmTrackerConfig(**SYNTHETIC_BODY))
    up, down = right_arm_up_vertical(), arm_down()
    def see(lm, t):
        return tr.classify(lm, 1280, 720, now=t)
    see(up, 0.0); see(up, 0.1)
    assert see(up, 0.3).up_for_s == pytest.approx(0.3)
    held = see(down, 0.4)                       # still SINGLE_UP by hysteresis
    assert held.state is ArmState.SINGLE_UP and held.up_for_s == 0.0
    assert see(up, 0.5).up_for_s == 0.0         # the run starts again
    assert see(up, 0.6).up_for_s == pytest.approx(0.1)
    assert see(up, 1.8).up_for_s == 0.0         # unseen too long: a new raise


def test_the_shipped_hold():
    assert dataclasses.asdict(StateMachineConfig())["flourish_fast_hold_s"] == 0.15
