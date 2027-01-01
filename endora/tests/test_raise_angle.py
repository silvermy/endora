"""
tests/test_raise_angle.py

raise_elevation_min is the only angle a raise has to pass.

Until 1.9.224 the state machine checked a second one, snap_elevation_min
(0.70). The tracker had already asked for 0.85, so it never rejected anything —
but lowering raise_elevation_min below 0.70 on the debug page would have shown
"arm up" and silently never fired.
"""
import math

from cameras.arm_tracker import ArmTracker, ArmTrackerConfig
from core.state_machine import Gesture, GestureStateMachine, StateMachineConfig
from tests.test_flourish import H, SWEEP_UP, W, _pose


def _play(elevation, **tracker):
    """Sweep up to an arm at this elevation (sine of its angle) and hold it."""
    top = 90 + math.degrees(math.asin(elevation))
    tr = ArmTracker(ArmTrackerConfig(**tracker))
    sm = GestureStateMachine(StateMachineConfig())
    fired = []
    for i, ang in enumerate([a for a in SWEEP_UP if a < top] + [top] * 15):
        g = sm.tick(tr.classify(_pose(ang), W, H, None, now=i / 10), i / 10)
        if g is not None:
            fired.append(g)
    return fired


def test_an_arm_below_the_raise_angle_does_not_fire():
    assert _play(0.65) == []


def test_lowering_the_raise_angle_alone_lets_it_fire():
    assert _play(0.65, raise_elevation_min=0.55) == [Gesture.SNAP]


def test_an_arm_above_the_raise_angle_fires():
    assert _play(0.95) == [Gesture.SNAP]
