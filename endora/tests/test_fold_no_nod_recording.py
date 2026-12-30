"""
tests/test_fold_no_nod_recording.py

A fold that ends without the nod it was waiting for saves a recording.

On 2026-11-01 seated Jeannies registered the fold but never the nod — over a
hundred "no nod yet" lines at 0.00-0.03 shoulder widths — and none could be
studied, because recordings were saved only when a gesture fired or a nod
was decided.
"""
from unittest.mock import MagicMock, patch

import numpy as np

from cameras.analyser import CameraAnalyser, _NO_NOD_SAVE_GAP_S, _draw_debug
from cameras.arm_tracker import ArmReading, ArmState
from config.settings import Settings
from core.state_machine import Gesture


def _setup(waiting=True):
    a = CameraAnalyser(camera=MagicMock(), settings=Settings(),
                       on_candidate=MagicMock(), label="A")
    a._recorder = MagicMock()
    a._match_persons([(None, (400.0, 300.0), True, True)], 640, 480, now=0.0)
    entry = next(iter(a._persons.values()))
    entry.state_machine._sustain.nod_wait_logged = waiting
    return a, entry


FOLDED = ArmReading(state=ArmState.FOLDED_ARMS, nod_dip=0.02)
DOWN = ArmReading(state=ArmState.DOWN)


def _run(a, entry, frames):
    for t, reading, gesture in frames:
        a._record_fold_without_nod(entry, 0, reading, gesture, t)


def test_a_fold_that_ends_without_a_nod_is_saved_once_it_is_over():
    a, e = _setup()
    _run(a, e, [(1.0, FOLDED, None), (1.1, DOWN, None), (1.5, DOWN, None)])
    a._recorder.save.assert_not_called()          # within sustain_gap_s
    _run(a, e, [(2.0, DOWN, None), (2.1, DOWN, None)])
    a._recorder.save.assert_called_once()
    kw = a._recorder.save.call_args.kwargs
    assert kw["gesture_name"] == "MANUAL"
    assert kw["label"] == "A_fold_no_nod_pid0"
    assert "largest dip 0.02" in kw["note"]


def test_the_peak_dip_is_logged_when_the_fold_ends(caplog):
    # The no_nod line prints as the fold begins, before any nod: on 2026-11-03
    # it read 0.02 through a fold whose nods had measured far more.
    import logging
    a, e = _setup()
    peak = ArmReading(state=ArmState.FOLDED_ARMS, nod_dip=0.17)
    with caplog.at_level(logging.INFO):
        _run(a, e, [(1.0, FOLDED, None), (1.5, peak, None), (3.0, DOWN, None)])
    assert any("fold ended without a nod: largest dip 0.17" in r.getMessage()
               and "need 0.20" in r.getMessage() for r in caplog.records)


def test_the_overlay_shows_the_nod_during_a_fold():
    frame = np.zeros((640, 1280, 3), dtype=np.uint8)
    reading = ArmReading(state=ArmState.FOLDED_ARMS, nodded=True, nod_dip=0.33)
    with patch("cameras.analyser.cv2.putText") as put:
        _draw_debug(frame, [], None, reading, None)
    assert any("nod: Y  dip 0.33" in str(c.args[1]) for c in put.call_args_list)


def test_a_fold_that_fires_is_not_saved():
    a, e = _setup()
    _run(a, e, [(1.0, FOLDED, None), (1.2, FOLDED, Gesture.FOLDED_ARMS),
                (2.5, DOWN, None)])
    a._recorder.save.assert_not_called()


def test_a_fold_too_short_to_wait_for_a_nod_is_not_saved():
    a, e = _setup(waiting=False)
    _run(a, e, [(1.0, FOLDED, None), (2.5, DOWN, None)])
    a._recorder.save.assert_not_called()


def test_a_flickering_fold_saves_at_most_one_per_gap():
    a, e = _setup()
    t, frames = 1.0, []
    while t < 1.0 + _NO_NOD_SAVE_GAP_S:
        frames += [(t, FOLDED, None), (t + 1.0, DOWN, None)]
        t += 2.0
    _run(a, e, frames)
    assert a._recorder.save.call_count == 1


def _tick_through(frames):
    """Drive the real state machine and the recorder together, as the
    analyser does; returns the mocked analyser and what fired."""
    a, e = _setup(waiting=False)
    fired = []
    for t, reading in frames:
        g = e.state_machine.tick(reading, t)
        if g is not None:
            fired.append(g)
        a._record_fold_without_nod(e, 0, reading, g, t)
    return a, fired


NODDED = ArmReading(state=ArmState.FOLDED_ARMS, nodded=True, nod_dip=0.22)
AFTER = ArmReading(state=ArmState.FOLDED_ARMS, nod_dip=0.22)


def _span(t0, t1, reading):
    return [(round(t0 + i * 0.1, 1), reading) for i in range(round((t1 - t0) / 0.1))]


def test_arms_still_folded_after_it_fired_are_not_a_failed_attempt():
    """2026-12-30 10:31: a Jeannie fired, and three seconds later the end of
    the same fold was saved as "ended without a nod: largest dip 0.22"."""
    a, fired = _tick_through(_span(0, 1, FOLDED) + _span(1, 3, NODDED)
                             + _span(3, 5, AFTER) + _span(5, 8, DOWN))
    assert fired == [Gesture.FOLDED_ARMS]
    a._recorder.save.assert_not_called()


def test_the_next_fold_without_a_nod_is_still_saved():
    a, fired = _tick_through(_span(0, 1, FOLDED) + _span(1, 3, NODDED)
                             + _span(3, 8, DOWN) + _span(8, 10, FOLDED)
                             + _span(10, 13, DOWN))
    assert fired == [Gesture.FOLDED_ARMS]
    a._recorder.save.assert_called_once()
