"""
tests/test_lost_look.py

The lost-look trial writes down what a zoomed-in second look sees while a
person is missing. It must never influence a gesture or stop the detector.
"""
import copy
import json
from unittest.mock import MagicMock

import numpy as np

from cameras.analyser import CameraAnalyser, _person_centroid
from cameras.lost_look import CONF_FLOOR, LostLook, look_region
from config.settings import Settings

FRAME = np.zeros((640, 1280, 3), np.uint8)
BOX = np.array([200., 300., 400., 560., 0.8], np.float32)


class _Model:
    """Answers every look with *conf*, or nothing at all."""
    def __init__(self, conf=0.6, fail=False):
        self.conf, self.last_weak = 0.22, "weak"
        self.answer, self.fail, self.calls = conf, fail, []

    def infer(self, crop):
        self.calls.append((crop.shape, self.conf))
        self.last_weak = "overwritten"
        if self.fail:
            raise RuntimeError("boom")
        if self.answer is None:
            return None, None
        kps = np.ones((1, 17, 3), np.float32)
        return kps, np.array([[0, 0, 9, 9, self.answer]], np.float32)


def _trial():
    out = []
    return LostLook("t", write=lambda e, crops: out.append((e, crops))), out


def _run(look, model, steps):
    for now, seen, others in steps:
        look.step(model, FRAME, seen, others, now)


def test_a_loss_is_looked_into_and_written_down_once():
    look, out = _trial()
    m = _Model()
    _run(look, m, [(0.0, {1: BOX}, [BOX]), (0.1, {}, []), (0.2, {}, []),
                   (0.3, {}, []), (0.5, {1: BOX}, [BOX]), (0.6, {1: BOX}, [BOX])])
    (entry, crops), = out
    assert entry["outcome"] == "found again" and entry["gap_s"] == 0.5
    assert [l[0] for l in entry["looks"]] == [0.1, 0.2, 0.3] and len(crops) == 3
    assert entry["looks"][0][1] == 0.6
    x1, y1, _, _ = look_region(BOX, 1280, 640)
    assert entry["looks"][0][2][0][:2] == [1.0 + x1, 1.0 + y1]   # frame pixels
    json.dumps(entry)


def test_the_model_is_left_as_it_was():
    look, _ = _trial()
    for m in (_Model(), _Model(fail=True)):
        _run(look, m, [(0.0, {1: BOX}, [BOX]), (0.1, {}, [])])
        assert m.calls[0][1] == CONF_FLOOR
        assert (m.conf, m.last_weak) == (0.22, "weak")


def test_nobody_missing_costs_nothing():
    look, out = _trial()
    m = _Model()
    _run(look, m, [(t / 10, {1: BOX}, [BOX]) for t in range(50)])
    _run(look, m, [(5.0, {}, [BOX])])      # there, under another number
    assert m.calls == [] and out == []


def test_a_failure_ends_the_trial_not_the_detector():
    look, out = _trial()
    m = _Model(fail=True)
    _run(look, m, [(0.0, {1: BOX}, [BOX]), (0.1, {}, []), (0.2, {}, []), (0.3, {}, [])])
    assert len(m.calls) == 1 and out == []


def test_an_empty_spot_is_watched_sparsely_and_then_left():
    look, out = _trial()
    m = _Model(conf=None)
    _run(look, m, [(0.0, {1: BOX}, [BOX])] + [(t / 10, {}, []) for t in range(1, 100)])
    (entry, _), = out
    assert entry["outcome"] == "gone"
    assert 20 <= len(m.calls) <= 27         # every run to 1.5 s, then twice a second
    assert all(l[1] == 0.0 and l[2] is None for l in entry["looks"])


def test_two_people_missing_still_cost_one_look_per_run():
    look, _ = _trial()
    m = _Model()
    other = BOX + np.array([600, 0, 600, 0, 0], np.float32)
    _run(look, m, [(0.0, {1: BOX, 2: other}, [BOX, other]), (0.1, {}, []), (0.2, {}, [])])
    assert len(m.calls) == 2


def test_the_region_leaves_room_for_a_raised_arm():
    x1, y1, x2, y2 = look_region(BOX, 1280, 640)
    assert y1 <= 300 - 130 and x1 < 200 and x2 > 400
    assert look_region([0, 0, 1280, 640], 1280, 640) == (0, 0, 1280, 640)


def test_the_files(tmp_path):
    look = LostLook("t", out_dir=tmp_path)
    look._write = look._write_now
    _run(look, _Model(), [(0.0, {1: BOX}, [BOX]), (0.1, {}, []), (0.4, {1: BOX}, [BOX])])
    line, = (tmp_path / "lost_looks.jsonl").read_text().splitlines()
    assert json.loads(line)["stem"] and len(list(tmp_path.glob("*.jpg"))) == 1


def test_the_analyser_is_unchanged_by_a_look_that_sees_someone():
    a = CameraAnalyser(camera=MagicMock(), settings=Settings(),
                       on_candidate=MagicMock(), label="t")
    a._lost_look, out = _trial()
    kps = np.ones((1, 17, 3), np.float32) * np.array([300, 400, 0.9], np.float32)
    c = _person_centroid(kps[0])
    a._match_persons([(None, c, True, True)], 1280, 640, now=0.0)
    e = next(iter(a._persons.values()))
    m = _Model()

    a._look_for_lost(m, FRAME, kps, BOX[None], 0.0)
    a._yolo_runs += 1
    a._look_for_lost(m, FRAME, None, None, 0.1)
    assert m.calls == []                    # not confirmed human: not watched

    e.confirmed_human = True
    e.last_seen_run = a._yolo_runs
    a._look_for_lost(m, FRAME, kps, BOX[None], 0.2)
    a._yolo_runs += 1
    before = (list(a._persons), copy.copy(vars(e)))
    assert a._look_for_lost(m, FRAME, None, None, 0.3) is None
    assert len(m.calls) == 1
    assert (list(a._persons), vars(e)) == before
    a.on_candidate.assert_not_called() if hasattr(a, "on_candidate") else None
