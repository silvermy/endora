"""Tests for unified capture IDs, bounding boxes in .npz, raw crop bursts,
and enriched sidecar metadata in TestRecorder and FrameCapture."""
import json

import numpy as np

from cameras.frame_capture import FrameCapture
from cameras.recorder import TestRecorder
from core.state_machine import Gesture


def _kps(cx: float = 400.0) -> np.ndarray:
    k = np.zeros((17, 3), dtype=np.float32)
    k[5] = (cx + 30, 200, 0.95)
    k[6] = (cx - 30, 200, 0.95)
    k[9] = (cx + 40, 120, 0.90)
    k[10] = (cx - 40, 320, 0.85)
    return k


def _frame(w: int = 1280, h: int = 640) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 1] = 120
    return img


def test_npz_includes_boxes_and_event_id_and_meta(tmp_path):
    rec = TestRecorder(window_s=5.0, save_dir=tmp_path)
    box = np.array([300, 100, 500, 450, 0.82], dtype=np.float32)
    frame = _frame()
    for i in range(6):
        t = i * 0.2
        rec.on_frame(_kps(), 1280, 640, t, pid=7)
        rec.record_crop(7, box, frame, t)

    meta = {
        "camera": "A",
        "elevation": 0.94,
        "extension": 0.96,
        "sweep_climb": 1.35,
        "sweep_rate": 2.1,
        "box_conf": 0.82,
        "wrist_vis_min": 0.85,
    }
    npz_path = rec.on_gesture(Gesture.SNAP, "A", pid=7, meta=meta)
    assert npz_path is not None and npz_path.exists()

    z = np.load(npz_path, allow_pickle=True)
    assert str(z["event_id"]) == npz_path.stem
    assert z["boxes"].shape == (6, 5)
    assert np.allclose(z["boxes"][-1], box)
    saved_meta = json.loads(str(z["meta_json"]))
    assert saved_meta["elevation"] == 0.94
    assert saved_meta["box_conf"] == 0.82

    photos_dir = tmp_path / "photos"
    burst_json = photos_dir / f"{npz_path.stem}_burst.json"
    assert burst_json.exists()
    sidecar = json.loads(burst_json.read_text())
    assert sidecar["event_id"] == npz_path.stem
    assert sidecar["gesture"] == "SNAP"
    assert sidecar["pid"] == "7"
    assert len(sidecar["crop_files"]) >= 2
    for cname in sidecar["crop_files"]:
        assert cname.startswith(npz_path.stem + "_crop_")
        assert (photos_dir / cname).exists()


def test_boxes_are_nan_when_no_box_recorded(tmp_path):
    rec = TestRecorder(window_s=5.0, save_dir=tmp_path)
    rec.on_frame(_kps(), 1280, 640, 0.0, pid=1)
    npz_path = rec.save(gesture_name="SNAP", label="A_snap_pid1", pid=1)
    z = np.load(npz_path, allow_pickle=True)
    assert z["boxes"].shape == (1, 5)
    assert np.isnan(z["boxes"]).all()


def test_crop_burst_respects_throttle_and_max_crops(tmp_path):
    rec = TestRecorder(
        window_s=5.0, save_dir=tmp_path,
        crop_window_s=5.0, crop_interval_s=0.3, max_crops=3,
    )
    box = np.array([100, 100, 300, 400, 0.7], dtype=np.float32)
    frame = _frame()
    for i in range(20):
        t = i * 0.1
        rec.on_frame(_kps(), 1280, 640, t, pid=2)
        rec.record_crop(2, box, frame, t)
    npz_path = rec.on_gesture(Gesture.FOLDED_ARMS, "A", pid=2)
    crops = list((tmp_path / "photos").glob(f"{npz_path.stem}_crop_*.jpg"))
    assert len(crops) == 3


def test_crop_buffers_stay_isolated_per_pid(tmp_path):
    rec = TestRecorder(window_s=5.0, save_dir=tmp_path)
    frame = _frame()
    rec.on_frame(_kps(300), 1280, 640, 0.0, pid=1)
    rec.record_crop(1, np.array([200, 100, 400, 400, 0.9], dtype=np.float32), frame, 0.0)
    rec.on_frame(_kps(900), 1280, 640, 0.0, pid=2)
    # pid 2 has no crop recorded
    p2 = rec.on_gesture(Gesture.SNAP, "A", pid=2)
    assert not list((tmp_path / "photos").glob(f"{p2.stem}_crop_*.jpg"))


def test_frame_capture_saves_raw_crop_and_event_meta(tmp_path):
    dbg_dir = tmp_path / "debug_frames"
    keep_dir = tmp_path / "photos"
    fc = FrameCapture(capture_dir=dbg_dir, keep_dir=keep_dir)
    saved = fc.save(
        _frame(), "gesture_SNAP",
        camera="A", arm_state="SINGLE_UP", gesture="SNAP",
        upright=True, event_id="12345_A_snap_pid9",
        extra_meta={"elevation": 0.91, "box_conf": 0.77},
        raw_crop=_frame(200, 300),
    )
    assert saved is not None and saved.parent == keep_dir
    meta = json.loads(saved.with_suffix(".json").read_text())
    assert meta["event_id"] == "12345_A_snap_pid9"
    assert meta["elevation"] == 0.91
    assert meta["box_conf"] == 0.77
    assert (keep_dir / meta["raw_crop"]).exists()
