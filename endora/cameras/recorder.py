"""
cameras/recorder.py

Capture YOLO keypoints + gesture labels to disk for regression testing.

Activate by setting the environment variable ENDORA_RECORD_TESTS=1 before
starting the add-on (or by calling debug_server's /start_capture endpoint).
Each time a gesture fires (or a manual capture is requested), the last
`window_s` seconds of YOLO keypoints are saved as a .npz file.

Buffers are kept PER TRACKED PERSON. They used to be a single buffer fed with
`valid[0]` — the first detection of each frame by array index, which is not
stable between frames and is not necessarily the person who fired. One
occupant routinely produces two concurrent detections here, so a saved trace
could interleave two different bodies frame by frame, and replaying it
reproduced neither. Captures recorded on 2026-09-25 alternate between
shoulders of 22 px and 78 px; the gesture they were supposed to explain does
not fire on replay at all. Keyed by pid, a trace is one body throughout.

Layout of each saved file:
  keypoints   float32  [N, 17, 3]  — COCO pose keypoints (x_px, y_px, conf)
  t_offsets   float64  [N]         — seconds relative to first frame in window
  frame_w     int                  — frame width used for normalisation
  frame_h     int                  — frame height
  label       str                  — human description (e.g. "snap_right_arm")
  gesture     str                  — gesture enum name (e.g. "SNAP")

Replay in tests:
  from cameras.analyser import _YOLOLandmarks
  lm = _YOLOLandmarks(kps[i], frame_w, frame_h)
  reading = tracker.classify(lm, frame_w, frame_h, now=t_offsets[i])
  gesture = sm.tick(reading, t_offsets[i])
"""
from __future__ import annotations

import collections
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

_SAVE_DIR = Path(os.environ.get("ENDORA_CAPTURE_DIR", "/data/test_captures"))


@dataclass
class _Frame:
    keypoints: np.ndarray              # [17, 3] float32
    frame_w: int
    frame_h: int
    t: float                           # monotonic timestamp
    box: Optional[np.ndarray] = None   # [5] float32 (x1, y1, x2, y2, conf)


def _extract_person_crop(
    frame: np.ndarray,
    box: Optional[np.ndarray],
    margin: float = 0.20,
    max_side: int = 512,
) -> Optional[np.ndarray]:
    """Return an unannotated BGR crop around *box* (expanded by *margin*),
    scaled down so its longest side is at most *max_side*. Falls back to the
    full frame if *box* is None."""
    if frame is None or frame.size == 0:
        return None
    fh, fw = frame.shape[:2]
    if box is not None and len(box) >= 4:
        x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx1 = max(0, int(x1 - bw * margin))
        cy1 = max(0, int(y1 - bh * margin))
        cx2 = min(fw, int(x2 + bw * margin + 0.5))
        cy2 = min(fh, int(y2 + bh * margin + 0.5))
        crop = frame[cy1:cy2, cx1:cx2] if (cx2 > cx1 and cy2 > cy1) else frame
    else:
        crop = frame
    ch, cw = crop.shape[:2]
    longest = max(ch, cw)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        crop = cv2.resize(
            crop,
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return crop


def _encode_jpeg(img: np.ndarray, quality: int = 85) -> Optional[bytes]:
    try:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None
    except Exception:
        return None


# A pid whose buffer has gone this long without a frame is dropped, so that
# person-id churn cannot grow the buffer dict without limit. Generous next to
# the capture window, since the point is only to bound memory.
_PID_IDLE_DROP_S = 30.0


class TestRecorder:
    """
    Rolling buffer of recent YOLO keypoints.  Thread-safe.

    Usage in analyser._run(), once per tracked person:
        if self._recorder:
            self._recorder.on_frame(kps_row, pw, ph, now, pid=pid)
        ...
        if gesture and self._recorder:
            self._recorder.on_gesture(gesture, self.label, pid=pid)
    """

    # 15 s, not 5: a miss is reported with a button press from the sofa, and
    # by the time it is reached for the attempt has slid out of a 5 s window
    # (and the 2 s of crops this used to keep). ~1 MB of crops per person.
    def __init__(self, window_s: float = 15.0, save_dir: Path = _SAVE_DIR,
                 crop_window_s: float = 15.0, crop_interval_s: float = 0.5,
                 max_crops: int = 30):
        self._window_s = window_s
        self._save_dir = Path(save_dir)
        self._photos_dir = self._save_dir / "photos"
        self._crop_window_s = crop_window_s
        self._crop_interval_s = crop_interval_s
        self._max_crops = max_crops
        self._lock = threading.Lock()
        # One rolling buffer per tracked person — see the module docstring
        # for why a single shared buffer could not be trusted. The key is
        # whatever the caller passes as pid; None is its own buffer, which is
        # what a caller with no person tracking gets.
        self._bufs: dict[object, collections.deque] = {}
        # Parallel rolling buffer of unannotated person crop JPEGs: (t, bytes).
        self._crop_bufs: dict[object, collections.deque] = {}
        self._active = True
        log.info("TestRecorder active — captures → %s", save_dir)

    # ── Called from analyser ──────────────────────────────────────────────

    def on_frame(self, keypoints: np.ndarray, frame_w: int, frame_h: int,
                 t: float, pid: object = None) -> None:
        """Append one person's YOLO keypoints to that person's buffer."""
        if not self._active:
            return
        frame = _Frame(
            keypoints=keypoints.astype(np.float32),
            frame_w=frame_w,
            frame_h=frame_h,
            t=t,
        )
        cutoff = t - self._window_s
        with self._lock:
            buf = self._bufs.setdefault(pid, collections.deque())
            buf.append(frame)
            while buf and buf[0].t < cutoff:
                buf.popleft()
            # Person ids churn — ten new ones in 159 s was measured on the
            # deployed camera — so retire the buffers nobody is feeding.
            for key in [k for k, b in self._bufs.items()
                        if b and t - b[-1].t > _PID_IDLE_DROP_S]:
                del self._bufs[key]
                self._crop_bufs.pop(key, None)

    def record_crop(self, pid: object, box: Optional[np.ndarray],
                    frame: Optional[np.ndarray], t: float,
                    margin: float = 0.20, max_side: int = 512) -> None:
        """Attach *box* to the latest keypoint frame for *pid* and sample an
        unannotated person crop JPEG into that person's burst buffer."""
        if not self._active:
            return
        box_arr = (
            np.asarray(box[:5], dtype=np.float32).copy()
            if box is not None and len(box) >= 5 else None
        )
        with self._lock:
            buf = self._bufs.get(pid)
            if buf and box_arr is not None:
                buf[-1].box = box_arr
            cbuf = self._crop_bufs.setdefault(pid, collections.deque())
            if cbuf and (t - cbuf[-1][0]) < self._crop_interval_s:
                return
        if frame is None:
            return
        crop = _extract_person_crop(frame, box_arr, margin=margin, max_side=max_side)
        if crop is None:
            return
        jpeg = _encode_jpeg(crop)
        if jpeg is None:
            return
        cutoff = t - self._crop_window_s
        with self._lock:
            cbuf = self._crop_bufs.setdefault(pid, collections.deque())
            cbuf.append((t, jpeg))
            while cbuf and cbuf[0][0] < cutoff:
                cbuf.popleft()
            while len(cbuf) > self._max_crops:
                cbuf.popleft()

    def on_gesture(self, gesture, camera_label: str = "",
                   pid: object = None,
                   meta: Optional[dict] = None) -> Optional[Path]:
        """Auto-save when a gesture fires (gesture is a Gesture enum value).

        Saves the buffer belonging to the person who fired it, so the trace
        and the gesture describe the same body. Returns the saved .npz path.
        """
        label = f"{camera_label}_{gesture.name.lower()}".strip("_")
        if pid is not None:
            label = f"{label}_pid{pid}"
        return self.save(gesture_name=gesture.name, label=label, pid=pid, meta=meta)

    # ── Save ─────────────────────────────────────────────────────────────

    def save(self, gesture_name: str = "UNKNOWN", label: str = "manual",
             pid: object = None, note: str = "",
             meta: Optional[dict] = None) -> Optional[Path]:
        """Flush one person's buffer to a .npz file (plus any raw crop burst
        and sidecar JSON) and return the .npz path.

        With no pid, saves the longest buffer currently held — a manual
        capture has no person in mind, and the busiest track is the best
        guess at the one worth looking at.
        """
        with self._lock:
            if pid is not None:
                chosen_pid = pid
                frames = list(self._bufs.get(pid, ()))
            elif self._bufs:
                chosen_pid, chosen_buf = max(self._bufs.items(), key=lambda kv: len(kv[1]))
                frames = list(chosen_buf)
            else:
                chosen_pid = None
                frames = []
            crops = list(self._crop_bufs.get(chosen_pid, ()))

        if not frames:
            log.warning("TestRecorder.save: buffer empty, nothing to save")
            return None

        kps_list = [f.keypoints for f in frames]
        boxes_arr = np.full((len(frames), 5), np.nan, dtype=np.float32)
        for i, f in enumerate(frames):
            if f.box is not None and len(f.box) >= 5:
                boxes_arr[i] = f.box[:5]
        t0 = frames[0].t
        t_offsets = np.array([f.t - t0 for f in frames], dtype=np.float64)
        frame_w = frames[-1].frame_w
        frame_h = frames[-1].frame_h

        # Two people firing in the same second used to land on one filename
        # and silently overwrite each other; that is exactly the case these
        # per-person buffers exist to tell apart.
        self._save_dir.mkdir(parents=True, exist_ok=True)
        now_wall = time.time()
        ts = int(now_wall)
        fname = self._save_dir / f"{ts}_{label}.npz"
        n = 1
        while fname.exists():
            fname = self._save_dir / f"{ts}_{label}_{n}.npz"
            n += 1
        stem = fname.stem
        meta_dict = dict(meta) if meta else {}
        try:
            save_kwargs = dict(
                keypoints=np.stack(kps_list, axis=0),
                boxes=boxes_arr,
                t_offsets=t_offsets,
                frame_w=np.int32(frame_w),
                frame_h=np.int32(frame_h),
                label=np.array(label),
                gesture=np.array(gesture_name),
                pid=np.array("" if pid is None else str(pid)),
                note=np.array(note),
                event_id=np.array(stem),
            )
            if meta_dict:
                save_kwargs["meta_json"] = np.array(json.dumps(meta_dict))
            np.savez_compressed(fname, **save_kwargs)

            crop_files: list[str] = []
            if crops:
                self._photos_dir.mkdir(parents=True, exist_ok=True)
                for idx, (_, jpeg_bytes) in enumerate(crops):
                    cname = f"{stem}_crop_{idx:02d}.jpg"
                    (self._photos_dir / cname).write_bytes(jpeg_bytes)
                    crop_files.append(cname)
                sidecar = {
                    "event_id": stem,
                    "timestamp": now_wall,
                    "camera": meta_dict.get("camera", ""),
                    "event_type": f"burst_{gesture_name}",
                    "gesture": gesture_name,
                    "pid": "" if pid is None else str(pid),
                    "label": label,
                    "crop_files": crop_files,
                    "crop_t_offsets": [round(float(ct - t0), 3) for ct, _ in crops],
                    **meta_dict,
                }
                (self._photos_dir / f"{stem}_burst.json").write_text(
                    json.dumps(sidecar, indent=1)
                )

            log.info("TestRecorder: saved %d frames (+%d crops) → %s",
                     len(frames), len(crop_files), fname)
            return fname
        except Exception as e:
            log.error("TestRecorder.save failed: %s", e)
            return None

    def manual_capture(self, label: str = "manual") -> list[Path]:
        """Triggered by the debug page's "Missed one" button: one file per
        person seen in the last window_s, newest first.

        It used to save only the busiest buffer, which is the right body only
        when one person is tracked. On 2026-12-12 a second person was, and the
        saved "miss" showed someone sitting perfectly still for 5 s while the
        attempt itself went unrecorded. Which track was the attempt is the
        question being asked, so every candidate is kept.
        """
        with self._lock:
            latest = [(b[-1].t, pid) for pid, b in self._bufs.items() if b]
        if not latest:
            log.warning("TestRecorder.manual_capture: no one tracked, nothing to save")
            return []
        newest = max(t for t, _ in latest)
        saved = []
        for t, pid in sorted(latest, key=lambda tp: -tp[0]):
            if newest - t > self._window_s:
                continue
            name = label if pid is None else f"{label}_pid{pid}"
            path = self.save(gesture_name="MANUAL", label=name, pid=pid)
            if path is not None:
                saved.append(path)
        return saved

    def stop(self) -> None:
        self._active = False
