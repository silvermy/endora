"""
cameras/lost_look.py

A trial, started 2027-01-01: when a tracked person vanishes from the detector,
look again, zoomed in on where they just were — and only write down the answer.

The detector loses people for half a second or more in the middle of a raise:
7 of 31 snaps had such a gap in the 4 s before they fired, and some of those
were the person having to raise again. On frames where it only just saw
someone (confidence under 0.4), the same model on a zoomed-in crop was sure of
them (0.45 or more) 11 times in 16. But the frames where they were missed
altogether were never saved, so nothing could show that it works there, nor
that it would not see a person on a couch somebody has just left.

This collects both. NOTHING here reaches the gesture path: step() returns
nothing, and the model's settings are put back after every look. The cost is
one extra inference per detector run while someone is missing.

Each loss of MIN_GAP_S or more becomes one line in lost_looks.jsonl and a few
crops beside it:

    outcome   "found again"  the detector got them back; a look that saw them
                             in between is a rescue
              "gone"         nobody there for WATCH_S; a look that saw someone
                             late on is probably a ghost
    looks     [seconds missing, zoomed-in confidence, keypoints or null]
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

OUT_DIR = Path("/data/lost_frames")
MIN_GAP_S = 0.3        # shorter losses are not dropouts (see _DROPOUT_REPORT_MIN_S)
DENSE_S = 1.5          # look on every detector run this long: a track's lifetime
SPARSE_EVERY_S = 0.5   # then this often…
WATCH_S = 6.0          # …until here, for what an empty spot looks like
CONF_FLOOR = 0.10      # weakest answer worth writing down
SURE_CONF = 0.45       # an answer that would count, for the log line
MAX_CROPS = 12         # per loss
MAX_EPISODES = 200     # losses whose crops are kept; the lines are all kept


def look_region(box, frame_w: int, frame_h: int) -> tuple:
    """Where to look: the last box with room at the sides, and more above it,
    because the arm may have gone up since."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    w, h = x2 - x1, y2 - y1
    return (int(max(0, x1 - 0.3 * w)), int(max(0, y1 - 0.5 * h)),
            int(min(frame_w, x2 + 0.3 * w)), int(min(frame_h, y2 + 0.15 * h)))


class _Loss:
    def __init__(self, pid, region, since: float) -> None:
        self.pid, self.region, self.since = pid, region, since
        self.ts = time.time()
        self.next_at = since
        self.looks: list = []
        self.crops: list = []


class LostLook:
    def __init__(self, label: str = "A", out_dir: Path = OUT_DIR,
                 write: Optional[Callable] = None) -> None:
        self.label = label
        self._dir = Path(out_dir)
        self._write = write or self._write_in_background
        self._last: dict = {}      # pid -> (box, last seen)
        self._losses: dict = {}    # pid -> _Loss
        self._off = False

    def step(self, model, frame, seen: dict, others, now: float) -> None:
        """One detector run. *seen* maps pid -> box for confirmed people
        detected on it; *others* are the boxes of every detection."""
        if self._off:
            return
        try:
            self._step(model, frame, seen, others, now)
        except Exception:
            self._off = True       # a trial must never take the detector down
            log.exception("[%s] lost-look trial stopped", self.label)

    def _step(self, model, frame, seen, others, now) -> None:
        fh, fw = frame.shape[:2]
        for pid, box in seen.items():
            self._last[pid] = (box, now)
            if pid in self._losses:
                self._end(pid, "found again", now)
        for pid, (box, at) in list(self._last.items()):
            if pid not in seen:
                del self._last[pid]
                self._losses[pid] = _Loss(pid, look_region(box, fw, fh), at)

        for pid, loss in list(self._losses.items()):
            x1, y1, x2, y2 = loss.region
            if any(x1 < (b[0] + b[2]) / 2 < x2 and y1 < (b[1] + b[3]) / 2 < y2
                   for b in others):
                self._end(pid, "found again", now)     # under a new number
            elif now - loss.since > WATCH_S:
                self._end(pid, "gone", now)

        due = [e for e in self._losses.values() if now >= e.next_at]
        if due:                                        # one look per run
            self._look(model, frame, min(due, key=lambda e: e.next_at), now)

    def _look(self, model, frame, loss: _Loss, now: float) -> None:
        missing = now - loss.since
        loss.next_at = now if missing < DENSE_S else now + SPARSE_EVERY_S
        x1, y1, x2, y2 = loss.region
        crop = frame[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 16:
            return
        conf, weak = model.conf, getattr(model, "last_weak", None)
        try:
            model.conf = CONF_FLOOR
            kps, boxes = model.infer(crop)
        finally:
            model.conf, model.last_weak = conf, weak
        best, row = 0.0, None
        if kps is not None and boxes is not None and len(boxes):
            i = int(np.argmax(boxes[:, 4]))
            best = float(boxes[i, 4])
            k = kps[i].copy()
            k[:, 0] += x1
            k[:, 1] += y1
            row = [[round(float(v), 2) for v in p] for p in k]
        loss.looks.append([round(missing, 2), round(best, 3), row])
        if len(loss.crops) < MAX_CROPS:
            loss.crops.append((missing, crop.copy()))

    def _end(self, pid, outcome: str, now: float) -> None:
        loss = self._losses.pop(pid)
        gap = now - loss.since
        if gap < MIN_GAP_S or not loss.looks:
            return
        sure = sum(1 for look in loss.looks if look[1] >= SURE_CONF)
        log.info("[%s] lost-look trial: pid=%s missing %.1fs, %s — zoomed in, "
                 "saw a person in %d of %d looks (best %.2f)", self.label, pid,
                 gap, outcome, sure, len(loss.looks),
                 max(look[1] for look in loss.looks))
        stem = f"{loss.ts:.2f}_{self.label}_pid{pid}"
        self._write({"ts": round(loss.ts, 2), "camera": self.label, "pid": pid,
                     "outcome": outcome, "gap_s": round(gap, 2),
                     "region": list(loss.region), "stem": stem,
                     "looks": loss.looks}, loss.crops)

    # ── disk ──────────────────────────────────────────────────────────────

    def _write_in_background(self, entry: dict, crops: list) -> None:
        threading.Thread(target=self._write_now, args=(entry, crops),
                         daemon=True).start()

    def _write_now(self, entry: dict, crops: list) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            for missing, crop in crops:
                cv2.imwrite(str(self._dir / f"{entry['stem']}_{missing:.2f}.jpg"),
                            crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            with open(self._dir / "lost_looks.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
            stems = sorted({p.name.rsplit("_", 1)[0] for p in self._dir.glob("*.jpg")})
            for old in stems[:-MAX_EPISODES]:
                for p in self._dir.glob(f"{old}_*.jpg"):
                    p.unlink(missing_ok=True)
        except OSError as e:
            log.warning("[%s] lost-look trial could not save: %s", self.label, e)
