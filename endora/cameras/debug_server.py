"""
cameras/debug_server.py — MJPEG debug stream + live parameter tuning UI
"""
from __future__ import annotations

import collections
import json
import logging
import re
import threading
import time
import socketserver
from http.server import BaseHTTPRequestHandler, HTTPServer

from core import deployment
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

from config.registry import GESTURE_CRITICAL, REGISTRY

log = logging.getLogger(__name__)


def _host_ip() -> str:
    """Return the host's primary outbound IP (no packet sent)."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "homeassistant.local"

_latest: Dict[str, Optional[np.ndarray]] = {"A": None, "B": None}
_lock = threading.Lock()
_last_gesture: Dict = {"label": "", "ts": 0.0}
_single_camera: bool = False
_settings = None
# Keys actually changed via a debug-page slider/toggle this run — see
# _save_to_yaml(), which only persists these (plus whatever's already on
# disk) instead of snapshotting every param.
_touched: set = set()
_recorder = None
_frame_capture = None
_feedback_logger = None
_host_ip: str = "homeassistant.local"
_debug_port: int = 8765

# Frames are rendered only while someone is actually looking. Generous enough
# to span a slow poll or a browser tab briefly backgrounded, short enough that
# a closed page stops costing anything within seconds.
_AUDIO_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg",
                ".ogg": "audio/ogg", ".flac": "audio/flac",
                ".m4a": "audio/mp4", ".aac": "audio/aac"}

_VIEWER_TIMEOUT_S = 5.0
_last_viewed: float = 0.0

# ── In-browser live log ───────────────────────────────────────────────────────
_LOG_BUF: collections.deque = collections.deque(maxlen=300)
_log_lock = threading.Lock()


class _LogHandler(logging.Handler):
    """Captures log records into a ring buffer for the /log endpoint."""

    _LEVEL_CHAR = {
        logging.DEBUG:    "D",
        logging.INFO:     "I",
        logging.WARNING:  "W",
        logging.ERROR:    "E",
        logging.CRITICAL: "E",
    }

    def emit(self, record: logging.LogRecord) -> None:
        try:
            with _log_lock:
                _LOG_BUF.append({
                    "t": record.created,
                    "l": self._LEVEL_CHAR.get(record.levelno, "I"),
                    "n": record.name.split(".")[-1],
                    "m": record.getMessage(),
                })
        except Exception:
            self.handleError(record)


# ── Tunable parameter definitions ────────────────────────────────────────────
# Derived from config/registry.py (the single source of truth for every
# setting) rather than hand-maintained here — see tests/test_registry_sync.py.
# Each field's UIMeta.order fixes its position; the debug page's renderer
# assumes same-group slider entries are contiguous, so order must group them
# correctly (registry declaration order is grouped by setting *category*,
# not by UI group, so it can't be used directly).
_UI_FIELDS = sorted(
    (f for f in REGISTRY if f.ui is not None), key=lambda f: f.ui.order
)

# (key, label, min, max, step, group)
_PARAMS = [
    (f.key, f.ui.label, f.ui.min, f.ui.max, f.ui.step, f.ui.ui_group)
    for f in _UI_FIELDS if f.ui.kind == "slider"
]

# Pan/tilt are the joystick axes — not sliders.
# (key, label, min, max, step)
_JOY_PARAMS = [
    (f.key, f.ui.label, f.ui.min, f.ui.max, f.ui.step)
    for f in _UI_FIELDS if f.ui.kind in ("joystick_x", "joystick_y")
]

# Boolean toggles shown as switches above the sliders
# (key, label, description)
_TOGGLES = [
    (f.key, f.ui.label, f.ui.description)
    for f in _UI_FIELDS if f.ui.kind == "toggle"
]


# ── Public API ────────────────────────────────────────────────────────────────

def configure(camera_count: int) -> None:
    global _single_camera
    _single_camera = (camera_count == 1)


def set_settings(s) -> None:
    global _settings
    _settings = s


def set_recorder(r) -> None:
    global _recorder
    _recorder = r


def set_frame_capture(fc) -> None:
    global _frame_capture
    _frame_capture = fc


def set_feedback_logger(fl) -> None:
    global _feedback_logger
    _feedback_logger = fl


def set_host_info(ip: str, port: int) -> None:
    global _host_ip, _debug_port
    _host_ip = ip
    _debug_port = port


def note_viewer() -> None:
    """Record that something just asked for a rendered frame."""
    global _last_viewed
    _last_viewed = time.monotonic()


def is_being_viewed() -> bool:
    """Has a frame been requested recently enough to keep rendering?

    The debug overlay costs ~8% of the analyser loop on the Jetson and used
    to be drawn on every iteration whether or not anyone had the page open,
    because nothing tracked viewers. Since the chime is now served by this
    same server, switching the debug port off to reclaim that is no longer an
    option — so the idle cost has to be near zero instead.

    Only the live stream is gated on this. The log ring buffer and the
    gesture frame captures deliberately keep running unwatched: their whole
    value is having history from before anyone opened the page, which is how
    every intermittent bug in this project has actually been found.
    """
    return time.monotonic() - _last_viewed <= _VIEWER_TIMEOUT_S


def update_frame(label: str, frame: np.ndarray) -> None:
    with _lock:
        _latest[label] = frame


def notify_gesture(label: str) -> None:
    with _lock:
        _last_gesture["label"] = label
        _last_gesture["ts"] = time.monotonic()


# ── Frame composition ─────────────────────────────────────────────────────────

def _letterbox(src: Optional[np.ndarray], pw: int, ph: int,
               placeholder: str = "No frame") -> np.ndarray:
    if src is None:
        blank = np.zeros((ph, pw, 3), dtype=np.uint8)
        cv2.putText(blank, placeholder, (pw // 2 - 60, ph // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
        return blank
    sh, sw = src.shape[:2]
    scale = min(pw / sw, ph / sh)
    nw, nh = int(sw * scale), int(sh * scale)
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((ph, pw, 3), dtype=np.uint8)
    out[(ph - nh) // 2:(ph - nh) // 2 + nh,
        (pw - nw) // 2:(pw - nw) // 2 + nw] = resized
    return out


def _compose() -> bytes:
    with _lock:
        a = _latest.get("A")
        b = _latest.get("B")
        gesture_label = _last_gesture.get("label", "")
        gesture_age = time.monotonic() - _last_gesture.get("ts", 0.0)

    if _single_camera:
        PANEL_W, PANEL_H = 960, 540
        combined = _letterbox(a, PANEL_W, PANEL_H)
        for col, th in [((0, 0, 0), 3), ((200, 200, 200), 1)]:
            cv2.putText(combined, "Cam A", (8, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, th, cv2.LINE_AA)
    else:
        PANEL_W, PANEL_H = 480, 360
        combined = np.hstack([_letterbox(a, PANEL_W, PANEL_H),
                               _letterbox(b, PANEL_W, PANEL_H)])
        for label, x in [("Cam A", 8), ("Cam B", 488)]:
            for col, th in [((0, 0, 0), 3), ((200, 200, 200), 1)]:
                cv2.putText(combined, label, (x, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, th, cv2.LINE_AA)

    if gesture_age < 2.0 and gesture_label:
        txt = f"  {gesture_label.upper()}  "
        (tw, th2), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
        tx = (combined.shape[1] - tw) // 2
        ty = combined.shape[0] - 20
        cv2.rectangle(combined, (tx - 8, ty - th2 - 8), (tx + tw + 8, ty + 8),
                      (0, 170, 0), -1)
        cv2.putText(combined, txt, (tx, ty),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)

    _, jpg = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return jpg.tobytes()


# ── Settings helpers ──────────────────────────────────────────────────────────

def _current_values() -> dict:
    if _settings is None:
        return {}
    result = {}
    for key, *_ in _PARAMS + _JOY_PARAMS:
        v = getattr(_settings, key, None)
        if v is not None:
            result[key] = v
    if hasattr(_settings, 'log_level'):
        result['log_level'] = _settings.log_level
    for key, *_ in _TOGGLES:
        v = getattr(_settings, key, None)
        if v is not None:
            result[key] = v
    return result


# Settings that decide whether a gesture fires — shown on the debug page
# with the file each value came from, so "what is actually running?" is
# answerable at a glance instead of by reading three files by hand.


def _effective_settings() -> list:
    """[{key, value, source}] for the gesture-critical settings, in the
    order declared above. `source` is the file the live value came from, or
    "default" when nothing overrode the shipped value.
    """
    if _settings is None:
        return []
    out = []
    for key in GESTURE_CRITICAL:
        if not hasattr(_settings, key):
            continue
        src = (_settings.source_of(key)
               if hasattr(_settings, "source_of") else "unknown")
        out.append({"key": key, "value": getattr(_settings, key), "source": src})
    return out


# The values as last saved (or as loaded, before anything was changed here).
# Sliders apply live, so without this nothing told you a change was only in
# memory and would vanish on the next restart. See _unsaved_keys.
_saved_snapshot: Optional[dict] = None


def _ensure_snapshot() -> None:
    global _saved_snapshot
    if _saved_snapshot is None:
        _saved_snapshot = dict(_current_values())


def _mark_saved() -> None:
    global _saved_snapshot
    _saved_snapshot = dict(_current_values())


def _unsaved_keys() -> list:
    """Settings changed on this page since the last save, i.e. live now but
    gone after a restart."""
    _ensure_snapshot()
    out = []
    for key, value in _current_values().items():
        before = _saved_snapshot.get(key)
        if isinstance(value, float) and isinstance(before, (int, float)):
            if abs(value - before) > 1e-9:
                out.append(key)
        elif value != before:
            out.append(key)
    return sorted(out)


# Gestures a recording can be named for (lower-case, as the recorder writes
# them). Nod and manual recordings are not fired gestures and stay out of the
# recent-gestures strip.
_FIRED_GESTURES = ("snap", "hold", "double_snap", "folded_arms",
                   "raise_both", "t_pose", "cross_arms")


def _recent_gestures(n: int = 6) -> list:
    """The last *n* gestures that fired, newest first, for the strip under
    the video: each recording's name and current label (the same store the
    /label page writes), plus the gesture photo taken at the same moment.

    The buttons this replaced marked "the last gesture" in feedback.jsonl —
    no way to pick which one, nothing linking the mark to a recording, and
    nothing ever read the file. Labelling a recording is what tuning uses.
    """
    from cameras import labeler
    fired = [r for r in labeler.list_captures()
             if r["ts"] and r["gesture"] in _FIRED_GESTURES]
    # One action, one card. Two tracks on the same body (it happens when the
    # tracker splits a person) each pass the gesture on and each leave a
    # recording, though the fusion cooldown lets only one reach Home
    # Assistant. Same gesture within 2 s is one card; its label applies to
    # every recording in it.
    rows = []
    for r in fired:
        last = rows[-1] if rows else None
        if (last and last["gesture"] == r["gesture"]
                and abs(last["ts"] - r["ts"]) <= 2):
            last["names"].append(r["name"])
            last["label"] = last["label"] or r["label"]
            continue
        if len(rows) == n:
            break
        rows.append(dict(r, names=[r["name"]]))
    photos = (_frame_capture.list_captures() if _frame_capture else [])
    for r in rows:
        r["photo"] = _photo_for(r, photos)
    return rows


# A physical button (the Z-Wave one by the sofa, via Home Assistant) has no
# screen to pick a card on, so it labels the newest one. Pressed long after
# the last fire it would land on a gesture nobody remembers judging, so an
# old fire is refused instead of labelled.
LABEL_LAST_MAX_AGE_S = 300.0


def _label_last(label: str, max_age_s: float = LABEL_LAST_MAX_AGE_S,
                now: Optional[float] = None) -> dict:
    """Label the newest fired gesture (every recording in its card).

    A refused press is logged as well as returned. The button's answer goes to
    Home Assistant, which shows it to nobody, so a press that labelled nothing
    used to leave no trace anywhere a review of the presses would look.
    """
    from cameras import labeler
    if label not in labeler.LABELS:
        log.info("[label] press refused: unknown label %r", label)
        return {"ok": False, "error": f"label must be one of {labeler.LABELS}"}
    rows = _recent_gestures(1)
    if not rows:
        log.info("[label] press refused → %s: nothing has fired yet", label)
        return {"ok": False, "error": "nothing has fired yet"}
    row = rows[0]
    age = (time.time() if now is None else now) - float(row["ts"])
    if age > max_age_s:
        log.info("[label] press refused → %s: last gesture %s fired %.0fs ago "
                 "(limit %.0fs)", label, row["name"], age, max_age_s)
        return {"ok": False, "error": f"last gesture fired {int(age)} s ago "
                                      f"(limit {int(max_age_s)} s)",
                "name": row["name"]}
    ok = all(labeler.set_label(n, label, "from button") for n in row["names"])
    log.info("[label] last gesture %s (%s, %.0fs ago) → %s",
             row["name"], row["gesture"], age, label)
    return {"ok": ok, "name": row["name"], "gesture": row["gesture"],
            "label": label, "age_s": round(age, 1)}


# Held poses fire at the END of the hold, and by the time the gesture photo is
# taken the arms are often already coming down: the first Jeannie anyone tried
# to judge from the strip showed a man with his arms at his sides. The photo
# taken when the pose was first recognised shows it held.
_POSE_STATE = {"folded_arms": "FOLDED_ARMS", "raise_both": "BOTH_UP",
               "t_pose": "T_POSE", "cross_arms": "CROSS_ARMS"}


def _photo_for(row: dict, photos: list) -> Optional[str]:
    ts = row["ts"]
    state = _POSE_STATE.get(row["gesture"])
    if state:
        held = [p for p in photos if p.get("event_type") == "state_" + state
                and ts - 4.0 <= float(p.get("timestamp", 0)) <= ts + 1.0]
        if held:
            return max(held, key=lambda p: float(p["timestamp"]))["filename"]
    want = "gesture_" + row["gesture"].upper()
    near = [p for p in photos if p.get("event_type") == want
            and abs(float(p.get("timestamp", 0)) - ts) <= 3.0]
    best = min(near, key=lambda p: abs(float(p["timestamp"]) - ts), default=None)
    return best["filename"] if best else None


def _apply_setting(key: str, raw: str) -> bool:
    if _settings is None:
        return False
    _ensure_snapshot()        # the baseline is what was there before this change
    current = getattr(_settings, key, None)
    # log_level is a string field not in _PARAMS — handle separately
    if key == 'log_level' and hasattr(_settings, 'log_level'):
        valid = ('debug', 'info', 'warning', 'error')
        if raw.lower() not in valid:
            return False
        _settings.log_level = raw.lower()
        _apply_log_level(raw.lower())
        _touched.add(key)
        return True
    if current is None:
        return False
    try:
        if isinstance(current, bool):
            v = raw.lower() in ("true", "1", "yes")
        elif isinstance(current, int):
            v = int(float(raw))
        elif isinstance(current, float):
            v = float(raw)
        else:
            v = raw
        setattr(_settings, key, v)
        _touched.add(key)
        return True
    except (ValueError, TypeError):
        return False


def _apply_log_level(level_str: str) -> None:
    """Update Python logging level across all loggers immediately."""
    level = getattr(logging, level_str.upper(), logging.INFO)
    logging.getLogger().setLevel(level)
    for name in list(logging.Logger.manager.loggerDict):
        lgr = logging.getLogger(name)
        if isinstance(lgr, logging.Logger):
            lgr.setLevel(level)
    log.info("Log level changed to %s", level_str.upper())


def _save_to_yaml() -> tuple[bool, str]:
    """
    Persist settings the user actually changed on this page so they survive
    an add-on restart — NOT a full snapshot of every slider/toggle. A full
    snapshot would silently pin untouched params (e.g. low_light_enhance) as
    permanent overrides the moment you saved any other slider, locking the
    HA Configuration tab out of them even though you never meant to touch
    them here.

    Writes to two places:
      /data/runtime_overrides.yaml  — loaded by settings.py AFTER options.json,
                                      so these values win on every restart.
                                      The HA Supervisor never touches this file.
      /data/settings.yaml           — patched in-place (Docker / standalone path)
    """
    all_vals = _current_values()
    # /set accepts any setting, not only those with a control on this page,
    # and Save used to persist only the ones with a control — so a setting
    # changed through /set (gesture_raise_both_enable, 2026-10-21) was live,
    # reported saved, and silently gone after the next restart.
    for key in _touched:
        if key not in all_vals and _settings is not None and hasattr(_settings, key):
            all_vals[key] = getattr(_settings, key)
    errors: list[str] = []

    # ── 1. runtime_overrides.yaml (survives HA Supervisor regeneration) ──
    # The Supervisor regenerates options.json from its stored config on every
    # restart, so patching options.json directly is not persistent.  This
    # file is loaded last in settings.py and takes the highest priority.
    # Persist only keys touched this session plus whatever's already saved
    # (so re-saving after tweaking one slider doesn't drop earlier overrides,
    # but also doesn't newly pin params you never touched).
    overrides_path = Path("/data/runtime_overrides.yaml")
    keys_to_write = set(_touched)
    try:
        if overrides_path.exists():
            import yaml
            existing = yaml.safe_load(overrides_path.read_text()) or {}
            keys_to_write |= existing.keys()
    except Exception:
        pass
    vals = {k: v for k, v in all_vals.items() if k in keys_to_write}
    try:
        lines = [
            "# Endora runtime overrides — written by debug page Save button.\n",
            "# Loaded after options.json; takes priority over HA UI values.\n",
            "# Delete a line (or this whole file) to revert that setting to\n",
            "# the HA Configuration tab value.\n",
            "\n",
        ]
        for key, value in vals.items():
            if isinstance(value, float):
                formatted = f"{value:.4g}"
            elif isinstance(value, bool):
                formatted = str(value).lower()
            else:
                formatted = str(value)
            lines.append(f"{key}: {formatted}\n")
        overrides_path.write_text("".join(lines))
    except Exception as e:
        errors.append(f"runtime_overrides.yaml: {e}")

    # ── 2. settings.yaml (regex patch so comments are preserved) ─────────
    yaml_path = Path("/data/settings.yaml")
    try:
        text = yaml_path.read_text() if yaml_path.exists() else ""
        for key, value in vals.items():
            if isinstance(value, float):
                formatted = f"{value:.4g}"
            elif isinstance(value, bool):
                formatted = str(value).lower()
            else:
                formatted = str(value)
            pattern = rf'^({re.escape(key)}\s*:\s*)([^\n#]*)'
            new_text, n = re.subn(pattern, rf'\g<1>{formatted}',
                                  text, flags=re.MULTILINE)
            if n:
                text = new_text
            else:
                text += f"\n{key}: {formatted}"
        yaml_path.write_text(text)
    except Exception as e:
        errors.append(f"settings.yaml: {e}")

    if errors:
        return False, "; ".join(errors)
    return True, ""


def _reset_overrides() -> tuple[bool, str]:
    """Delete /data/runtime_overrides.yaml and reload settings without it.

    Reverts every debug-page override to the HA Configuration tab value (or
    the shipped default) IMMEDIATELY — the analyser reads the shared settings
    object live, so no add-on restart is needed. Exists because overrides
    accumulate every slider ever touched, silently outranking new defaults
    shipped in later releases; clearing them used to require shell access to
    the add-on container.
    """
    global _touched
    path = Path("/data/runtime_overrides.yaml")
    try:
        if path.exists():
            path.unlink()
    except Exception as e:
        return False, f"could not delete runtime_overrides.yaml: {e}"

    # Save writes to settings.yaml as well, so clearing only the overrides
    # file leaves a second, lower-priority copy behind — which still wins
    # for any key the HA Configuration tab doesn't supply. Strip just the
    # keys this page manages; anything hand-authored in that file (and its
    # comments) is left untouched, since we never wrote it.
    managed = set(_current_values().keys())
    settings_yaml = Path("/data/settings.yaml")
    try:
        if settings_yaml.exists() and managed:
            kept, removed = [], 0
            for line in settings_yaml.read_text().splitlines(keepends=True):
                key = line.split(":", 1)[0].strip()
                if key in managed and not line.lstrip().startswith("#"):
                    removed += 1
                    continue
                kept.append(line)
            if removed:
                settings_yaml.write_text("".join(kept))
                log.info("Reset: removed %d debug-page key(s) from settings.yaml",
                         removed)
    except Exception as e:
        return False, f"cleared overrides, but settings.yaml edit failed: {e}"
    if _settings is not None:
        try:
            import dataclasses as _dc
            from config.settings import Settings
            fresh = Settings.load()   # file is gone → options.json + defaults
            for fld in _dc.fields(Settings):
                setattr(_settings, fld.name, getattr(fresh, fld.name))
        except Exception as e:
            return False, f"file deleted, but live reload failed — restart the add-on ({e})"
    _touched = set()
    log.info("Runtime overrides reset — settings reloaded from options/defaults")
    return True, ""


# ── HTML page ─────────────────────────────────────────────────────────────────

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<title>Endora Debug</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:#0d0d0d;
  font-family:system-ui,-apple-system,'Segoe UI',sans-serif;
  color:#d0d0d0;
  -webkit-font-smoothing:antialiased;
  text-rendering:optimizeLegibility;
  display:flex;flex-direction:column;align-items:center;
  padding:8px 10px;gap:8px
}
h3{font-size:11px;letter-spacing:2.5px;font-weight:600;text-transform:uppercase;
   color:#ccc}
h3 .sub{color:#555;font-weight:400;letter-spacing:2px}
#wrap{display:flex;gap:12px;width:100%;max-width:1300px;align-items:flex-start}
#vbox{flex:1 1 auto;min-width:0}
#vbox img{width:100%;display:block;border:1px solid #1e1e1e;min-height:240px;background:#111}
#recent{padding:8px 0 4px}
.rhead{font-size:12px;color:#888;letter-spacing:.04em;margin-bottom:6px}
#rlist{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.rempty{font-size:12px;color:#555;padding:6px 0}
.rcard{background:#141414;border:1px solid #2a2a2a;border-radius:8px;overflow:hidden;
  display:flex;flex-direction:column}
.rcard.intended{border-color:#2e7a2e}
.rcard.not_intended{border-color:#8a2a2a}
#vbox .rcard img{width:100%;min-height:0;height:auto;aspect-ratio:2/1;object-fit:contain;
  display:block;background:#0c0c0c;cursor:pointer;border:0}
.rcard .rnophoto{width:100%;aspect-ratio:2/1;display:flex;align-items:center;justify-content:center;
  color:#444;font-size:11px;background:#0c0c0c}
.rmeta{display:flex;justify-content:space-between;padding:5px 7px 3px;font-size:12px}
.rmeta .rg{color:#ddd;font-weight:700}
.rmeta .rt{color:#777}
.rbtns{display:grid;grid-template-columns:1fr 1fr;gap:5px;padding:4px 6px 7px}
.rbtns button{padding:6px 2px;border-radius:6px;border:1px solid #333;background:#1b1b1b;
  color:#999;font-size:12px;font-weight:600;cursor:pointer}
.rbtns button.yes.on{background:#123012;border-color:#3a9a3a;color:#7d7}
.rbtns button.no.on{background:#341010;border-color:#b33;color:#f88}
#missbtn{background:#08152e;border-color:#2255aa;color:#6699ff}
#missbtn:hover{background:#102040}
#missmsg{font-size:12px;text-align:center;color:#777;min-height:14px}
#dlrow{display:flex;gap:8px;padding:4px 0 2px;border-top:1px solid #333;margin-top:4px}
.fbtn{
  padding:12px 10px;border-radius:10px;cursor:pointer;
  font-size:14px;font-weight:700;border:2px solid;letter-spacing:.2px;
  text-align:center;text-decoration:none;display:flex;align-items:center;
  justify-content:center;gap:5px;line-height:1.2;white-space:normal
}
#capbtn{background:#0e1a0e;border-color:#3a7a3a;color:#77cc77}
#capbtn:hover{background:#162616}
#dlbtn{background:#0d0d20;border-color:#3a3a8a;color:#8888ee}
#dlbtn:hover{background:#151530}
#panel{
  flex:0 0 272px;background:#111;border:1px solid #222;border-radius:8px;
  padding:12px;display:flex;flex-direction:column;gap:12px;
  max-height:92vh;overflow-y:auto
}
/* ── toggles ── */
.togrow{
  display:flex;align-items:center;justify-content:space-between;
  padding:7px 10px;background:#161616;border-radius:6px;border:1px solid #222
}
.togrow .rowlabel{font-size:13px;color:#999;font-weight:500}
.tog-wrap{display:flex;align-items:center;gap:8px}
#loglabel{font-size:11px;font-weight:600;color:#555;min-width:38px;text-align:right}
.toggle{position:relative;display:inline-block;width:42px;height:22px}
.toggle input{opacity:0;width:0;height:0;position:absolute}
.tog-track{
  position:absolute;inset:0;background:#2a2a2a;border-radius:22px;
  cursor:pointer;transition:background .2s
}
.tog-track:before{
  content:'';position:absolute;width:16px;height:16px;
  left:3px;top:3px;background:#555;border-radius:50%;
  transition:transform .2s,background .2s
}
.toggle input:checked + .tog-track{background:#163216}
.toggle input:checked + .tog-track:before{transform:translateX(20px);background:#5c5}
/* ── slider groups ── */
.grp{
  font-size:10px;letter-spacing:2px;color:#555;text-transform:uppercase;
  font-weight:600;border-bottom:1px solid #1e1e1e;padding-bottom:4px
}
.row{display:flex;flex-direction:column;gap:3px;margin-bottom:1px}
.lbl{display:flex;justify-content:space-between;align-items:baseline;font-size:12px;color:#999}
.val{
  color:#e8c040;font-weight:600;font-size:12px;
  min-width:44px;text-align:right;
  font-variant-numeric:tabular-nums
}
input[type=range]{
  width:100%;cursor:pointer;
  -webkit-appearance:none;appearance:none;
  height:4px;background:#2a2a2a;border-radius:2px;outline:none;margin:3px 0
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;appearance:none;
  width:16px;height:16px;border-radius:50%;
  background:#e8c040;cursor:pointer;border:none;
  box-shadow:0 0 0 2px #0d0d0d
}
input[type=range]::-moz-range-thumb{
  width:16px;height:16px;border-radius:50%;
  background:#e8c040;cursor:pointer;border:none
}
input[type=range]:focus::-webkit-slider-thumb{box-shadow:0 0 0 2px #0d0d0d,0 0 0 4px #e8c04066}
/* ── save ── */
#savebtn{
  width:100%;padding:8px;background:#0e2e0e;border:1px solid #2e6e2e;
  color:#5c5;border-radius:6px;cursor:pointer;
  font-family:system-ui,-apple-system,sans-serif;
  font-size:13px;font-weight:600;margin-top:2px
}
#savebtn:hover{background:#163016}
#savebtn:disabled{opacity:.45;cursor:default}
/* changed here but not yet saved — gone on the next restart */
#savebtn.pending{background:#3a2a00;border-color:#e8a020;color:#ffc040;
  box-shadow:0 0 0 2px #e8a02055}
.row.unsaved,.togrow.unsaved{background:#2a2000;border-left:3px solid #e8a020;
  padding-left:5px;border-radius:3px}
.row.unsaved .lbl span:first-child::after,
.togrow.unsaved .rowlabel::after{content:' \2022 unsaved';color:#e8a020;
  font-size:10px;font-weight:700;letter-spacing:.03em}
#savemsg{font-size:12px;min-height:16px;text-align:center;padding-top:3px}
#resetbtn{
  width:100%;padding:6px;background:#2e1414;border:1px solid #6e2e2e;
  color:#c66;border-radius:6px;cursor:pointer;
  font-family:system-ui,-apple-system,sans-serif;
  font-size:12px;margin-top:6px
}
#resetbtn:hover{background:#3a1818}
#resetbtn:disabled{opacity:.45;cursor:default}
#effbox{margin-top:8px;font-size:11px;border-top:1px solid #222;padding-top:6px}
#effbox summary{cursor:pointer;color:#888;user-select:none;padding:2px 0}
#effbox summary:hover{color:#bbb}
#efftable{margin-top:6px}
.effrow{display:flex;justify-content:space-between;gap:6px;padding:1px 0}
.effkey{color:#9a9a9a;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.effval{color:#ddd;font-family:ui-monospace,Menlo,monospace;white-space:nowrap}
.effsrc{font-size:10px;padding:0 4px;border-radius:3px;white-space:nowrap}
.src-default{color:#666}
.src-file{color:#e8c040;background:#2a2410}
.effnote{color:#777;margin:4px 0 2px;line-height:1.35}
@media(max-width:860px){
  #wrap{flex-direction:column}
  #panel{flex:none;width:100%;max-height:none}
}
/* ── joystick ── */
.joy-wrap{display:flex;gap:12px;align-items:center;padding:2px 0 8px}
.joy-pad{
  position:relative;width:140px;height:140px;flex-shrink:0;
  background:#080808;border:1px solid #2a2a2a;border-radius:6px;
  cursor:crosshair;touch-action:none;user-select:none
}
.joy-pad::before,.joy-pad::after{content:'';position:absolute;background:#1c1c1c}
.joy-pad::before{left:50%;top:6px;bottom:6px;width:1px}
.joy-pad::after {top:50%;left:6px;right:6px;height:1px}
.joy-dot{
  position:absolute;width:16px;height:16px;border-radius:50%;
  background:#e8c040;transform:translate(-50%,-50%);pointer-events:none;
  box-shadow:0 0 0 2px #0d0d0d,0 0 0 4px #e8c04055
}
.joy-axlbl{
  position:absolute;font-size:9px;color:#333;pointer-events:none;line-height:1
}
.joy-info{display:flex;flex-direction:column;gap:8px;justify-content:center}
.joy-kv{font-size:12px;color:#666}
.joy-kv b{color:#e8c040;font-variant-numeric:tabular-nums;display:inline-block;min-width:26px;text-align:right}
.joy-num{
  width:52px;background:#0d0d0d;color:#e8c040;border:1px solid #2a2a2a;border-radius:4px;
  font:inherit;font-weight:700;font-variant-numeric:tabular-nums;text-align:right;padding:2px 4px
}
.joy-num:focus{outline:none;border-color:#e8c040}
/* ── live log panel ── */
#logbox{
  width:100%;max-width:1300px;
  background:#080808;border:1px solid #1a1a1a;border-radius:6px;
  display:flex;flex-direction:column;height:220px;
}
.log-hdr{
  display:flex;align-items:center;gap:10px;
  padding:5px 10px;border-bottom:1px solid #1a1a1a;flex-shrink:0;
}
.log-title{font-size:10px;letter-spacing:2px;color:#555;text-transform:uppercase;font-weight:600;flex:1}
.log-hdr label{font-size:11px;color:#555;display:flex;align-items:center;gap:4px;cursor:pointer}
.log-hdr button{font-size:11px;color:#444;background:none;border:none;cursor:pointer;padding:0 4px}
.log-hdr button:hover{color:#888}
#loglines{
  overflow-y:auto;flex:1;padding:3px 8px;
  font-family:'SF Mono','Consolas','Fira Mono',monospace;font-size:11px;line-height:1.65;
}
.logline{white-space:pre-wrap;word-break:break-all}
.ll-D{color:#3a7a3a}
.ll-I{color:#6a6a6a}
.ll-W{color:#a07820}
.ll-E{color:#a03030}
</style>
</head>
<body>
<h3>&bull;&nbsp;ENDORA DEBUG&nbsp;<span class="sub">&nbsp;&bull;&nbsp;YOLO POSE&nbsp;&bull;&nbsp;GRLIB HANDS</span></h3>
<div id="wrap">
  <div id="vbox">
    <img id="streamimg" alt="stream">
    <div id="recent">
      <div class="rhead">Recent gestures &mdash; did you mean them?</div>
      <div id="rlist"><div class="rempty">nothing has fired yet</div></div>
    </div>
    <div id="dlrow">
      <button id="missbtn" class="fbtn" onclick="doMissed()" title="You just did a gesture and nothing fired: save the last 15 seconds as a recording to study">? Missed one &mdash; save it</button>
      <a id="capbtn" href="captures" target="_blank" title="Captures" class="fbtn">&#128249; Captures</a>
      <a id="dlbtn" href="feedback/download" download="feedback.jsonl" onclick="downloadFeedback(event)" title="Download feedback.jsonl" class="fbtn">&#11015; feedback.<wbr>jsonl</a>
    </div>
    <div id="missmsg"></div>
  </div>
  <div id="panel">
    <div class="togrow">
      <span class="rowlabel">Debug logging</span>
      <div class="tog-wrap">
        <span id="loglabel">INFO</span>
        <label class="toggle" title="Toggle debug / info logging">
          <input type="checkbox" id="logtoggle" onchange="setLog(this.checked)">
          <span class="tog-track"></span>
        </label>
      </div>
    </div>
    <div id="booltoggles"></div>
    <div id="sliders"></div>
    <button id="savebtn" onclick="doSave()">&#128190;&nbsp; Save to settings.yaml</button>
    <button id="resetbtn" onclick="doReset()">&#8634;&nbsp; Reset overrides to config defaults</button>
    <div id="savemsg"></div>
    <details id="effbox">
      <summary>What's actually running?</summary>
      <div id="efftable">loading&hellip;</div>
    </details>
    <button id="capturebtn" onclick="doCapture()" style="display:none">&#128249;&nbsp; Capture test case</button>
    <div id="capturemsg" style="font-size:12px;min-height:16px;text-align:center;padding-top:3px"></div>
  </div>
</div>
<div id="logbox">
  <div class="log-hdr">
    <span class="log-title">Live Log</span>
    <label><input type="checkbox" id="autoscroll" checked>&nbsp;auto-scroll</label>
    <button id="clearlog">clear</button>
  </div>
  <div id="loglines"></div>
</div>
<script>
const PARAMS  = __PARAMS_JSON__;
const TOGGLES = __TOGGLES_JSON__;
const JOY     = __JOY_PARAMS_JSON__;

function fmt(v, step) {
  const n = +v;
  if (step >= 1) return String(Number.isInteger(n) ? n : n.toFixed(1));
  return n.toFixed(2);
}

// ── Joystick ────────────────────────────────────────────────────────────────
var _joyActive = false;
function buildJoystick(vals) {
  const [panKey,, panMin, panMax, panStep]   = JOY[0];
  const [tiltKey,,tiltMin,tiltMax,tiltStep]  = JOY[1];
  const pv = vals[panKey]  !== undefined ? +vals[panKey]  : 0;
  const tv = vals[tiltKey] !== undefined ? +vals[tiltKey] : 20;

  // Percentage position so it works before layout. Clamped to the pad:
  // a saved value outside the declared range would otherwise place the knob
  // off the edge entirely, which is what a reload showed after Reset.
  const clamp = function(n){ return Math.max(0, Math.min(100, n)); };
  const px = clamp((pv  - panMin)  / (panMax  - panMin)  * 100).toFixed(1) + '%';
  const py = clamp((1 - (tv - tiltMin) / (tiltMax - tiltMin)) * 100).toFixed(1) + '%';

  const wrap = document.createElement('div');
  wrap.className = 'joy-wrap';
  wrap.innerHTML =
    '<div class="joy-pad" id="joypad">' +
      '<div class="joy-dot" id="joydot" style="left:' + px + ';top:' + py + '"></div>' +
      '<span class="joy-axlbl" style="top:3px;left:50%;transform:translateX(-50%)">up</span>' +
      '<span class="joy-axlbl" style="bottom:3px;left:50%;transform:translateX(-50%)">down</span>' +
      '<span class="joy-axlbl" style="left:3px;top:50%;transform:translateY(-50%)">◀</span>' +
      '<span class="joy-axlbl" style="right:3px;top:50%;transform:translateY(-50%)">▶</span>' +
    '</div>' +
    '<div class="joy-info">' +
      '<div class="joy-kv">Pan&nbsp; <input type="number" class="joy-num" id="jv_' + panKey +
        '" value="' + pv + '" min="' + panMin + '" max="' + panMax + '" step="' + panStep +
        '" title="Type a value, then Enter">°</div>' +
      '<div class="joy-kv">Tilt <input type="number" class="joy-num" id="jv_' + tiltKey +
        '" value="' + tv + '" min="' + tiltMin + '" max="' + tiltMax + '" step="' + tiltStep +
        '" title="Type a value, then Enter">°</div>' +
    '</div>';

  const pad = wrap.querySelector('#joypad');
  const dot = wrap.querySelector('#joydot');

  function applyXY(x, y) {
    var r = pad.getBoundingClientRect();
    var w = r.width || 140, h = r.height || 140;
    x = Math.max(0, Math.min(w, x));
    y = Math.max(0, Math.min(h, y));
    var pan  = panMin  + (x / w) * (panMax  - panMin);
    var tilt = tiltMin + (1 - y / h) * (tiltMax - tiltMin);
    var pr = Math.round(pan  / panStep)  * panStep;
    var tr = Math.round(tilt / tiltStep) * tiltStep;
    dot.style.left = (x / w * 100).toFixed(1) + '%';
    dot.style.top  = (y / h * 100).toFixed(1) + '%';
    var pe = wrap.querySelector('#jv_' + panKey);
    var te = wrap.querySelector('#jv_' + tiltKey);
    if (pe) pe.value = pr;
    if (te) te.value = tr;
    onCom(panKey, pr); onCom(tiltKey, tr);
  }

  // Typed values: clamped to the pad's range and rounded to its step, then the
  // knob follows. Applied on Enter, on leaving the box, and on the arrow keys.
  function fromInput(input, key, mn, mx, step, isPan) {
    var n = parseFloat(input.value);
    if (isNaN(n)) { return; }
    n = Math.max(mn, Math.min(mx, Math.round(n / step) * step));
    input.value = n;
    var f = (n - mn) / (mx - mn) * 100;
    if (isPan) { dot.style.left = f.toFixed(1) + '%'; }
    else       { dot.style.top  = (100 - f).toFixed(1) + '%'; }
    onCom(key, n);
  }
  [[panKey, panMin, panMax, panStep, true], [tiltKey, tiltMin, tiltMax, tiltStep, false]]
    .forEach(function(a) {
      var input = wrap.querySelector('#jv_' + a[0]);
      input.addEventListener('change', function() { fromInput(input, a[0], a[1], a[2], a[3], a[4]); });
      input.addEventListener('keydown', function(e) { if (e.key === 'Enter') { input.blur(); } });
    });

  function fromEvent(e) {
    var r = pad.getBoundingClientRect();
    var src = e.touches ? e.touches[0] : e;
    applyXY(src.clientX - r.left, src.clientY - r.top);
  }

  pad.addEventListener('mousedown',  function(e){ _joyActive=true; fromEvent(e); });
  pad.addEventListener('touchstart', function(e){ _joyActive=true; fromEvent(e); e.preventDefault(); }, {passive:false});
  if (!pad._joyDoc) {
    pad._joyDoc = true;
    document.addEventListener('mousemove',  function(e){ if(_joyActive) fromEvent(e); });
    document.addEventListener('touchmove',  function(e){ if(_joyActive){ fromEvent(e); e.preventDefault(); }}, {passive:false});
    document.addEventListener('mouseup',  function(){ _joyActive=false; });
    document.addEventListener('touchend', function(){ _joyActive=false; });
  }
  return wrap;
}

function build(vals) {
  // ── Bool toggles ──
  const tc = document.getElementById('booltoggles');
  tc.innerHTML = '';
  TOGGLES.forEach(([key, label, desc]) => {
    const on = vals[key] === true || vals[key] === 'true';
    const row = document.createElement('div');
    row.className = 'togrow'; row.title = desc;
    row.innerHTML =
      '<span class="rowlabel">' + label + '</span>' +
      '<div class="tog-wrap">' +
      '<span id="lbl_' + key + '" style="font-size:11px;font-weight:600;min-width:28px;text-align:right;color:' + (on?'#e8c040':'#555') + '">' + (on?'ON':'OFF') + '</span>' +
      '<label class="toggle"><input type="checkbox" id="tog_' + key + '" ' + (on?'checked':'') + ' onchange="setBool(\'' + key + '\',this.checked)">' +
      '<span class="tog-track"></span></label></div>';
    tc.appendChild(row);
  });

  // ── Sliders (with joystick injected before View group) ──
  const c = document.getElementById('sliders');
  c.innerHTML = '';
  let grp = null;
  PARAMS.forEach(([key, label, mn, mx, step, group]) => {
    if (group !== grp) {
      grp = group;
      const d = document.createElement('div');
      d.className = 'grp'; d.textContent = group;
      c.appendChild(d);
      if (group === 'View') c.appendChild(buildJoystick(vals));
    }
    const v = vals[key] !== undefined ? vals[key] : ((+mn + +mx) / 2);
    const row = document.createElement('div');
    row.className = 'row';
    row.innerHTML =
      '<div class="lbl"><span>' + label + '</span>' +
      '<span class="val" id="v_' + key + '">' + fmt(v, step) + '</span></div>' +
      '<input type="range" id="s_' + key + '" min="' + mn + '" max="' + mx + '" step="' + step + '" value="' + v + '"' +
      ' oninput="onIn(\'' + key + '\',this.value,' + step + ')"' +
      ' onchange="onCom(\'' + key + '\',this.value)">';
    c.appendChild(row);
  });

  // ── Log toggle ──
  const ll = vals.log_level || 'info';
  const isDbg = ll === 'debug';
  document.getElementById('logtoggle').checked = isDbg;
  document.getElementById('loglabel').textContent = isDbg ? 'DEBUG' : 'INFO';
  document.getElementById('loglabel').style.color = isDbg ? '#e8c040' : '#555';
}

function onIn(key, v, step) {
  document.getElementById('v_' + key).textContent = fmt(v, step);
}

// Every change goes through here, so the unsaved highlight is always current.
function pushSetting(key, value) {
  return fetch('set?key='+encodeURIComponent(key)+'&value='+encodeURIComponent(value))
    .catch(e => console.warn('set', e))
    .finally(refreshUnsaved);
}

let _unsaved = [];
const SAVE_LABEL = '\u{1F4BE}\u00a0 Save to settings.yaml';
function refreshUnsaved() {
  return fetch('unsaved').then(r => r.json()).then(d => {
    _unsaved = d.keys || [];
    document.querySelectorAll('.unsaved').forEach(el => el.classList.remove('unsaved'));
    _unsaved.forEach(key => {
      const el = document.getElementById('s_' + key) || document.getElementById('tog_' + key)
              || document.getElementById('jv_' + key);
      const row = el && el.closest('.row, .togrow, .joy-wrap');
      if (row) row.classList.add('unsaved');
    });
    const btn = document.getElementById('savebtn');
    const n = _unsaved.length;
    btn.classList.toggle('pending', n > 0);
    btn.textContent = n ? '\u{1F4BE}\u00a0 Save ' + n + ' unsaved change' + (n > 1 ? 's' : '')
                        : SAVE_LABEL;
    btn.title = n ? 'Live now, but lost on restart until saved: ' + _unsaved.join(', ') : '';
  }).catch(e => console.warn('unsaved', e));
}
window.addEventListener('beforeunload', e => {
  if (_unsaved.length) { e.preventDefault(); e.returnValue = ''; }
});

const _t = {};
function onCom(key, value) {
  clearTimeout(_t[key]);
  _t[key] = setTimeout(() => pushSetting(key, value), 60);
}

function setBool(key, on) {
  const lbl = document.getElementById('lbl_' + key);
  if (lbl) { lbl.textContent = on ? 'ON' : 'OFF'; lbl.style.color = on ? '#e8c040' : '#555'; }
  pushSetting(key, on ? 'true' : 'false');
}

function setLog(isDebug) {
  const level = isDebug ? 'debug' : 'info';
  document.getElementById('loglabel').textContent = isDebug ? 'DEBUG' : 'INFO';
  document.getElementById('loglabel').style.color = isDebug ? '#e8c040' : '#555';
  pushSetting('log_level', level);
}

function doSave() {
  const btn = document.getElementById('savebtn');
  const msg = document.getElementById('savemsg');
  btn.disabled = true;
  msg.style.color = '#888'; msg.textContent = 'saving\u2026';
  fetch('save', {method:'POST'})
    .then(r => r.json())
    .then(d => {
      msg.style.color = d.ok ? '#5c5' : '#c55';
      msg.textContent = d.ok ? '\u2713 saved' : '\u2717 ' + (d.error || 'error');
      refreshUnsaved();
    })
    .catch(() => { msg.style.color='#c55'; msg.textContent='\u2717 request failed'; })
    .finally(() => { btn.disabled = false; });
}

function doReset() {
  if (!confirm('Delete runtime_overrides.yaml and revert every slider to the ' +
               'HA Configuration tab values / shipped defaults?')) return;
  const btn = document.getElementById('resetbtn');
  const msg = document.getElementById('savemsg');
  btn.disabled = true;
  msg.style.color = '#888'; msg.textContent = 'resetting\u2026';
  fetch('reset_overrides', {method:'POST'})
    .then(r => r.json())
    .then(d => {
      if (d.ok) { location.reload(); }
      else { msg.style.color='#c55'; msg.textContent='\u2717 ' + (d.error || 'error'); }
    })
    .catch(() => { msg.style.color='#c55'; msg.textContent='\u2717 request failed'; })
    .finally(() => { btn.disabled = false; });
}

function loadEffective() {
  fetch('effective').then(r=>r.json()).then(function(rows){
    const box = document.getElementById('efftable');
    if (!rows.length) { box.textContent = 'unavailable'; return; }
    const over = rows.filter(r => r.source !== 'default');
    let html = '';
    html += '<div class="effnote">' + (over.length
        ? '<b>' + over.length + '</b> of ' + rows.length + ' overridden by a file — '
          + 'these beat the shipped defaults. Reset clears the file-based ones.'
        : 'All ' + rows.length + ' gesture settings are at their shipped defaults.')
      + '</div>';
    rows.forEach(function(r){
      const isDef = r.source === 'default';
      html += '<div class="effrow">'
        + '<span class="effkey">' + r.key + '</span>'
        + '<span><span class="effval">' + r.value + '</span> '
        + '<span class="effsrc ' + (isDef ? 'src-default' : 'src-file') + '">'
        + r.source + '</span></span></div>';
    });
    box.innerHTML = html;
  }).catch(function(){
    document.getElementById('efftable').textContent = 'unavailable';
  });
}

document.getElementById('effbox').addEventListener('toggle', function(){
  if (this.open) loadEffective();
});

fetch('settings').then(r=>r.json()).then(build).catch(()=>build({})).then(refreshUnsaved);

// Show capture button only when recorder is active
fetch('recorder_status').then(r=>r.json()).then(function(d){
  if(d.active) document.getElementById('capturebtn').style.display='';
}).catch(function(){});

function doCapture() {
  var btn = document.getElementById('capturebtn');
  var msg = document.getElementById('capturemsg');
  var label = prompt('Test case label (e.g. snap_right_arm):', 'manual');
  if (label === null) return;
  btn.disabled = true;
  msg.style.color='#888'; msg.textContent='saving…';
  fetch('capture', {method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({label: label})})
    .then(function(r){return r.json();})
    .then(function(d){
      msg.style.color = d.ok ? '#5c5' : '#c55';
      msg.textContent = d.ok ? '✓ saved: '+d.file.split('/').pop() : '✗ '+(d.error||'error');
    })
    .catch(function(){ msg.style.color='#c55'; msg.textContent='✗ request failed'; })
    .finally(function(){ btn.disabled=false; });
}

// ── Recent gestures ─────────────────────────────────────────────────────────
// One card per gesture that fired, newest first. Intended / Not intended
// writes the same label the /label page does, on that gesture's recording.
const GNAME = {snap:'Endora', double_snap:'Double Endora', hold:'Hold',
               folded_arms:'Jeannie', raise_both:'Both up', t_pose:'T-pose',
               cross_arms:'Crossed'};
let _recentSig = '';
function loadRecent() {
  fetch('recent_gestures').then(r => r.json()).then(rows => {
    const sig = JSON.stringify(rows.map(r => [r.name, r.label, r.photo]));
    if (sig === _recentSig) return;            // nothing changed: no flicker
    _recentSig = sig;
    const list = document.getElementById('rlist');
    if (!rows.length) { list.innerHTML = '<div class="rempty">nothing has fired yet</div>'; return; }
    list.innerHTML = '';
    rows.forEach(r => {
      const card = document.createElement('div');
      card.className = 'rcard' + (r.label ? ' ' + r.label : '');
      const when = new Date(r.ts * 1000).toLocaleTimeString([], {hour:'numeric', minute:'2-digit', second:'2-digit'});
      const pic = r.photo
        ? '<img src="captures/' + r.photo + '" title="open full size" onclick="window.open(this.src)">'
        : '<div class="rnophoto">no photo kept</div>';
      card.innerHTML = pic +
        '<div class="rmeta"><span class="rg">' + (GNAME[r.gesture] || r.gesture) + '</span>' +
        '<span class="rt">' + when + '</span></div>' +
        '<div class="rbtns">' +
        '<button class="yes' + (r.label === 'intended' ? ' on' : '') + '">&#10003; Intended</button>' +
        '<button class="no' + (r.label === 'not_intended' ? ' on' : '') + '">&#10007; Not intended</button></div>';
      const [yes, no] = card.querySelectorAll('.rbtns button');
      yes.onclick = () => setRecentLabel(r, 'intended');
      no.onclick  = () => setRecentLabel(r, 'not_intended');
      list.appendChild(card);
    });
  }).catch(e => console.warn('recent', e));
}
function setRecentLabel(r, label) {
  // Clicking the label it already has clears it.
  const next = r.label === label ? null : label;
  Promise.all((r.names || [r.name]).map(name =>
      fetch('label/set', {method:'POST', headers:{'Content-Type':'application/json'},
                          body: JSON.stringify({name: name, label: next, note: 'from debug page'})})))
    .then(() => { _recentSig = ''; loadRecent(); })
    .catch(e => console.warn('label', e));
}
loadRecent();
setInterval(loadRecent, 5000);

// "Missed one": nothing fired, so there is no gesture to label — save the
// last 15 seconds as a recording instead, which can be replayed later.
function doMissed() {
  const msg = document.getElementById('missmsg');
  msg.style.color = '#888'; msg.textContent = 'saving…';
  fetch('capture', {method:'POST', headers:{'Content-Type':'application/json'},
                    body: JSON.stringify({label: 'missed'})})
    .then(r => r.json())
    .then(d => {
      msg.style.color = d.ok ? '#59c' : '#c55';
      const n = (d.files || []).length;
      msg.textContent = d.ok ? '✓ saved the last 15 seconds' + (n > 1 ? ' for ' + n + ' people' : '')
                             : '✗ ' + (d.error || 'error');
      setTimeout(() => { msg.textContent = ''; }, 5000);
    })
    .catch(() => { msg.style.color = '#c55'; msg.textContent = '✗ request failed'; });
}

// ── Download feedback ─────────────────────────────────────────────────────────
// Driven from JS so it works inside webviews (e.g. the HA mobile app) that
// ignore the <a download> attribute and Content-Disposition. We fetch the text,
// attempt a real file download via Blob (desktop + capable browsers), and also
// copy it to the clipboard as a fallback that works in the app — without ever
// rendering it inline in the page.
function downloadFeedback(ev) {
  if (ev) ev.preventDefault();
  var msg = document.getElementById('feedbackmsg');
  msg.style.color = '#888'; msg.textContent = 'fetching…';
  fetch('feedback/download')
    .then(function(r){ if(!r.ok) throw new Error('HTTP '+r.status); return r.text(); })
    .then(function(text){
      try {  // real file download (desktop + browsers that allow it)
        var url = URL.createObjectURL(new Blob([text], {type:'application/octet-stream'}));
        var a = document.createElement('a');
        a.href = url; a.download = 'feedback.jsonl';
        document.body.appendChild(a); a.click(); a.remove();
        setTimeout(function(){ URL.revokeObjectURL(url); }, 2000);
      } catch (e) {}
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text)
          .then(function(){ msg.style.color='#5c5'; msg.textContent='✓ downloaded + copied to clipboard'; })
          .catch(function(){ msg.style.color='#5c5'; msg.textContent='✓ download started'; });
      } else {
        msg.style.color='#5c5'; msg.textContent='✓ download started';
      }
    })
    .catch(function(e){ msg.style.color='#c55'; msg.textContent='✗ ' + (e.message || 'request failed'); });
}

// ── Live log ────────────────────────────────────────────────────────────────
(function() {
  var _since = 0;
  function pollLog() {
    fetch('log?since=' + _since)
      .then(function(r) { return r.json(); })
      .then(function(data) {
        if (data.entries && data.entries.length) {
          var box = document.getElementById('loglines');
          var auto = document.getElementById('autoscroll').checked;
          data.entries.forEach(function(e) {
            var d = document.createElement('div');
            d.className = 'logline ll-' + e.l;
            var t = new Date(e.t * 1000).toTimeString().slice(0, 8);
            d.textContent = t + ' [' + e.n + '] ' + e.m;
            box.appendChild(d);
          });
          while (box.children.length > 300) box.removeChild(box.firstChild);
          if (auto) box.scrollTop = box.scrollHeight;
          _since = data.next_since;
        }
      })
      .catch(function() {})
      .then(function() { setTimeout(pollLog, 1000); });
  }
  document.getElementById('clearlog').addEventListener('click', function() {
    document.getElementById('loglines').innerHTML = '';
  });
  pollLog();
})();

// ── Frame-by-frame polling ──────────────────────────────────────────────────
// Fetches individual JPEGs from the relative 'frame' endpoint at ~10 fps.
// Relative URL works through both HA ingress (HTTPS) and direct HTTP access.
// Avoids multipart/x-mixed-replace (Safari issues, ingress buffering) and
// mixed-content blocking (no hardcoded http:// stream URL needed).
(function() {
  var img = document.getElementById('streamimg');
  var _prevUrl = null;
  var _delay = 100;

  function fetchFrame() {
    fetch('frame?' + Date.now())
      .then(function(r) {
        if (!r.ok) throw new Error(r.status);
        return r.blob();
      })
      .then(function(blob) {
        var url = URL.createObjectURL(blob);
        img.src = url;
        if (_prevUrl) URL.revokeObjectURL(_prevUrl);
        _prevUrl = url;
        _delay = 100;
        setTimeout(fetchFrame, _delay);
      })
      .catch(function() {
        _delay = Math.min(_delay * 2, 5000);
        setTimeout(fetchFrame, _delay);
      });
  }
  fetchFrame();
})();
</script>
</body>
</html>"""


# ── Captures gallery ─────────────────────────────────────────────────────────

def _captures_html() -> str:
    return r"""<!DOCTYPE html>
<html>
<head>
<title>Endora Captures</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0d0d0d;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;
  color:#d0d0d0;padding:12px}
h2{font-size:13px;letter-spacing:3px;color:#555;font-weight:500;text-transform:uppercase;
  margin-bottom:12px}
#toolbar{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px;align-items:center}
#toolbar select,#toolbar button{
  background:#161616;border:1px solid #2a2a2a;color:#aaa;
  padding:5px 10px;border-radius:5px;font-size:12px;cursor:pointer}
#toolbar button:hover{background:#222}
#count{font-size:12px;color:#444}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.card{background:#111;border:1px solid #1e1e1e;border-radius:7px;overflow:hidden}
.card img{width:100%;display:block;min-height:120px;background:#0a0a0a;cursor:pointer}
.card img:hover{opacity:.85}
.meta{padding:8px 10px;font-size:11px;line-height:1.7}
.ev{font-weight:700;font-size:12px;margin-bottom:2px}
.ev-gesture{color:#5c5}
.ev-state{color:#e8c040}
.ev-pose_lost{color:#c55}
.kv{color:#555}
.kv b{color:#888}
#lightbox{
  display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);
  z-index:999;align-items:center;justify-content:center;cursor:zoom-out
}
#lightbox img{max-width:96vw;max-height:92vh;object-fit:contain}
#lightbox.open{display:flex}
</style>
</head>
<body>
<h2>Debug Captures</h2>
<div id="toolbar">
  <select id="filter">
    <option value="">All events</option>
    <option value="gesture">Gestures</option>
    <option value="state">State changes</option>
    <option value="pose_lost">Pose lost</option>
  </select>
  <button onclick="load()">&#8635; Refresh</button>
  <span id="count"></span>
</div>
<div id="grid"></div>
<div id="lightbox" onclick="this.classList.remove('open')">
  <img id="lbimg" src="" alt="">
</div>
<script>
var _all = [];
function evClass(ev) {
  if (ev.startsWith('gesture')) return 'ev-gesture';
  if (ev.startsWith('state'))   return 'ev-state';
  if (ev.startsWith('pose'))    return 'ev-pose_lost';
  return '';
}
function fmt(ts) {
  var d = new Date(ts * 1000);
  return d.toLocaleTimeString() + ' ' + d.toLocaleDateString();
}
function render(items) {
  var filt = document.getElementById('filter').value;
  var shown = filt ? items.filter(function(i){ return i.event_type.startsWith(filt); }) : items;
  document.getElementById('count').textContent = shown.length + ' / ' + items.length + ' frames';
  var g = document.getElementById('grid');
  g.innerHTML = '';
  shown.forEach(function(m) {
    var div = document.createElement('div');
    div.className = 'card';
    var ev = m.event_type || '';
    var meta = [
      ['time', fmt(m.timestamp || 0)],
      ['cam',  m.camera || '?'],
      ['arm',  m.arm_state || '?'],
      m.gesture ? ['gesture', m.gesture] : null,
      ['forearm_dy', (m.forearm_dy || 0).toFixed(3)],
      m.upright !== undefined && m.upright !== null ? ['upright', String(m.upright)] : null,
    ].filter(Boolean);
    div.innerHTML =
      '<img src="captures/' + encodeURIComponent(m.filename) + '" loading="lazy" ' +
        'onclick="zoom(this.src)" alt="">' +
      '<div class="meta"><div class="ev ' + evClass(ev) + '">' + ev + '</div>' +
      meta.map(function(kv){ return '<div class="kv"><b>' + kv[0] + ':</b> ' + kv[1] + '</div>'; }).join('') +
      '</div>';
    g.appendChild(div);
  });
}
function zoom(src) {
  document.getElementById('lbimg').src = src;
  document.getElementById('lightbox').classList.add('open');
}
function load() {
  fetch('captures/list')
    .then(function(r){ return r.json(); })
    .then(function(data){ _all = data; render(_all); })
    .catch(function(){ document.getElementById('count').textContent = 'error loading'; });
}
document.getElementById('filter').addEventListener('change', function(){ render(_all); });
load();
</script>
</body>
</html>"""


# ── HTTP handler ──────────────────────────────────────────────────────────────

class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/":
            html = (_HTML_TEMPLATE
                    .replace("__PARAMS_JSON__",     json.dumps(_PARAMS))
                    .replace("__TOGGLES_JSON__",    json.dumps(_TOGGLES))
                    .replace("__JOY_PARAMS_JSON__", json.dumps(_JOY_PARAMS))
                    )
            body = html.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/label":
            from cameras import labeler
            body = labeler.page()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/label/list":
            from cameras import labeler
            body = json.dumps(labeler.list_captures()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/label/trace":
            from cameras import labeler
            trace = labeler.load_trace(qs.get("name", [""])[0])
            body = json.dumps(trace or {"error": "not found"}).encode()
            self.send_response(200 if trace else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/label/summary":
            from cameras import labeler
            body = json.dumps(labeler.summary()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/label/export":
            # Everything at once, for pulling the labelled set off the box.
            from cameras import labeler
            body = json.dumps({"labels": labeler.get_labels(),
                               "summary": labeler.summary()}, indent=1).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Disposition",
                             'attachment; filename="capture_labels.json"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/settings":
            body = json.dumps(_current_values()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/quality":
            # Hourly detection-quality summaries — see cameras/quality.py.
            from cameras.quality import read_recent
            body = json.dumps(read_recent()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/recent_gestures":
            body = json.dumps(_recent_gestures()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/unsaved":
            body = json.dumps({"keys": _unsaved_keys()}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/version":
            from version import __version__
            body = json.dumps({"version": __version__}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/effective":
            body = json.dumps(_effective_settings()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/set":
            key   = qs.get("key",   [None])[0]
            value = qs.get("value", [None])[0]
            if key and value and _apply_setting(key, value):
                body = b'{"ok":true}'
                self.send_response(200)
            else:
                body = b'{"ok":false}'
                self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/frame":
            # Single JPEG — used by the JS frame-poller (works in all browsers
            # including Safari, and through HA ingress without mixed content).
            note_viewer()
            jpg = _compose()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpg)

        elif parsed.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    # Re-marked every frame: an MJPEG client is one long-lived
                    # request, so noting only the initial one would let the
                    # renderer idle out underneath a viewer still watching.
                    note_viewer()
                    jpg = _compose()
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                        + jpg + b"\r\n"
                    )
                    # Flush after every frame — without this the OS send-buffer
                    # holds the data until it fills (~8 KB), which can delay the
                    # first visible frame by several seconds and makes the browser
                    # show a blank image until the buffer finally drains.
                    self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        elif parsed.path == "/recorder_status":
            body = json.dumps({"active": _recorder is not None}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/feedback/download":
            try:
                # Rotate-on-download: back the current batch up to
                # feedback.jsonl.prev and start a fresh log. The backup is made
                # before the file is cleared, so a dropped connection or an
                # accidental re-download can't lose un-analysed data.
                if _feedback_logger is not None:
                    body = _feedback_logger.rotate()
                else:
                    from pathlib import Path as _Path
                    _fdir = _Path("/data") if _Path("/data").exists() else _Path(".")
                    fp = _fdir / "feedback.jsonl"
                    body = fp.read_bytes() if fp.exists() else b""
                if not body:
                    body = b"# no feedback logged yet\n"
                self.send_response(200)
                # octet-stream (not text/plain) so webviews — notably the HA
                # mobile app — always download the file instead of rendering it
                # inline in the page.
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Disposition", "attachment; filename=feedback.jsonl")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                msg = f"error reading feedback log: {e}".encode()
                self.send_response(500)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

        elif parsed.path == "/chime.wav" or parsed.path.startswith("/sound/"):
            # /chime.wav is the original single-sound path, kept because
            # installs carry that URL in Home Assistant's saved media player
            # config. /sound/<name> serves any bundled clip — a gesture with
            # its own sound needs more than one.
            from pathlib import Path as _Path
            name = ("chime.wav" if parsed.path == "/chime.wav"
                    else parsed.path[len("/sound/"):])
            static = _Path(__file__).parent / "static"
            clip = (static / name).resolve()
            # Confine to the static directory: the name arrives from a URL,
            # and "../" in it would otherwise read any file on the host.
            if clip.parent != static.resolve() or not clip.is_file():
                self.send_response(404); self.end_headers()
            else:
                body = clip.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", _AUDIO_TYPES.get(
                    clip.suffix.lower(), "application/octet-stream"))
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(body)

        elif parsed.path == "/log":
            since = float(qs.get("since", ["0"])[0])
            with _log_lock:
                entries = [e for e in _LOG_BUF if e["t"] > since]
            next_since = entries[-1]["t"] if entries else since
            body = json.dumps({"entries": entries, "next_since": next_since}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/captures":
            body = _captures_html().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path == "/captures/list":
            items = _frame_capture.list_captures() if _frame_capture else []
            body = json.dumps(items).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif parsed.path.startswith("/captures/") and parsed.path.endswith(".jpg"):
            filename = parsed.path[len("/captures/"):]
            jpg = _frame_capture.get_jpeg(filename) if _frame_capture else None
            if jpg:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "max-age=3600")
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_response(404)
                self.end_headers()

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/label/set":
            from cameras import labeler
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length)) if length else {}
            except Exception:
                payload = {}
            ok = labeler.set_label(str(payload.get("name", "")),
                                   payload.get("label"),
                                   str(payload.get("note", "")))
            body = json.dumps({"ok": ok}).encode()
            self.send_response(200 if ok else 400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/label/last":
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length)) if length else {}
            except Exception:
                payload = {}
            result = _label_last(str(payload.get("label", "")))
            body = json.dumps(result).encode()
            self.send_response(200 if result["ok"] else 409)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/capture":
            if _recorder is None:
                body = json.dumps({
                    "ok": False,
                    "error": "recorder not active — set ENDORA_RECORD_TESTS=1 and restart",
                }).encode()
                self.send_response(503)
            else:
                import urllib.parse as _up
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw) if raw else {}
                except Exception:
                    payload = {}
                label = str(payload.get("label", "manual")).strip() or "manual"
                saved = _recorder.manual_capture(label=label)
                if saved:
                    body = json.dumps({"ok": True, "file": str(saved[0]),
                                       "files": [str(p) for p in saved]}).encode()
                    self.send_response(200)
                else:
                    body = json.dumps({"ok": False, "error": "buffer empty"}).encode()
                    self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path == "/feedback":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw) if raw else {}
            except Exception:
                payload = {}
            label = payload.get("label", "")
            # Diagnostic: log every feedback POST with the server port it hit.
            # Ingress (HA app) = 8766, direct web page = 8765 — lets us confirm
            # from the live log whether the app's button press reaches the server.
            try:
                _port = self.server.server_address[1]
            except Exception:
                _port = -1
            log.info("[feedback] POST label=%r (port %d)", label, _port)
            if _feedback_logger is None:
                body = json.dumps({"ok": False, "error": "feedback logger not active"}).encode()
                self.send_response(503)
            elif label == "fp":
                ok = _feedback_logger.mark_false_positive()
                body = json.dumps({"ok": ok, "msg": "marked as false positive" if ok else "no gesture has fired yet to mark"}).encode()
                self.send_response(200)
            elif label == "fn":
                hint = str(payload.get("hint", "unknown"))
                ok = _feedback_logger.mark_false_negative(gesture_hint=hint)
                body = json.dumps({"ok": ok, "msg": "recorded as missed gesture" if ok else "save failed — see add-on log"}).encode()
                self.send_response(200)
            elif label == "np":
                ok = _feedback_logger.mark_no_pose()
                body = json.dumps({"ok": ok, "msg": "recorded as no pose detected" if ok else "save failed — see add-on log"}).encode()
                self.send_response(200)
            elif label == "wg":
                intended = str(payload.get("intended", "unknown"))
                ok = _feedback_logger.mark_wrong_gesture(intended=intended)
                body = json.dumps({"ok": ok, "msg": "marked as wrong gesture" if ok else "no gesture has fired yet to mark"}).encode()
                self.send_response(200)
            else:
                body = json.dumps({"ok": False, "error": "unknown label"}).encode()
                self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path == "/save":
            ok, err = _save_to_yaml()
            if ok:
                _mark_saved()
                body = b'{"ok":true}'
                self.send_response(200)
            else:
                log.warning("Save failed: %s", err)
                body = json.dumps({"ok": False, "error": err}).encode()
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path == "/reset_overrides":
            ok, err = _reset_overrides()
            if ok:
                _mark_saved()
                body = b'{"ok":true}'
                self.send_response(200)
            else:
                log.warning("Reset overrides failed: %s", err)
                body = json.dumps({"ok": False, "error": err}).encode()
                self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


# ── Start ─────────────────────────────────────────────────────────────────────

def start(port: int, ingress_port: int = 8766) -> None:
    class _Server(socketserver.ThreadingMixIn, HTTPServer):
        daemon_threads = True

    # Attach the in-browser log handler to the root logger so all log records
    # flow into the ring buffer regardless of which module emitted them.
    _handler = _LogHandler()
    _handler.setLevel(logging.DEBUG)
    logging.getLogger().addHandler(_handler)

    # Debug stream server (direct access)
    debug_server = _Server(("0.0.0.0", port), _Handler)
    threading.Thread(target=debug_server.serve_forever, daemon=True,
                     name="DebugServer").start()
    log.info("Debug stream: http://%s:%d/", _host_ip, port)

    # Ingress server (HA sidebar) — serves the full debug UI directly so it
    # works through HA's HTTPS ingress proxy without popup/mixed-content issues.
    # All URLs in the HTML are relative (/stream, /settings, /set, /save) so
    # they resolve correctly whether accessed via ingress or the direct port.
    #
    # Only under the Supervisor. Nothing proxies this port in the standalone
    # deployment, where it would be a duplicate of the UI already served
    # above — and that deployment runs with network_mode: host, so it would
    # be claiming a real port on the Jetson to serve a page nothing links to.
    if not deployment.is_addon():
        log.info("Ingress listener skipped (not an add-on) — debug UI is on port %d", port)
        return

    ingress_server = _Server(("0.0.0.0", ingress_port), _Handler)
    threading.Thread(target=ingress_server.serve_forever, daemon=True,
                     name="IngressServer").start()
    log.info("Ingress (sidebar): port %d serving full debug UI", ingress_port)
