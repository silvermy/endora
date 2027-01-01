"""
config/registry.py

Single source of truth for every Endora setting: name, type, default,
description, and (for the subset that are user- or debug-page-tunable)
UI metadata. `Settings` (settings.py), config.json's options/schema blocks,
and debug_server.py's slider/joystick/toggle lists are all derived from
or checked against this list — see tests/test_registry_sync.py.

Only what depends on the room, the hardware or taste belongs here. Until
1.9.225 every detection threshold was a setting too; they were fitted to
recorded gestures and only make sense together, so they are now fixed as the
defaults of ArmTrackerConfig, StateMachineConfig and the constants at the top of
cameras/analyser.py. Refit them there, against the recordings in tests/.

Adding a new setting: add one SettingField entry here. Set user_facing=True
to expose it in the HA Configuration tab (regenerate config.json via
scripts/gen_config_json.py), and set ui=UIMeta(...) to also expose it as a
debug-page slider/joystick/toggle. Never rename an existing `key` — real
installs have it saved in /data/options.json and/or
/data/runtime_overrides.yaml.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional


@dataclass(frozen=True)
class UIMeta:
    label: str
    kind: Literal["slider", "joystick_x", "joystick_y", "toggle"]
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    ui_group: Optional[str] = None
    description: Optional[str] = None
    # Explicit render position among other fields of the same `kind` — the
    # debug page groups sliders by ui_group and assumes same-group entries
    # are contiguous, so order can't be left to registry declaration order
    # (which is grouped by setting *category*, not UI group).
    order: int = 0


@dataclass(frozen=True)
class SettingField:
    key: str
    type: type
    default: Any
    doc: str
    group: Optional[str] = None
    user_facing: bool = False
    enum: Optional[tuple] = None
    ui: Optional[UIMeta] = None
    deprecated: bool = False


REGISTRY: list[SettingField] = [
    # ── RTSP ─────────────────────────────────────────────────────────────
    SettingField("rtsp_url_a", str, "rtsp://user:pass@192.168.1.100:554/stream1",
                  "RTSP stream URL (required)", group="RTSP", user_facing=True),
    SettingField("rtsp_url_b", str, "rtsp://user:pass@192.168.1.100:554/stream1",
                  "Second camera; set equal to A for single-camera mode", group="RTSP", user_facing=True),
    SettingField("rtsp_transport", str, "tcp",
                  "RTSP transport protocol", group="RTSP"),

    # ── Frame ────────────────────────────────────────────────────────────
    SettingField("frame_crop_bottom", float, 0.0, "% of frame to crop from bottom", group="Frame",
                  user_facing=True,
                  ui=UIMeta("Crop bottom (%)", "slider", 0, 60, 1, "View", order=12)),

    # ── Pose (arm-raise detection) ──────────────────────────────────────
    SettingField("yolo_pose_model", str, "yolo11s-pose.onnx",
                  "Pose model: yolo11n-pose.onnx (fast/nano) or yolo11s-pose.onnx (accurate/small)",
                  group="Pose", user_facing=True,
                  enum=("yolo11n-pose.onnx", "yolo11s-pose.onnx")),
    SettingField("yolo_conf", float, 0.30,
                  "Minimum YOLO detection confidence (0-1)", group="Pose", user_facing=True,
                  ui=UIMeta("YOLO confidence", "slider", 0.10, 0.80, 0.01, "Body", order=9)),
    SettingField("yolo_keep_conf", float, 0.22,
                  "Detection confidence needed to KEEP a person already being tracked "
                  "(starting a new track still needs yolo_conf x 1.3). Folded arms on "
                  "the couch measured 0.23-0.29 and were dropped at the old 0.29",
                  group="Pose",
                  ui=UIMeta("Keep-tracking confidence", "slider", 0.05, 0.60, 0.01, "Body", order=10)),
    SettingField("yolo_imgsz", str, "480",
                  "Inference resolution — only bundled sizes actually take "
                  "effect (others silently fall back to 640 on aarch64, "
                  "since there is no runtime export there)",
                  group="Pose", user_facing=True,
                  enum=("320", "480", "640")),
    SettingField("yolo_execution_provider", str, "auto",
                  "ONNX Runtime execution provider. 'auto' uses the GPU when this "
                  "onnxruntime build has one and the CPU otherwise, so it is correct "
                  "on both a Pi and a Jetson; the explicit values exist to pin or "
                  "rule out a provider when debugging",
                  group="Pose", enum=("auto", "tensorrt", "cuda", "cpu")),
    SettingField("yolo_max_skip", int, 4,
                  "Run YOLO at least every N frames even with no motion", group="Pose", user_facing=True),
    SettingField("yolo_max_skip_active", int, 1,
                  "Run YOLO at least every N frames while a person is tracked. A "
                  "sweep is only measurable if several samples land inside it, and "
                  "during the ascent the arm is still DOWN, so nothing else forces "
                  "a run — 1 means every frame once somebody is in view, while an "
                  "empty room stays on the cheaper yolo_max_skip heartbeat",
                  group="Pose", user_facing=True),
    SettingField("crop_refine_enable", bool, False,
                  "Re-run pose on a crop around each under-resolved person. A "
                  "full-frame pass scales the whole image into one square input, "
                  "so someone across the room lands on a few dozen rows — the "
                  "regime where a pose model stops locating an elbow and starts "
                  "placing it on the shoulder-wrist line",
                  group="Pose", user_facing=True),
    # ── Raise geometry (v1.9.121 rewrite) ────────────────────────────────
    # elevation = (shoulder_y - wrist_y) / |shoulder - wrist|, measured in
    # pixels: the sine of the arm's angle above horizontal. Dimensionless,
    # so it needs no body-size or frame-size scaling.
    SettingField("raise_elevation_min", float, 0.85,
                  "How far above horizontal an arm must point to count as raised "
                  "(1.0 = straight up, 0.85 ~ 58 degrees, 0.70 ~ 45 degrees). "
                  "Replaces the old frame-fraction margins",
                  group="Pose", user_facing=True,
                  ui=UIMeta("Arm raise angle", "slider", 0.30, 1.0, 0.01, "Gesture", order=0)),

    # ── Hands (gesture classification) ──────────────────────────────────

    # ── Gesture thresholds ───────────────────────────────────────────────
    SettingField("flip_image", bool, False, "Rotate frame 180 degrees", group="Gesture", user_facing=True),

    # ── Hysteresis timing ────────────────────────────────────────────────

    # ── Fusion ───────────────────────────────────────────────────────────
    SettingField("cooldown_s", float, 2.0,
                  "Minimum seconds between any two gestures", group="Fusion", user_facing=True,
                  ui=UIMeta("Cooldown (s)", "slider", 0, 10, 0.25, "Gesture", order=3)),
    SettingField("gesture_snap_enable", bool, True,
                  "Fire the SNAP gesture. Turn off gestures you do not use — they still send HA events and can suppress ones you do use",
                  group="Gesture", user_facing=True),
    SettingField("gesture_hold_enable", bool, True,
                  "Fire the HOLD gesture. Turn off gestures you do not use — they still send HA events and can suppress ones you do use",
                  group="Gesture", user_facing=True),
    SettingField("gesture_double_snap_enable", bool, True,
                  "Fire the DOUBLE_SNAP gesture. Turn off gestures you do not use — they still send HA events and can suppress ones you do use",
                  group="Gesture", user_facing=True),
    SettingField("gesture_cross_arms_enable", bool, True,
                  "Fire the CROSS_ARMS gesture. Turn off gestures you do not use — they still send HA events and can suppress ones you do use",
                  group="Gesture", user_facing=True),
    SettingField("gesture_t_pose_enable", bool, True,
                  "Fire the T_POSE gesture. Turn off gestures you do not use — they still send HA events and can suppress ones you do use",
                  group="Gesture", user_facing=True),
    SettingField("gesture_raise_both_enable", bool, True,
                  "Fire the RAISE_BOTH gesture. Turn off gestures you do not use — they still send HA events and can suppress ones you do use",
                  group="Gesture", user_facing=True),
    SettingField("gesture_folded_arms_enable", bool, True,
                  "Fire the FOLDED_ARMS gesture — hands folded together at the chest, "
                  "facing the camera, sitting or standing. Reclining is excluded on "
                  "purpose: lying down, forearms on the chest look identical",
                  group="Gesture", user_facing=True),
    SettingField("folded_nod_min_dip", float, 0.20,
                  "FOLDED_ARMS: how far the head must dip towards the shoulders and come "
                  "back, in shoulder widths, to count as a nod. Deliberate Jeannies "
                  "measured 0.24-0.32; glancing down at a phone in the lap 0.10-0.13. "
                  "Each held fold without one logs the largest dip measured",
                  group="Gesture",
                  ui=UIMeta("Nod depth", "slider", 0.05, 0.50, 0.01, "Jeannie", order=14)),
    SettingField("single_camera_mode", bool, False,
                  "Run a single analyser using the full core count", group="Fusion", user_facing=True),

    # ── HA ───────────────────────────────────────────────────────────────
    SettingField("ha_event_name", str, "gesture_detected",
                  "HA event type fired on gesture", group="HA", user_facing=True),
    SettingField("ha_url", str, "http://supervisor/core/api", "HA core API base URL", group="HA"),

    # ── Fisheye dewarping ────────────────────────────────────────────────
    SettingField("dewarp_enable", bool, False,
                  "Enable fisheye dewarping", group="Dewarp", user_facing=True),
    SettingField("dewarp_fov", float, 180.0,
                  "Total lens FOV in degrees", group="Dewarp", user_facing=True),
    SettingField("dewarp_pan", float, 0.0,
                  "Virtual camera pan (+ = right, - = left)", group="Dewarp", user_facing=True,
                  # +/-90 covers real aiming into a 180-degree fisheye. At
                  # +/-30 a perfectly ordinary saved value like -35 fell
                  # outside the pad, so after a reload the knob rendered off
                  # its left edge instead of at the aimed position.
                  ui=UIMeta("Pan", "joystick_x", -90, 90, 1, order=0)),
    SettingField("dewarp_tilt", float, 30.0,
                  "Virtual camera tilt (+ = down toward floor)", group="Dewarp", user_facing=True,
                  # Symmetric about the default (30) so the knob starts on
                  # the pad's crosshair, and wide enough that a saved value
                  # cannot fall outside the pad (see Pan).
                  ui=UIMeta("Tilt", "joystick_y", -30, 90, 1, order=1)),
    SettingField("dewarp_roll", float, 0.0,
                  "Roll to level a tilted horizon", group="Dewarp", user_facing=True),
    SettingField("dewarp_vfov", float, 75.0,
                  "Virtual camera vertical FOV", group="Dewarp", user_facing=True,
                  ui=UIMeta("Vertical FOV (°)", "slider", 20, 100, 1, "View", order=11)),
    SettingField("dewarp_out_width", int, 1280,
                  "Output frame width of the dewarped image", group="Dewarp", user_facing=True),
    SettingField("dewarp_out_height", int, 480,
                  "Output frame height of the dewarped image", group="Dewarp", user_facing=True),

    # ── Low-light / night-vision enhancement ────────────────────────────
    SettingField("low_light_enhance", bool, False,
                  "CLAHE contrast boost before pose inference", group="Low-light", user_facing=True,
                  ui=UIMeta("CLAHE enhance", "toggle", order=0,
                            description="Boost local contrast before pose inference — helps dark "
                                        "clothing on dark backgrounds")),

    # ── Chime (arm-up audio feedback) ───────────────────────────────────
    SettingField("chime_enable", bool, False,
                  "Play a sound on arm-up detection", group="Chime", user_facing=True),
    SettingField("chime_entity_id", str, "",
                  "HA media_player entity to play chime on", group="Chime", user_facing=True),
    SettingField("chime_volume", int, 40,
                  "Chime volume 0-100", group="Chime", user_facing=True),
    SettingField("chime_debounce_s", float, 6.0,
                  "Min seconds between chimes — must exceed the clip length or one "
                  "sound runs into the next (the bundled chime is 4.0 s)",
                  group="Chime", user_facing=True),

    # ── Misc ─────────────────────────────────────────────────────────────
    SettingField("log_level", str, "info", "Log verbosity", group="Misc", user_facing=True,
                  enum=("debug", "info", "warning", "error")),
    SettingField("debug_port", int, 0,
                  "MJPEG debug stream port (0 = disabled)", group="Misc", user_facing=True),

    # ── Timing fields historically read via getattr() only — see
    # tests/test_registry_sync.py for why these must be real Settings fields ──
    SettingField("hold_duration_s", float, 3.0,
                  "Seconds after SNAP that arm must stay up to fire HOLD", group="Hysteresis", user_facing=True,
                  ui=UIMeta("Hold time (s)", "slider", 1.0, 6.0, 0.25, "Gesture", order=8)),
]

REGISTRY_BY_KEY: dict[str, SettingField] = {f.key: f for f in REGISTRY}


# Settings that decide whether a gesture fires. Logged at startup with the
# file each value came from: a stale entry in settings.yaml or
# runtime_overrides.yaml silently outranks a shipped default, and with
# nothing reporting that, three separate debugging sessions were spent
# chasing behaviour that no longer matched the code.
GESTURE_CRITICAL: list[str] = [
    "yolo_pose_model", "yolo_imgsz", "yolo_conf", "yolo_keep_conf",
    "raise_elevation_min", "folded_nod_min_dip", "cooldown_s",
    "gesture_snap_enable", "gesture_double_snap_enable",
    # HOLD fires hold_duration_s after a successful SNAP, from the same raised
    # arm, with its own HA event and chime. Someone who left their arm up
    # reads that as one gesture firing twice, so the log has to explain it.
    "gesture_hold_enable", "hold_duration_s",
    "gesture_cross_arms_enable", "gesture_t_pose_enable",
    "gesture_raise_both_enable", "gesture_folded_arms_enable",
    # The pose sample rate ceiling (see _StageTimer): a sweep is only
    # measurable if several samples land inside flourish_window_s, and
    # these two decide how often the model looks.
    "yolo_max_skip", "yolo_max_skip_active",
]

# Two copies of this list existed — one for the startup log, one for the
# debug page's /effective endpoint — and they drifted: HOLD was added to the
# first in v1.9.149 "so the log can explain HOLD" and never reached the
# second, so the page a user actually reads went on omitting it. The test
# that was supposed to guard the list checked only one copy.
