"""
config/settings.py

Hybrid pose+hands gesture detection settings.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from pathlib import Path

from config.registry import REGISTRY_BY_KEY

log = logging.getLogger(__name__)

HA_OPTIONS_PATH = Path("/data/options.json")


@dataclasses.dataclass
class Settings:
    # ── RTSP ──────────────────────────────────────────────────────────────
    rtsp_url_a: str = "rtsp://user:pass@192.168.1.100:554/stream1"
    rtsp_url_b: str = "rtsp://user:pass@192.168.1.100:554/stream1"
    # Advanced: override in settings.yaml if needed
    rtsp_transport: str = "tcp"

    # ── Frame ─────────────────────────────────────────────────────────────
    # Advanced: override in settings.yaml if needed
    frame_crop_bottom: float = 0.0

    # ── Pose (arm-raise detection) ────────────────────────────────────────
    # Advanced: override in settings.yaml if needed
    # YOLO pose model weights file.
    #   yolo11n-pose.onnx  — nano,  fastest (~25 ms/frame on Pi 5),  least accurate
    #   yolo11s-pose.onnx  — small, ~2× slower (~50 ms), noticeably better at
    #                        unusual poses (lounging, arm raised, blanket-covered).
    #                        Recommended if Pi 5 CPU headroom allows it.
    # Both models are bundled in the Docker image. Default is the small model:
    # the deployment scenario (reclined on a dark couch, blanket, low light)
    # is exactly where nano's keypoints get too noisy to classify reliably,
    # and the motion gate keeps the average CPU cost well below worst case.
    yolo_pose_model: str = "yolo11s-pose.onnx"
    # Minimum YOLO detection confidence (0–1). Raise to reduce false detections
    # from furniture/shadows, especially in low light. Default 0.25 is too
    # permissive; 0.45 filters most ghost detections without missing real people.
    yolo_conf: float = 0.30
    yolo_keep_conf: float = 0.22
    # Inference resolution (square). A string, not an int — HA presents this
    # as a fixed-choice dropdown (see config/registry.py's enum) rather than
    # a free-entry field, since only a size with a matching bundled/cached
    # .onnx actually takes effect (see Dockerfile); any other value silently
    # fell back to 640 on aarch64 before this was a dropdown, and that dead
    # end is exactly what this type change exists to prevent. Always cast
    # with int() at the point of use (see analyser.py).
    # 320 uses one-quarter the FLOPs of 640 — fastest, but may miss distant
    # or small people. 480 is a middle ground. 640 gives the most detail.
    # Default 480: at 320 a couch-distance person's wrist/elbow keypoints are
    # too coarse for reliable gesture geometry, especially in low contrast.
    yolo_imgsz: str = "480"
    # ONNX Runtime execution provider: "auto", "tensorrt", "cuda", "cpu".
    # "auto" is right almost everywhere — it picks the fastest provider the
    # installed onnxruntime actually has, which on a Pi is only ever the CPU
    # one. Pin a value when you need to prove where inference is running (or
    # force it off the GPU to compare). Also settable as YOLO_EXECUTION_PROVIDER.
    yolo_execution_provider: str = "auto"
    # Heartbeat: even with no motion, run YOLO at least every N frames so
    # slow arm lifts are eventually detected. 6 ≈ re-confirm every ~0.6s at 10fps.
    yolo_max_skip: int = 4
    yolo_max_skip_active: int = 1

    # ── Crop-then-pose refinement ─────────────────────────────────────────
    # A full-frame pass scales the whole image into the model's square input,
    # so how well a person resolves depends on how much of the frame they
    # fill, not on the camera's resolution. Someone at the far end of the
    # room lands on a few dozen rows, which is where the pose model stops
    # locating elbows and starts placing them on the shoulder-wrist line.
    # With this on, each under-resolved person is re-inferred on a crop of
    # their own detection box, which spends the same compute on far more
    # pixels of the person. Off by default: it costs an extra inference per
    # refined person, and the close-range case does not need it.
    crop_refine_enable: bool = False
    # ── Raise geometry ────────────────────────────────────────────────────
    # elevation = (shoulder_y - wrist_y) / |shoulder - wrist|, computed in
    # PIXELS: the sine of the arm's angle above horizontal. 1.0 = straight
    # up, 0.0 = level, -1.0 = hanging down. Dimensionless, so it means the
    # same thing at any camera distance, any frame shape, and in any posture
    # — standing, sitting or lying on a couch.
    raise_elevation_min: float = 0.85

    # ── Gesture thresholds ────────────────────────────────────────────────
    # Flip the image 180° (useful for cameras mounted upside-down).
    flip_image: bool = False
    # Seconds after SNAP that the arm must stay up to also fire HOLD.
    hold_duration_s: float = 3.0

    # ── Per-gesture enable ────────────────────────────────────────────────
    # A gesture you never perform is not free: it still fires HA events, and
    # an unwanted one used to suppress a real gesture through the shared
    # cooldown. Turn off whatever you don't use.
    gesture_snap_enable: bool = True
    gesture_hold_enable: bool = True
    gesture_double_snap_enable: bool = True
    gesture_cross_arms_enable: bool = True
    gesture_t_pose_enable: bool = True
    gesture_raise_both_enable: bool = True
    gesture_folded_arms_enable: bool = True
    # How far the head must dip while the arms are folded, in shoulder widths.
    folded_nod_min_dip: float = 0.20

    # ── Fusion ────────────────────────────────────────────────────────────
    # Advanced: override in settings.yaml if needed
    cooldown_s: float = 2.0
    single_camera_mode: bool = False

    # ── HA ────────────────────────────────────────────────────────────────
    ha_event_name: str = "gesture_detected"
    ha_url: str = "http://supervisor/core/api"

    # ── Fisheye dewarping ─────────────────────────────────────────────────
    # Converts raw equidistant fisheye → flat perspective before MediaPipe.
    # Requires the RAW fisheye RTSP stream (disable in-camera dewarping).
    # Maps are built once on the first frame — restart the add-on to apply
    # changes to pan/tilt/fov settings.
    dewarp_enable: bool = False
    # Total FOV of the fisheye lens in degrees (180 = hemisphere).
    dewarp_fov: float = 180.0
    # Virtual camera pan (+= right, -= left) and tilt (+= down toward floor).
    # Tune these to point the virtual viewport toward where you stand/sit.
    dewarp_pan: float = 0.0
    dewarp_tilt: float = 30.0
    # Roll to level a tilted horizon. + = clockwise, - = counter-clockwise.
    # If the scene leans to the right use a negative value (e.g. -20).
    dewarp_roll: float = 0.0
    # Virtual camera vertical FOV — wider sees more room, more distortion.
    dewarp_vfov: float = 75.0
    # Output frame size of the dewarped image.
    dewarp_out_width: int = 1280
    dewarp_out_height: int = 480

    # ── Low-light / night-vision enhancement ─────────────────────────────
    # CLAHE (Contrast Limited Adaptive Histogram Equalization) boosts local
    # contrast in dark/IR frames before MediaPipe inference.  Helps pose
    # detection in dim rooms without amplifying noise like a brightness boost.
    low_light_enhance: bool = False

    # ── Chime (arm-up audio feedback) ────────────────────────────────────
    # Set True to play a short sound when an arm-up is detected.
    chime_enable: bool = False
    # HA entity ID of the speaker to play the chime on.
    # Find it in HA → Settings → Devices & Services → Entities, filter by
    # "media_player".  Works with any HA-integrated speaker (Sonos,
    # Chromecast, Echo, HomePod, DLNA, Spotify Connect, etc.).
    # Example: "media_player.living_room_sonos"
    chime_entity_id: str = ""
    # Volume for the chime clip (0–100). This is the clip's OWN absolute
    # volume, not a percentage of what the speaker is currently playing —
    # Sonos applies it to the announcement and leaves the music untouched.
    # 40 is audible but not jarring when the TV is playing at normal levels;
    # start there rather than at 100, which is genuinely full output.
    chime_volume: int = 40
    # Minimum seconds between chimes — prevents rapid-fire if the arm
    # bobs up and down or two cameras both fire the transition. Must exceed
    # the clip's own length or one sound runs into the next; the bundled
    # chime is 4.0 s.
    chime_debounce_s: float = 6.0
    # ── Misc ──────────────────────────────────────────────────────────────
    log_level: str = "info"
    # Set to e.g. 8765 to enable MJPEG debug stream at http://homeassistant.local:8765/
    debug_port: int = 0

    @classmethod
    def load(cls) -> "Settings":
        data: dict = {}
        # Where each key's winning value came from. Attached to the instance
        # as `_sources` (deliberately NOT a dataclass field — the registry
        # sync test compares dataclass fields against the registry). Three
        # separate debugging dead-ends have been caused by a stale value in
        # one of these files silently outranking a shipped default with
        # nothing anywhere reporting it, so record it as we merge.
        sources: dict = {}

        yaml_path = Path("/data/settings.yaml")
        if yaml_path.exists():
            try:
                import yaml
                with open(yaml_path) as f:
                    data = yaml.safe_load(f) or {}
                sources.update({k: "settings.yaml" for k in data})
                log.info("Loaded settings from %s", yaml_path)
            except Exception as e:
                log.warning("Could not parse %s: %s", yaml_path, e)

        if HA_OPTIONS_PATH.exists():
            try:
                with open(HA_OPTIONS_PATH) as f:
                    options = json.load(f)
                data.update(options)
                sources.update({k: "options.json" for k in options})
                log.info("Loaded add-on options from %s", HA_OPTIONS_PATH)
            except Exception as e:
                log.warning("Could not parse %s: %s", HA_OPTIONS_PATH, e)

        # Runtime overrides — written by the debug page Save button.
        # Loaded last so they take priority over both settings.yaml and
        # options.json (which the HA Supervisor regenerates on every restart,
        # making direct patches to options.json non-persistent).
        runtime_path = Path("/data/runtime_overrides.yaml")
        if runtime_path.exists():
            try:
                import yaml
                with open(runtime_path) as f:
                    overrides = yaml.safe_load(f) or {}
                data.update(overrides)
                sources.update({k: "runtime_overrides.yaml" for k in overrides})
                log.info(
                    "Loaded runtime overrides from %s (%d keys)",
                    runtime_path, len(overrides),
                )
            except Exception as e:
                log.warning("Could not parse %s: %s", runtime_path, e)

        # Types come from the registry (config/registry.py), not
        # typing.get_type_hints(cls) — this is the single source of truth
        # every field's type is checked against (see test_registry_sync.py),
        # so a field declared in the registry but missing from this
        # dataclass can no longer be silently dropped during coercion.
        hints = {k: f.type for k, f in REGISTRY_BY_KEY.items()}

        # Say so, or a tuned value left in a file from when it was a setting
        # would look as if it still applied.
        ignored = sorted(k for k in data if k not in hints)
        if ignored:
            log.info("Ignoring %d names in the settings files that are not "
                     "settings (any more): %s", len(ignored), ", ".join(ignored))

        coerced: dict = {}
        for k, v in data.items():
            if k not in hints:
                continue
            t = hints[k]
            try:
                if t is int:   v = int(v)
                elif t is float: v = float(v)
                elif t is bool:
                    v = v.lower() in ("true","1","yes") if isinstance(v,str) else bool(v)
                elif t is str: v = str(v)
            except (ValueError, TypeError) as e:
                log.warning("Could not coerce %s=%r to %s: %s", k, v, t, e)
                continue
            coerced[k] = v

        instance = cls(**coerced)
        # Keys that were present in a file but never made it into the
        # dataclass (unknown or uncoercible) must not claim a source.
        instance._sources = {k: v for k, v in sources.items() if k in coerced}

        for var, field, cast in [
            ("RTSP_URL_A",  "rtsp_url_a",  str),
            ("RTSP_URL_B",  "rtsp_url_b",  str),
            ("HA_URL",      "ha_url",      str),
            ("LOG_LEVEL",   "log_level",   str),
            ("DEBUG_PORT",  "debug_port",  int),
            ("YOLO_EXECUTION_PROVIDER", "yolo_execution_provider", str),
        ]:
            val = os.environ.get(var)
            if val:
                try:
                    setattr(instance, field, cast(val))
                    instance._sources[field] = f"env:{var}"
                except (ValueError, TypeError):
                    pass

        return instance

    # ── Effective-value reporting ─────────────────────────────────────────

    def source_of(self, key: str) -> str:
        """Where this setting's live value came from: a filename, an env var,
        or "default" when nothing overrode the shipped value.
        """
        return getattr(self, "_sources", {}).get(key, "default")

    def effective(self, keys=None) -> dict:
        """{key: (value, source)} for *keys* (all registry keys by default).

        This is the answer to "what is this thing actually running?" — a
        question that previously required reading three files by hand.
        """
        if keys is None:
            keys = [f.key for f in REGISTRY_BY_KEY.values()]
        return {k: (getattr(self, k, None), self.source_of(k)) for k in keys}
