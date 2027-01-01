"""
core/fusion.py

Two-camera gesture fusion with single-camera fallback.

Single-camera mode activates automatically when both RTSP URLs are identical,
or when single_camera_mode is set to true in config. In this mode a gesture
fires as soon as one camera sustains it, without waiting for a second source.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from core.state_machine import Gesture, StateMachineConfig

log = logging.getLogger(__name__)

# Two cameras must report the same gesture within this long of each other.
_AGREEMENT_WINDOW_S = 1.0
# The state machine's own gate of the same name, so the two cannot drift apart.
_CROSS_GESTURE_COOLDOWN_S = StateMachineConfig.cross_gesture_cooldown_s


class GestureFusion:
    def __init__(self, settings, on_gesture: Callable[[Gesture, float, list], None],
                 on_suppressed: Optional[Callable[[str, str], None]] = None):
        self.s = settings
        self.on_gesture = on_gesture
        # Reports a gesture that fired in the analyser but was dropped here.
        self.on_suppressed = on_suppressed
        self._lock = threading.Lock()

        # Detect single-camera mode automatically
        self._single_cam = (
            settings.single_camera_mode or
            settings.rtsp_url_a == settings.rtsp_url_b
        )
        if self._single_cam:
            log.info("Single-camera mode active — gesture fires from one source")
        else:
            log.info("Dual-camera mode active — both cameras used for fusion")

        self._pending: Dict[Gesture, List[Tuple[float, float, str]]] = {
            g: [] for g in Gesture
        }
        self._last_emitted: Dict[Gesture, float] = {g: 0.0 for g in Gesture}
        # Tracks the last time ANY gesture fired — blocks all gestures during cooldown.
        # This prevents a second gesture (e.g. wave) firing immediately after the
        # first (e.g. snap) because the motion that triggered the first gesture
        # produces residual velocity that crosses the wave threshold a frame later.
        self._last_emitted_any: float = 0.0
        self.total_emitted = 0

    def receive(self, gesture: Gesture, confidence: float, source: str):
        with self._lock:
            now = time.monotonic()

            # ── Global cooldown check FIRST ───────────────────────────────
            # A single cooldown window covers ALL gesture types.  Per-gesture
            # clocks are kept for logging/stats but the global gate fires first.
            # Cross-gesture cooldown: deliberately much shorter than the
            # per-gesture one below. Its job is only to stop the residual
            # motion of one gesture immediately triggering a different one.
            # At the full cooldown_s it did far more than that — a single
            # spurious CROSS_ARMS swallowed a real SNAP for two seconds,
            # after the chime had already played, which reads as "the sound
            # fired but nothing happened".
            cross_cd = _CROSS_GESTURE_COOLDOWN_S
            global_elapsed = now - self._last_emitted_any
            if global_elapsed < cross_cd:
                reason = (f"cross-gesture cooldown, {cross_cd - global_elapsed:.1f}s "
                          f"remaining")
                log.info("Gesture %s suppressed: %s", gesture, reason)
                if self.on_suppressed:
                    self.on_suppressed(gesture.name, reason)
                return

            # Per-gesture cooldown (secondary, guards same-gesture repeats)
            if now - self._last_emitted[gesture] < self.s.cooldown_s:
                reason = (f"cooldown for this gesture, "
                          f"{self.s.cooldown_s - (now - self._last_emitted[gesture]):.1f}s "
                          f"remaining")
                log.info("Gesture %s suppressed: %s", gesture, reason)
                if self.on_suppressed:
                    self.on_suppressed(gesture.name, reason)
                return

            window = _AGREEMENT_WINDOW_S
            self._pending[gesture] = [
                (ts, conf, src)
                for ts, conf, src in self._pending[gesture]
                if now - ts < window
            ]
            self._pending[gesture].append((now, confidence, source))

            candidates = self._pending[gesture]
            sources = list({src for _, _, src in candidates})
            avg_conf = sum(c for _, c, _ in candidates) / len(candidates)

            both_agree = len(sources) >= 2
            if self._single_cam:
                # Analyser sustain already filters noise — fire immediately
                should_emit = len(candidates) >= 1
            else:
                should_emit = both_agree or len(candidates) >= 3

            if not should_emit:
                return

            boost = 1.15 if both_agree else 1.0
            final_conf = min(1.0, avg_conf * boost)

            # Mark emitted BEFORE calling callback to block any re-entrant
            # candidates that arrive while the callback is executing
            self._last_emitted[gesture] = now
            self._last_emitted_any = now
            self._pending[gesture].clear()
            self.total_emitted += 1

            log.info("✓ GESTURE: %s  confidence=%.2f  cameras=%s",
                     gesture, final_conf, sorted(sources))

        # Call outside the lock
        self.on_gesture(gesture, final_conf, sources)
