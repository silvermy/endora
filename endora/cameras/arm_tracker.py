"""
cameras/arm_tracker.py

Pure classifier: pose landmarks → ArmState.

No pose-backend dependency in the classifier itself — it takes a dict-like
landmarks object with x/y/visibility per landmark index, so tests can pass
fake landmarks without installing any inference library.

Geometry
--------
Everything is measured in PIXEL space and normalised by the person's own
arm length. That combination is what makes the thresholds mean the same
thing regardless of how far away the person is, what shape the frame is,
and whether they are standing, sitting or lying on a couch.

Landmarks arrive normalised to [0, 1] on each axis *independently*, so on a
non-square frame — e.g. the 1280x640 a fisheye dewarp produces — a distance
computed straight from them mixes two different units and is meaningless.
Converting to pixels first is not a detail; it is a correctness fix.

Two numbers describe an arm:

  elevation = (shoulder_y - wrist_y) / |shoulder - wrist|
      +1.0 = wrist straight above the shoulder, 0.0 = horizontal,
      -1.0 = hanging straight down. This is the sine of the arm's angle
      above the horizon: dimensionless, so distance and body size cancel.

  extension = |shoulder - wrist| / (|shoulder - elbow| + |elbow - wrist|)
      1.0 = perfectly straight arm, ~0.71 = elbow bent 90 degrees.
      A hand held against your own face scores low here, which is why no
      separate "wrist near the nose" veto is needed any more.

"Arm extended straight up" is then exactly: elevation high AND extension
high. There is no posture detection, no separate reclined threshold, and
no frame-fraction margin to re-tune whenever the camera moves.

Why image-vertical and not the body's own axis? Because raising your arm is
a statement about gravity, not anatomy. Standing, the two agree. Lying on a
couch they do not — and what the camera actually sees when someone reclined
raises their arm is the wrist moving up the frame, not along their spine.
Image-vertical is (modulo camera roll) world-vertical, so one threshold
covers every posture.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Deque, Optional, Protocol, Tuple

import numpy as np


class ArmState(Enum):
    DOWN        = auto()  # neither arm raised
    SINGLE_UP   = auto()  # one arm raised above head
    BOTH_UP     = auto()  # both arms raised above head
    T_POSE      = auto()  # both arms extended horizontal
    CROSS_ARMS  = auto()  # arms crossed in front of chest
    FOLDED_ARMS = auto()  # hands folded together at the chest, facing the camera


class Side(Enum):
    LEFT  = auto()
    RIGHT = auto()


@dataclass
class ArmReading:
    """Output of ArmTracker.classify()."""
    state: ArmState
    # For SINGLE_UP only: which arm is raised + wrist pixel location.
    raised_side: Optional[Side] = None
    wrist_x: float = 0.0
    wrist_y: float = 0.0
    # ── Primary geometry (SINGLE_UP; also populated for the raised side) ──
    # How far above horizontal the arm points: +1 straight up, 0 level,
    # -1 straight down. Scale-free and posture-free.
    elevation: float = 0.0
    # How straight the arm is: 1.0 fully extended, ~0.71 elbow at 90 degrees.
    extension: float = 0.0
    # Shoulder-to-wrist distance in pixels — used to normalise the movement
    # thresholds, and reported for diagnosing foreshortening.
    arm_len_px: float = 0.0
    # Forearm verticality (elbow_y - wrist_y, frame fraction). No longer used
    # for classification; kept because it is a genuine quantity and appears
    # in historical feedback logs.
    forearm_dy: float = 0.0
    # True if the body pose is upright (hips below shoulders, torso more
    # vertical than horizontal). Reported for diagnostics only — no
    # threshold depends on it any more.
    upright: bool = True
    # Palm roll from grlib hand landmarks; only populated when hand_lm is
    # provided to classify(). See _hand_snap_roll.
    snap_roll: float = 0.0
    # True when an arm is on its way up but not yet a confirmed raise — used
    # to fire the chime early to compensate for speaker latency.
    arm_rising: bool = False
    # ── Trajectory evidence (SINGLE_UP only) ─────────────────────────────
    #   rose_recently — this arm was seen low, or has climbed by
    #     rise_elevation_delta, within raise_travel_window_s. Distinguishes
    #     a deliberate lift from an arm that has simply been resting in a
    #     raised-looking position (armrest, backrest, propped on a cushion).
    #   wrist_still — the wrist has held position, so the arm is being HELD
    #     up rather than passing through on the way to grab something.
    rose_recently: bool = True
    wrist_still: bool = True
    # How much this arm's elevation has climbed within the rise window.
    rise_delta: float = 0.0
    # ── Flourish (the actual gesture: a sweep, not a held pose) ───────────
    # sweep_climb — elevation gained since this arm's lowest point inside
    #   flourish_window_s. A full sweep from hanging-down to straight-up is
    #   ~2.0; starting from an armrest, ~0.7.
    # sweep_rate  — that climb divided by how long it took, in elevation
    #   units per second. This is the number that separates a deliberate
    #   flourish from every static pose we have ever had trouble with: a
    #   resting arm's rate is ~0 no matter how much it looks like a raise.
    # Both are computed for whichever arm is highest, including while the
    # state is still DOWN, so the chime can fire on the way up.
    sweep_climb: float = 0.0
    sweep_rate: float = 0.0
    # True when the climb was progressive — the arm was actually observed
    # passing through intermediate elevations rather than jumping between
    # two extremes. A real sweep is progressive; a keypoint flickering
    # between a good and a garbage position is bimodal and is not, which is
    # what stops noise from being mistaken for a fast gesture.
    sweep_progressive: bool = False
    # For FOLDED_ARMS only. Jeannie is folded arms AND a nod: nodded says a
    # nod — the head dipping towards the shoulders and coming back up — was
    # completed while the arms were folded, within folded_nod_recent_s.
    # nod_dip is the largest dip measured during this fold, in shoulder
    # widths, reported whether or not it was enough, for tuning.
    nodded: bool = False
    nod_dip: float = 0.0


# ── Landmark protocol for type hints ──────────────────────────────────────────

class _Point(Protocol):
    x: float
    y: float
    visibility: float


class _Landmarks(Protocol):
    def __getitem__(self, idx: int) -> _Point: ...


# Landmark indices used by ArmTracker.  These match MediaPipe PoseLandmark
# values; the YOLO backend remaps COCO indices to these before calling classify().
NOSE           = 0
LEFT_SHOULDER  = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW     = 13
RIGHT_ELBOW    = 14
LEFT_WRIST     = 15
RIGHT_WRIST    = 16
LEFT_HIP       = 23
RIGHT_HIP      = 24
LEFT_KNEE      = 25
RIGHT_KNEE     = 26

_Pt = Tuple[float, float]

log = logging.getLogger(__name__)

# Smallest share of an arm's total length that either segment (shoulder-elbow
# or elbow-wrist) may occupy before the elbow is treated as collapsed rather
# than merely straight. A real elbow sits near the middle, so both segments
# are around 0.5; this only rejects a keypoint sitting essentially on top of
# the shoulder or the wrist.
_ELBOW_MIN_SEGMENT_FRAC = 0.20

# The wait a raise on the end of a big sweep pays instead of state_confirm_s:
# long enough that the frame which first shows the raise cannot confirm it on
# its own, short enough that any second frame can. See _confirm_needed.
_FAST_CONFIRM_S = 0.001


def _hand_snap_roll(hand_lm: np.ndarray) -> float:
    """Palm-orientation signal from a flat grlib hand-landmark array
    (1 hand, 63 floats; MediaPipe indices WRIST=0, INDEX_FINGER_MCP=5,
    MIDDLE_FINGER_MCP=9, PINKY_MCP=17).

    roll = (index_mcp.x - pinky_mcp.x) / hand_size, where hand_size is the
    wrist->middle-MCP distance — an apparent-hand-size proxy that doesn't
    collapse when the knuckle line is edge-on.  |roll| ~ 0.8-1.1 when the
    palm or back of the hand faces the camera, ~0-0.3 when edge-on; the sign
    encodes palm-vs-back / left-vs-right hand. Clamped to +/-1.5.
    """
    if len(hand_lm) < 21 * 3:
        return 0.0
    wr_x, wr_y = float(hand_lm[0]), float(hand_lm[1])          # WRIST
    md_x, md_y = float(hand_lm[9 * 3]), float(hand_lm[9 * 3 + 1])  # MIDDLE_MCP
    hand_size = ((md_x - wr_x) ** 2 + (md_y - wr_y) ** 2) ** 0.5
    if hand_size < 1e-6:
        return 0.0
    idx_mcp_x = float(hand_lm[5 * 3])    # INDEX_FINGER_MCP.x
    pnk_mcp_x = float(hand_lm[17 * 3])   # PINKY_MCP.x
    roll = (idx_mcp_x - pnk_mcp_x) / hand_size
    return max(-1.5, min(1.5, roll))


def _dist(a: _Pt, b: _Pt) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _elbow_is_articulated(shoulder: _Pt, elbow: _Pt, wrist: _Pt,
                          min_frac: float = _ELBOW_MIN_SEGMENT_FRAC) -> bool:
    """Does the elbow carry real information about this arm?

    extension is arm_len / (upper + fore), which the triangle inequality caps
    at exactly 1.0 — reached when the elbow sits precisely on the
    shoulder-wrist line, and in particular when it *coincides* with the
    shoulder or the wrist. A pose model that has no idea where the elbow is
    tends to put it on top of one of them, so the least informative reading
    possible scores as the straightest arm possible, and the gate is a floor
    with no ceiling.

    That is not hypothetical: a reclining person produced a tangled skeleton
    with `extension: 1.00` and fired a snap, while every genuine raise
    measured 0.86-0.92. Rather than capping extension — a truly straight arm
    with well-placed keypoints legitimately approaches 1.0 — require each
    segment to be a real fraction of the arm. A human elbow sits near the
    middle; at under a fifth of the way along, the keypoint is collapsed.
    """
    upper = _dist(shoulder, elbow)
    fore = _dist(elbow, wrist)
    segments = upper + fore
    if segments < 1e-6:
        return False
    return min(upper, fore) / segments >= min_frac


def _arm_metrics(shoulder: _Pt, elbow: _Pt, wrist: _Pt) -> Tuple[float, float, float]:
    """Return (elevation, extension, arm_len_px) for one arm.

    All inputs are pixel coordinates with y increasing downward.
    """
    arm_len = _dist(shoulder, wrist)
    if arm_len < 1e-6:
        return 0.0, 0.0, 0.0
    elevation = (shoulder[1] - wrist[1]) / arm_len
    segments = _dist(shoulder, elbow) + _dist(elbow, wrist)
    extension = arm_len / segments if segments > 1e-6 else 0.0
    return elevation, extension, arm_len


# ── Tracker ───────────────────────────────────────────────────────────────────

@dataclass
class _SideSample:
    """One frame of one arm's state, for the trajectory checks."""
    ok: bool = False
    x: float = 0.0
    y: float = 0.0
    elevation: float = 0.0


@dataclass
class _HistSample:
    t: float
    left: _SideSample
    right: _SideSample


@dataclass
class ArmTrackerConfig:
    """Thresholds for arm-state classification.

    Angular/ratio thresholds (elevation, extension) are dimensionless.
    Length thresholds are expressed as multiples of a measured body part —
    arm length or shoulder width — never as a fraction of the frame, so
    nothing here needs re-tuning when the camera or its resolution changes.
    """

    # ── Raise: "arm extended straight up" ─────────────────────────────────
    # Minimum elevation for an arm to count as raised. 0.85 ~ 58 degrees
    # above horizontal; 1.0 would demand a perfectly vertical arm. A truly
    # vertical arm still projects near 1.0 even on a steeply tilted camera,
    # so there is plenty of headroom here.
    #
    # 0.70 (~44 degrees) until 2026-11-01. Lying back on the couch with a hand
    # behind the head, the model draws an arm pointing up and back at
    # 0.70-0.83, which passed. On the frame each fired, the 26 snaps labelled
    # intended measured 0.80-1.00, all but one 0.90 or more. Replayed over
    # every labelled recording at 0.85: 5 of the 9 false snaps no longer
    # fire, one intended snap is lost (10-26 15:25:31, which fired at
    # exactly 0.80 — the replay cannot tell whether it would have fired a
    # frame later, still rising), and 2 of 22 unlabelled since 10-21.
    raise_elevation_min: float = 0.85
    # Minimum extension (straightness). 0.80 ~ elbow open past ~105 degrees.
    # Rejects a hand held at the face or a chicken-winged forearm, which is
    # why no separate wrist-near-nose exclusion is needed.
    arm_extension_min: float = 0.80
    # Foreshortening guard: an arm pointing at the camera projects to almost
    # nothing, and elevation/extension computed from a 5-pixel vector are
    # noise. Require the projected arm to be at least this multiple of
    # shoulder width (or torso length when shoulders are unusable) before
    # trusting it. Refusing to judge is the correct failure here.
    min_arm_len_frac: float = 0.55
    # Hand resting on or behind the head. The pose model does not draw that
    # as a hand on a head: it draws a SHORT arm pointing up, with the wrist
    # about one head above the shoulder, and it passes elevation and
    # extension like a real raise. A raise whose wrist rises less than this
    # many shoulder-widths above its own shoulder is rejected. Over 109
    # recorded fires this caught 13 photo-verified hand-on-head fires (easy
    # chair and reclining on the couch); the lowest clear genuine raise rose
    # 0.97, so the margin is thin. 0 disables.
    head_rest_rise_max: float = 0.95
    # A raise is not a one-arm flourish while the OTHER hand is clearly
    # overhead too, however bent that arm is. Both false SNAPs labelled
    # since 2026-10-21 were a stretch — seated, both hands up on or above
    # the head — with the other arm at elevation 0.98-0.99, seen at 0.93-0.94
    # confidence. Bent, that arm never counted as raised, so RAISE_BOTH could
    # not claim the frame and it fell through to SINGLE_UP. Replayed over the
    # 191 recorded snaps that still fire: both suppressed, none of the 8 labelled intended,
    # and 8 unlabelled — one of them recorded alongside a RAISE_BOTH in the
    # same second.
    #
    # 0.90 / 0.60 since 2026-10-27: two more labelled the evening after it
    # shipped, both reclining on the couch with both hands up behind the
    # head, slipped under 0.95 / 0.80 — the other arm at 0.92 (seen 0.98) and
    # at 0.93 (seen 0.64). Replayed over the recorded snaps at 0.90 / 0.60:
    # all four labelled false ones suppressed, none of 13 labelled intended,
    # 23 unlabelled. Only the arm with the other one overhead loses: when
    # both read as raised, the one whose partner is barely seen still
    # counts. 0 disables.
    other_arm_overhead_max: float = 0.90
    other_arm_overhead_visibility: float = 0.60
    # The veto also applies when the other WRIST is this many shoulder
    # widths above its own shoulder, whatever the arm's angle. A stretch with
    # the hands up in a wide V puts the other arm at only 0.58 elevation —
    # the hand far out to the side — while the wrist sits 0.94 shoulder
    # widths up (seated, 2026-11-01 09:27, labelled not intended). Replayed
    # over the labelled snaps at 0.85: that one stops, no intended snap is
    # lost, nor any unlabelled one since 10-21. 0 disables.
    #
    # 0.60 since 2026-12-03. Two more labelled false snaps, both lying back on
    # the couch with both hands up by the head, had the other wrist at
    # 0.64-0.84 (11-30 15:10, 12-02 20:17). Replayed with the last frame held,
    # as the tests do: 0.75 only delayed those two by a frame, since the
    # firing frame read 0.64-0.65; 0.60 stops them and 3 older false ones, 5
    # of 16, and loses none of the 44 labelled real snaps that replay nor any
    # unlabelled snap since 10-21.
    other_hand_rise_max: float = 0.60
    # The veto also holds if the other hand was up in this many of the frames
    # from the last other_hand_memory_s. In a stretch the model misplaces one
    # hand for a frame or two, and a snap fired on exactly those (2026-12-22
    # 13:33, both arms spread wide). Replayed over every labelled snap: 3
    # false ones stop, no real one is lost, one (11-30 18:12) needs a frame
    # more. Fewer frames refused real snaps whose other hand flickered up. A
    # count, so at a slow sample rate it simply never applies. 0 disables.
    other_hand_memory_frames: int = 4
    other_hand_memory_s: float = 0.8
    # Elevation at/above which an arm counts as "on its way up" for the
    # early chime.
    arm_rising_elevation: float = 0.45

    # ── T-pose: both arms out sideways ────────────────────────────────────
    # |elevation| must stay within this band of horizontal. 0.30 ~ 17 deg.
    tpose_elevation_band: float = 0.30
    # Each wrist must sit this far to its own side of the body midline,
    # as a multiple of that arm's length.
    tpose_lateral_min: float = 0.50

    # ── Both up: arms raised up AND out ───────────────────────────────────
    # The wrists must be at least this multiple of the elbows' distance
    # apart — a "V" with the hands outside the elbows. Both arms up with
    # the hands clasped on the head (a stretch) has the elbows flared out
    # and the wrists together, about 0.5-0.7; a single arm raised side-on
    # puts both wrists in one place, about 0.3-0.5. Every one of the
    # RAISE_BOTH fires recorded before this rule looked like one of those.
    # 0 disables.
    both_up_spread_min: float = 1.0

    # ── Cross-arms: wrists crossed at chest height ────────────────────────
    # Each wrist must cross the body midline by this multiple of shoulder
    # width, and the two wrists must be closer together than
    # cross_arms_wrist_proximity shoulder-widths.
    #
    # These two pull against each other: crossing further past the midline
    # necessarily pushes the wrists apart, so a tight proximity leaves only
    # a narrow band of poses that satisfy both. At 1.20 the band was
    # 0.80-1.20 shoulder-widths of wrist separation, and folding your arms
    # more tightly fell out of it. 2.00 keeps the crossing requirement doing
    # the real work while accepting any reasonably folded pose.
    cross_arms_min_crossing: float = 0.40
    cross_arms_wrist_proximity: float = 2.00
    # Vertical band counting as "chest", as a multiple of torso length
    # beyond the shoulder line and the hip line respectively.
    cross_arms_chest_pad: float = 0.15

    # ── Folded arms ("I Dream of Jeannie") ────────────────────────────────
    # Hands brought TOGETHER at the centre of the chest, rather than each
    # carried across to the opposite side — which is what separates this from
    # CROSS_ARMS. Both wrists stay near the body midline instead of passing
    # it, so the two tests are mutually exclusive by construction as long as
    # folded_midline_max stays below cross_arms_min_crossing.
    #
    # Loosened 2026-10-03 once the nod became required: these were tuned to
    # keep resting poses out, which is now the nod's job, and they were
    # rejecting the real gesture sitting on the couch — a Jeannie stacks the
    # forearms with each hand near the opposite elbow, and seated attempts
    # measured a 0.64-0.68 wrist gap against a 0.50 limit. Standing, the one
    # attempt that fired measured 0.21-0.42. The midline test now asks
    # whether the PAIR of hands is centred, not each hand, because stacked
    # forearms put the two wrists on either side of the centre by design.
    folded_wrist_proximity: float = 0.80   # wrist gap, in shoulder widths
    folded_midline_max: float = 0.35       # the hands' midpoint from midline
    folded_chest_pad: float = 0.15         # slack above the shoulder line
    # How far below the shoulder line the hands may sit, as a fraction of
    # torso length. "At the chest" has to mean the chest: the first version
    # accepted anywhere between the shoulder and hip lines, which is the
    # whole torso — and hands resting on a laptop are inside that, at roughly
    # 0.6-0.9 down. Folding your hands at your chest puts them near the
    # sternum. This is the measurement that separates the gesture from the
    # default posture on that couch.
    # …measured in SHOULDER WIDTHS, not torso lengths. Folding your arms in
    # front of your body hides your own hips: recorded traces of the real
    # gesture show hip confidence collapsing to 0.06-0.44, and with it the
    # torso length every threshold here used to divide by. In the worst
    # frames "shoulder width over torso" read 1.29-1.78 — wider than the
    # torso is long — which is not a body, it is a guessed hip. Shoulders
    # stay visible throughout, so they are the scale this gesture measures
    # against.
    # Deepened from 0.55 when the nod became required: sitting back, the
    # hands of seated attempts mostly fell below the band. 0.80 still
    # excludes hands on a laptop, which sit 0.87-0.93 down.
    folded_chest_depth: float = 0.80
    # Every folded-arms threshold is a fraction of TORSO length, which is
    # measured shoulder-to-hip — so a person whose hips the model cannot see
    # gets thresholds scaled by a guess. A false positive recorded at 14:46
    # had hip confidence 0.29 and shoulders 40 px against 80-108 px for the
    # real ones; its hands read as ABOVE the shoulder line. No other gesture
    # divides by torso, which is why this guard lives here and not globally.
    # Under-resolution guard, replacing a hip-visibility one that rejected
    # the real gesture for the same reason it rejected the false positive.
    # Shoulder width over head height separates them cleanly on recorded
    # data: 2.52-4.56 for genuine folded arms, 1.05 for the under-resolved
    # detection that fired at a laptop. Both are upper-body measurements, so
    # neither depends on hips the pose itself conceals.
    folded_resolution_min: float = 1.60
    # Minimum confidence across the four keypoints this gesture actually
    # reads. Genuine captures: 0.60-1.00. The false positive: 0.39.
    folded_visibility_min: float = 0.50
    # Folded arms are bent arms: hands at the chest with the elbows out puts
    # extension well under a straight arm's 0.80. Requiring the bend keeps a
    # pair of hands resting low and straight from qualifying.
    #
    # 0.85 since 2026-11-01 (was 0.80). Seated Jeannies that day read folded
    # for about a second at a time and dropped out, so no nod ever fell
    # inside one fold: in 29 episodes the only thing wrong was one arm at
    # 0.80-0.87, most 0.84 or less. Every recorded Jeannie, real and false,
    # replays the same at 0.85 as at 0.80 — the nod is what rejects a resting
    # pose, not this.
    folded_extension_max: float = 0.85
    # Standing, folded forearms overlap and the hands pass each other. This
    # is the gap between them along the shoulder line, in shoulder widths,
    # NEGATIVE once they have passed; folded_wrist_proximity is the plain
    # distance and cannot tell crossed from merely near. Real standing
    # Jeannies measured -0.56 to +0.16; people standing with their hands
    # loosely together +0.39 to +0.66.
    #
    # Seated is separate, and off, because the model never sees seated hands
    # pass: real ones measured +0.09 to +0.64, inside the resting range, and
    # a 0.50 limit rejecting them is what 2026-10-03 had to undo. Replayed
    # 2026-12-30 over every labelled Jeannie: standing alone stops 3 of the
    # 13 false ones still firing and loses no real one; seated at 0.50 too
    # stops 8 and loses 2 real seated ones (10-22 11:11, 11-01 10:21).
    # Either <= 0 disables it.
    folded_hands_gap_max: float = 0.50
    folded_hands_gap_max_seated: float = 0.0
    # Knees this many shoulder widths below the hips, both clearly seen,
    # count as standing: seated measured up to 0.53, standing from 1.09.
    folded_standing_knee_drop: float = 0.80
    # Folded forearms lie roughly level across the chest: the wrists a little
    # above the elbows. In all 17 Jeannies labelled intended by 2026-12-17
    # they sat 0.07-0.28 shoulder widths above them. The false ones fell
    # outside on both sides: below the elbows when typing at a laptop or
    # standing with hands low (-0.07 to -0.11), well above when holding
    # something at the chest or face (0.37-0.69). Replayed over every
    # labelled and failed-fold recording at -0.03 to 0.40: 4 of the 12 false
    # Jeannies still firing stop, including all three from 12-14; no real
    # one is lost, no resting fixture fires, and the share of real Jeannie
    # frames reading folded stays at 43%. Not applied while a fold holds
    # through a nod (see _fold_holds_through_nod): the shoulders move then.
    # max <= 0 disables.
    folded_wrist_above_elbow_min: float = -0.03
    folded_wrist_above_elbow_max: float = 0.40
    # Ceiling on arm span — upper arm plus forearm — in shoulder widths.
    #
    # An occluded body reads LONG here, which is the opposite of what you
    # might expect. Recorded 2026-09-25: sitting behind the coffee table with
    # the hands hidden, the model placed both wrists in the only visible
    # patch of chest and splayed the elbows wide, against shoulders that were
    # narrow because only the top of the body was in view. Keypoint
    # confidence gave no warning — the invented wrists scored 0.62 and 0.81.
    #
    # Per FRAME the two populations overlap badly (a 1.45 ceiling keeps just
    # 52 per cent of genuine frames and still 13 per cent of false ones), so
    # frame statistics are the wrong way to choose this. What matters is
    # whether a gesture still FIRES, and sustain_s plus the tracker
    # hysteresis carry a hold through losing half its frames. Swept
    # end-to-end over the recorded captures, the usable window is 1.52-1.70:
    # every genuine gesture still fires and neither surviving false positive
    # does. Below 1.52 real captures start dropping out; at 1.72 both false
    # ones return. 1.60 sits near the middle of that window.
    #
    # Fitted against two false captures, so the margin is real but not wide.
    #
    # Raised to 2.0 once the nod became required: seated attempts on the
    # couch measured 1.63-2.39, and the false positives this was fitted
    # against were people at rest, which the nod now excludes.
    folded_arm_span_max: float = 2.00

    # ── Detector sanity: the body cannot change size ──────────────────────
    # A frame whose body measures this much smaller than the track's recent
    # median is not this person; it is the detector having substituted a
    # collapsed skeleton. People do not shrink by half in a seventh of a
    # second.
    #
    # Recorded live 2026-09-28: a person sitting with their arm out roughly
    # horizontal, while the detector intermittently produced a skeleton a
    # fifth of the size — shoulders 107 px, then 20 px in the next frame —
    # whose short "arm" pointed straight up. Two false snaps, and the arm
    # never rose. The sweep was measured ACROSS the substitution: real
    # elevation -0.65 against garbage elevation +1.00, an apparent climb of
    # 1.65 at an entirely plausible rate.
    #
    # Every scale-relative guard is blind to this by construction. The arm
    # looked the right length FOR that tiny body (min_arm_len_frac passed at
    # 0.85-1.35), the torso looked the right shape, the pose looked upright.
    # Only comparing the body against its own recent history sees it.
    #
    # Measured over fourteen snap captures, on shoulder width: the two known
    # false positives bottom out at 0.16 and 0.11 with four or five offending
    # frames each. Three other captures dip below 0.55 for one or two frames
    # apiece — those are garbage frames too, and dropping them costs nothing,
    # because frames are rejected individually and a real gesture still fires
    # on the twenty-odd good ones around them.
    body_scale_min_ratio: float = 0.55
    # Samples needed before the median means anything. Below this the check
    # abstains — a track that has just been acquired has no history to be
    # inconsistent with.
    body_scale_min_samples: int = 5
    # Consecutive rejections after which the track accepts the new scale and
    # starts over. Without this the check is a trap: a rejected frame does
    # not update the median, so a person who genuinely changes size — walking
    # away from the camera, standing up from the couch — would be rejected
    # once and then forever, because the median can never follow them. A
    # glitch lasts a frame or two; a real change persists, and says so.
    body_scale_reject_run_max: int = 3
    # Shoulder width as a fraction of torso length, below which the person is
    # not square to the camera. Facing matters here in a way it does not for
    # a raised arm: in profile the two wrists overlap in the image whatever
    # the hands are actually doing, so "hands together at the chest" becomes
    # trivially true. Measured on a real seated frame from the target room:
    # 0.81 square to the camera, and it collapses toward 0.2 in profile.
    facing_shoulder_min: float = 0.45
    # ── Posture: sitting or standing, not reclining ───────────────────────
    # The generic `upright` flag asks only whether the torso is more vertical
    # than horizontal, i.e. it tolerates a 45 degree lean — and reclining into
    # a couch at 25-45 degrees is exactly how this gesture false-fired
    # fourteen times in one evening. Measured on recorded traces, the torso
    # lean (shoulder-mid to hip-mid, from image vertical) separates the two
    # cases with room to spare:
    #
    #   genuine gesture      1.8 - 13.7 deg median, never above 16.6
    #   reclined on a couch  7.4 - 56.3 deg median, most above 29
    #
    # 22 deg sat in that gap — but the gap was between gestures performed
    # standing or sitting upright and someone resting on the couch, and it
    # excluded every attempt to perform the gesture SITTING on the couch: on
    # 2026-10-03 those measured 31-38 deg, inside the "reclined" range. Since
    # FOLDED_ARMS now also needs a nod (folded_nod_min_dip), the nod is what
    # separates a gesture from resting, and this only has to exclude lying
    # down — which measured 54-74 deg on the recorded lying-down fires.
    # 45 sits between sitting on the couch and lying on it. Unlike `upright`
    # this is REQUIRED, not merely "not contradicted": a frame whose hips
    # cannot be seen cannot be shown to be sitting, and the tracker's confirm
    # accumulator already tolerates a few such frames without discarding the
    # hold. It also decides what counts as a reclining sighting for
    # folded_recline_memory_s.
    folded_lean_max_deg: float = 45.0
    # Knees above the hips means feet up — on a couch, a recliner, a bed.
    # This is the single cleanest discriminator in the recorded data: every
    # genuine capture has the knees at or below the hips (+0.02 to +1.51
    # shoulder widths), and thirteen of the fourteen false fires have them
    # above (-0.06 to -2.90). The threshold is deliberately slack rather than
    # sitting at zero, because sitting with your knees up level with your
    # hips is a normal chair posture and one genuine capture measured +0.02.
    # Only applied when the knees are actually visible: legs out of frame is
    # ordinary for someone seated close to the camera, and four of the eight
    # genuine captures have knee confidence below 0.4.
    #
    # OFF by default since 2026-10-20 (folded_knees_veto). It was one of the
    # few ways to keep a body lying on the couch out before the gesture
    # needed a nod; lying down is now excluded by folded_lean_max_deg (lying
    # measured 54-74 deg) and resting by the nod. Meanwhile it vetoed every
    # Jeannie performed sitting upright with the feet up — knees 0.49-0.72
    # shoulder widths above the hips — both directly and by marking the
    # person "reclining" for folded_recline_memory_s.
    folded_knees_veto: bool = False
    folded_knee_above_hip_max: float = 0.15
    # How long a confident sighting of a reclining body keeps suppressing the
    # gesture. See _note_posture for why a per-frame test is not enough and
    # for the measurements this sits between.
    folded_recline_memory_s: float = 1.5
    # Jeannie is folded arms with a nod. The pose alone is a resting
    # position: every one of the 13 FOLDED_ARMS that reached Home Assistant
    # between 2026-09-30 and 10-03 was someone lying or sitting with their
    # hands together, or a visitor standing with arms crossed, and none of
    # them moved their head by more than 0.05 shoulder widths while folded.
    # A nod is the nose dipping relative to the shoulder line by at least
    # folded_nod_min_dip shoulder widths and coming back up, the whole thing
    # inside folded_nod_window_s, measured only on frames where the arms are
    # folded — so settling into a seat or walking up does not count.
    #
    # 0.18 since 2026-10-20, from the nod recordings: the user's deliberate
    # Jeannies that morning dipped 0.24-0.32, while sitting with a phone in
    # the lap — hands together at the waist, glancing down at the screen and
    # back — produced seven "nods" of 0.10-0.13 in two minutes and fired
    # twice at the old 0.10. Replayed: all six recorded real Jeannies still
    # fire (tests/jeannie_real/ — the 10-03 ones a fraction later, on the
    # deeper of two nods), and all five recorded false ones — two phone, three
    # mug — no longer do, which also covers the case the arms-still rule was
    # meant for.
    #
    # 0.20 since 2026-11-03. All four Jeannies labelled false on 11-02 and
    # 11-03 were a second person standing with hands together, apparently
    # talking, with head dips of 0.19-0.21. Replayed over the labelled
    # recordings: 5 of the 8 false ones still firing at 0.18 stop. The cost
    # is one labelled real Jeannie (10-27 11:19) and seated_1 of 10-03, whose
    # nods qualify only up to 0.191; deep nods count since v1.9.209 (see
    # _fold_holds_through_nod). Lower toward 0.18 if real ones start to miss.
    folded_nod_min_dip: float = 0.20
    folded_nod_window_s: float = 1.5
    # How long after a fully folded frame the fold survives the head going
    # below the shoulder line, and how far (in shoulder widths) the hands may
    # then read past the bottom of the chest band — see
    # _fold_holds_through_nod. Replayed over 345 recorded folds that ended
    # without a nod: 2 now fire, one a deliberate deep nod; none of the
    # recorded resting poses or labelled false Jeannies change. 0 disables.
    folded_nod_hold_s: float = 1.5
    folded_nod_hold_chest_slack: float = 0.15
    # How long a completed nod keeps the pose eligible to fire.
    folded_nod_recent_s: float = 2.0
    # A Jeannie nod is the HEAD moving while the folded arms stay still. On
    # 2026-10-04 three FOLDED_ARMS fired while the user sat on the couch with
    # a mug at their chin: hands together near the chest, head dipping to
    # the cup and back — the pose and a nod, by every earlier test. Neither
    # the depth of the dip (0.10-0.18 against 0.10-0.37 for real nods), its
    # speed, nor the hands' height separated them. What did is which part
    # moved: in the window of the accepted nod, the hands' travel (relative
    # to the shoulders) divided by the head's was 0.26-0.49 for the three
    # recorded real Jeannies and 0.74-1.68 for the three drinks. A nod whose
    # hands moved more than this fraction of the head is rejected. 0.6 sits
    # in that gap — fitted on three of each, so watch the logged ratio.
    # 0 disables.
    #
    # OFF by default since 2026-10-20: it rejected all four of the user's
    # seated Jeannies that day — clear nods, dips 0.17-0.33 — at hands/head
    # 1.03-2.08, squarely inside the drinks' range. Two hands pressed
    # together are one blob to the pose model, which swaps and misplaces the
    # wrists, so "how far the hands moved" measured as the single largest
    # excursion is mostly keypoint noise; and the three real nods it was
    # fitted on were recorded at 18 samples/s, before v1.9.197 halved that.
    # Every accepted and rejected nod is now recorded (see nod_events) so a
    # replacement can be fitted on real numbers rather than three of each.
    folded_nod_arms_ratio_max: float = 0.0
    # Near-miss reporting. When the hands are close together around chest
    # height — what an attempt looks like — but the pose is still not
    # accepted, every check that failed is logged with its measured value, so
    # a Jeannie that does nothing says why. Looser than the gesture itself on
    # purpose (folded_near_miss_slack times the proximity limit).
    #
    # Once per episode, not on a timer: someone lying with their hands on
    # their chest is a near-miss for hours, and a line every few seconds
    # would push everything else out of the log. An episode is reported once
    # it has lasted folded_near_miss_settle_s — so the line describes the
    # settled pose, not arms still on their way into it — and ends after
    # folded_near_miss_gap_s without one.
    folded_near_miss_slack: float = 2.0
    folded_near_miss_settle_s: float = 0.5
    folded_near_miss_gap_s: float = 1.0
    # Confidence floor for posture evidence. Higher than the gesture's own
    # folded_visibility_min because this suppresses rather than triggers: a
    # guessed hip that vetoes a real gesture is worse than one that fails to
    # veto a false one, and the hallucinated skeletons carry hip confidence
    # around 0.50 with the knees at 0.05-0.11.
    folded_posture_visibility_min: float = 0.50

    # ── Leg-raise guard ───────────────────────────────────────────────────
    # If both knees rise this far above shoulder level (frame fraction of
    # height — this one stays frame-relative because it is a coarse
    # whole-body sanity check, not a gesture measurement), suppress
    # everything. Catches legs-in-a-V while lying on the couch.
    leg_raise_margin: float = 0.05

    # ── Which poses to look for ───────────────────────────────────────────
    # Two-handed poses are tested BEFORE the single-arm raise and return
    # early, so one that misreads shadows the raise entirely — the frame is
    # consumed and SINGLE_UP is never evaluated. Switching an unused pose
    # off here (not merely at the firing stage) is therefore what actually
    # improves raise recognition, rather than just silencing an event.
    detect_cross_arms: bool = True
    detect_t_pose: bool = True
    detect_both_up: bool = True
    detect_folded_arms: bool = True

    # ── Detection quality ─────────────────────────────────────────────────
    # At least ONE shoulder must exceed this confidence. Uses max (not
    # average) so a real person with one shoulder hidden by a blanket,
    # cushion or side-on pose is not rejected outright.
    pose_visibility_min: float = 0.55
    # Per-keypoint confidence below which a single landmark is treated as
    # not-visible, gating each arm independently.
    keypoint_visibility_min: float = 0.30

    # ── Hysteresis ────────────────────────────────────────────────────────
    # Seconds a new non-DOWN state must be seen before being accepted.
    state_confirm_s: float = 0.20
    # How long a candidate state may go unseen and still continue building
    # toward state_confirm_s. Without this, ONE contradicting frame discards
    # the whole accumulator — and recorded traces of folded arms show the
    # wrist keypoints flickering every second or third frame, because two
    # hands pressed together look like one blob to the model. The pose was
    # held steadily for a second and the tracker confirmed it zero times.
    confirm_gap_s: float = 0.40
    # Seconds of contradictory frames before releasing a stable state.
    # 0.45, not 0.30. Measured on a recorded hold: the tracker confirmed
    # FOLDED_ARMS, accumulated 0.45 s of the 0.50 s sustain, and was then
    # released 0.02 s before the gesture would have fired — because the
    # wrist keypoints flicker while two folded hands occlude each other.
    # Every genuine capture now fires and the under-resolved false positive
    # still does not.
    state_release_s: float = 0.45

    # ── Trajectory (rise / stillness evidence for SNAP) ───────────────────
    raise_travel_window_s: float = 2.5
    # An arm counts as having risen if it was seen at/below this elevation
    # within the window (a normal lift starts from a low arm) …
    rise_start_elevation_max: float = 0.35
    # … OR if its elevation has climbed by at least this much within the
    # window, wherever it started. The second route is what lets a raise
    # that begins with the arm already up on an armrest or draped over the
    # backrest fire at all — such an arm never reads low, so the first
    # route alone would block it forever.
    rise_elevation_delta: float = 0.35
    # The wrist must stay within this multiple of its own arm length over
    # wrist_still_window_s for the raise to count as held rather than in
    # transit toward a phone, a glass or a blanket.
    wrist_still_window_s: float = 0.30
    wrist_still_max_travel: float = 0.15

    # ── Flourish ──────────────────────────────────────────────────────────
    # How far back to look for the bottom of the sweep. Must comfortably
    # outlast the whole lift PLUS the confirm/sustain delay before the raise
    # is evaluated, or the ascent ages out of the window and the gesture is
    # judged on an empty record. At 0.80 that is exactly what happened.
    flourish_window_s: float = 2.50
    # A raise arriving on the end of a sweep at least this large skips the
    # state_confirm_s wait. That delay exists to reject single-frame
    # phantoms, and a coherent multi-frame climb of this size is already
    # proof the arm is genuinely moving — whereas paying the delay would
    # eat most of the brief window a fast flourish spends at the top, and
    # a really snappy one could never confirm at all.
    sweep_confirm_climb: float = 0.60


class ReclineWitness:
    """Scene-level memory of a body seen lying down, shared by every tracker
    on one camera.

    Per-person memory cannot do this job, because the thing it needs to
    remember is filed under the wrong person. Recorded live: one occupant on
    a couch produces TWO simultaneous detections — the correct reclined
    skeleton (shoulders 22-48 px, hips at 0.90-0.96 confidence, torso leaning
    50-60 degrees) and a hallucinated compact upright one (shoulders 62-78
    px, hips at 0.31-0.58, leaning 12 degrees) — and _match_persons assigns
    them separate pids with separate ArmTrackers. The hallucination is
    internally consistent and perfectly steady, so every per-frame test
    passes and its own tracker never once observes the recline. pid=0 and
    pid=6 coexisted through two false fires on 2026-09-25.

    So the question "is somebody lying down in this room" is answered for the
    scene, not for a track id.

    The cost, stated plainly: while one person is lying down, nobody else in
    view can fire FOLDED_ARMS either. In a one-occupant living room that is
    free, and it is the conservative direction — this only ever suppresses.
    Set detect_folded_arms per camera, or share no witness, to opt out.
    """

    __slots__ = ("at",)

    def __init__(self) -> None:
        self.at: Optional[float] = None


class ArmTracker:
    def __init__(self, config: ArmTrackerConfig,
                 recline_witness: "Optional[ReclineWitness]" = None):
        self.c = config
        # Shared across every tracker on a camera when the analyser supplies
        # one; private otherwise, so unit tests and single-person callers
        # behave exactly as before. See ReclineWitness.
        self._recline = recline_witness if recline_witness is not None \
            else ReclineWitness()
        self._stable_reading: Optional[ArmReading] = None
        self._pending_state: Optional[ArmState] = None
        self._pending_since: float = 0.0
        self._pending_last: float = 0.0
        # Last frame that passed every fold test — see _fold_holds_through_nod.
        self._fold_strict_at: Optional[float] = None
        # (time, left hand up, right hand up) — see other_hand_memory_frames.
        self._over_hist: Deque[Tuple[float, bool, bool]] = deque()
        # Rolling per-arm history for the trajectory checks.
        self._hist: Deque[_HistSample] = deque()
        # Recent body sizes for this track, for the scale-stability check —
        # see body_scale_min_ratio.
        self._body_hist: Deque[float] = deque(maxlen=15)
        self._body_reject_run: int = 0
        # Head height above the shoulder line, in shoulder widths, on frames
        # where the arms are folded — see folded_nod_min_dip.
        self._fold_heads: Deque[Tuple[float, float]] = deque()
        self._fold_best_dip: float = 0.0
        self._last_nod_at: Optional[float] = None
        # Every nod decided since the analyser last looked: (kind, ratio, dip)
        # with kind "accepted" or "rejected". The analyser saves a recording
        # for each, because a nod that does not fire leaves nothing behind
        # otherwise — and those are exactly the ones worth studying.
        self.nod_events: list = []
        self._fold_miss_since: Optional[float] = None
        self._fold_miss_last: Optional[float] = None
        self._fold_miss_logged: bool = False

    # ── Trajectory history ────────────────────────────────────────────────

    def _record(self, now: float, left: _SideSample, right: _SideSample) -> None:
        self._hist.append(_HistSample(t=now, left=left, right=right))
        horizon = max(self.c.raise_travel_window_s,
                      self.c.wrist_still_window_s) + 1.0
        while self._hist and now - self._hist[0].t > horizon:
            self._hist.popleft()

    def _side_hist(self, side: Side, now: float, window: float):
        """Yield (timestamp, sample) for this side inside *window* seconds."""
        for s in self._hist:
            if now - s.t > window:
                continue
            sample = s.left if side is Side.LEFT else s.right
            if sample.ok:
                yield s.t, sample

    def _sweep(self, side: Side, elevation: float,
               now: float) -> Tuple[float, float, bool]:
        """Return (climb, rate) for this arm's current upward sweep.

        Returns (climb, rate, progressive).

        climb is the elevation gained since the arm's lowest point inside
        flourish_window_s; rate is that climb per second since that low
        point. Together they describe a flourish — a fast arc from low to
        high — and they are what distinguishes a deliberate gesture from a
        resting arm, which produces a rate of essentially zero however much
        it happens to resemble a raise geometrically.

        progressive says the arm was seen at intermediate elevations on the
        way, so the climb is a trajectory rather than a jump between two
        extremes. Pose-keypoint noise flickering between a good position and
        a garbage one produces a large climb and a huge rate but is bimodal,
        and must not be read as a very fast gesture.
        """
        samples = [(ts, s.elevation)
                   for ts, s in self._side_hist(side, now, self.c.flourish_window_s)]
        if not samples:
            return 0.0, 0.0, False

        # The ASCENT: the lowest point in the window, then the highest point
        # reached AFTER it. Measuring to "now" instead makes the sweep
        # evaporate the moment the arm is held up — every sample in the
        # window becomes the top, so the minimum equals the current value and
        # the climb collapses to zero. Live feedback showed exactly that:
        # raises with a full 1.9 of travel reported sweep_climb 0.00 and were
        # rejected as "did not sweep", while the chime had already fired
        # mid-ascent. One bug, both symptoms.
        # The LAST time the arm was at its lowest, not the first: an arm
        # that rested at its low point for a while before lifting would
        # otherwise have all that resting time counted as part of the
        # ascent, diluting the rate until a genuine flourish looked slow.
        low_i = 0
        for i in range(len(samples)):
            if samples[i][1] <= samples[low_i][1]:
                low_i = i
        low_t, low_elev = samples[low_i]
        peak_i = low_i
        for i in range(low_i, len(samples)):
            if samples[i][1] > samples[peak_i][1]:
                peak_i = i
        peak_t, peak_elev = samples[peak_i]

        climb = peak_elev - low_elev
        dt = peak_t - low_t
        if climb <= 0.0 or dt <= 1e-6:
            return max(climb, 0.0), 0.0, False

        # Rate over the ascent alone, so holding the arm up afterwards cannot
        # dilute it. The speed of the lift is what identifies a flourish, and
        # that does not change because you kept your arm there.
        band_lo = low_elev + 0.25 * climb
        band_hi = peak_elev - 0.25 * climb
        progressive = any(band_lo < e < band_hi
                          for _ts, e in samples[low_i:peak_i + 1])
        return climb, climb / dt, progressive

    def _rose_recently(self, side: Side, elevation: float,
                       now: float) -> Tuple[bool, float]:
        """Did this arm actually rise? Returns (rose, rise_delta).

        Two independent routes, either of which suffices: the arm was seen
        low at some point in the window, or its elevation has climbed by
        rise_elevation_delta from its lowest point in the window. The second
        route is essential — an arm resting on an armrest or backrest never
        reads low, so requiring the first alone makes a genuine raise from
        that position impossible.

        A buffer that does not yet span the window (person just acquired)
        returns True: only assert "did not rise" once there is enough
        history to know. A pose that persists longer than the window loses
        the benefit of the doubt.
        """
        window = self.c.raise_travel_window_s
        lowest = None
        for _t, sample in self._side_hist(side, now, window):
            if lowest is None or sample.elevation < lowest:
                lowest = sample.elevation
        if lowest is None:
            return True, 0.0
        delta = elevation - lowest
        if lowest <= self.c.rise_start_elevation_max or delta >= self.c.rise_elevation_delta:
            return True, delta
        covered = bool(self._hist) and (now - self._hist[0].t) >= window * 0.9
        return (not covered), delta

    def _wrist_still(self, side: Side, x: float, y: float,
                     now: float, arm_len: float) -> bool:
        """Has this wrist held position, relative to its own arm length?
        A sparse/young buffer is permissive — during a real raise the buffer
        fills at frame rate, so motion is observed whenever it exists.
        """
        if arm_len <= 1e-6:
            return True
        max_travel = self.c.wrist_still_max_travel * arm_len
        for _t, sample in self._side_hist(side, now, self.c.wrist_still_window_s):
            if _dist((x, y), (sample.x, sample.y)) > max_travel:
                return False
        return True

    def _arms_spread(self, lw, rw, le, re) -> bool:
        """Are both raised hands at least as far apart as the elbows (see
        both_up_spread_min)? Rather than a clasp over the head, or one arm
        seen side-on."""
        if self.c.both_up_spread_min <= 0:
            return True
        return _dist(lw, rw) >= self.c.both_up_spread_min * _dist(le, re)

    def _hand_on_head(self, shoulder: _Pt, wrist: _Pt, shoulder_w: float) -> bool:
        """Is this 'raised' arm really a hand resting on the head?

        See head_rest_rise_max. Needs both shoulders for the scale; without
        them it answers False, so an unmeasurable pose is never rejected.
        """
        if shoulder_w <= 1e-6 or self.c.head_rest_rise_max <= 0:
            return False
        return (shoulder[1] - wrist[1]) < self.c.head_rest_rise_max * shoulder_w

    def _log_fold_miss(self, now: Optional[float], why: list) -> None:
        """Say why an apparent Jeannie was not accepted, once per episode.
        See folded_near_miss_settle_s."""
        if not why or now is None:
            return
        if (self._fold_miss_last is None
                or now - self._fold_miss_last > self.c.folded_near_miss_gap_s):
            self._fold_miss_since = now          # a new episode
            self._fold_miss_logged = False
        self._fold_miss_last = now
        if (not self._fold_miss_logged
                and now - self._fold_miss_since >= self.c.folded_near_miss_settle_s):
            self._fold_miss_logged = True
            log.info("FOLDED_ARMS near-miss: %s", "; ".join(why))

    def _fold_holds_through_nod(self, now, hands_together, bent, proportioned,
                                facing, reclined, posture, lw, rw, fold_top,
                                fold_bottom, shoulder_w) -> bool:
        """May this frame count as folded although the head is below the
        shoulder line?

        The fold requires the nose above the shoulders, so a deep nod failed
        it and the frames that WERE the nod were thrown away. Recorded
        2026-11-02: head +0.56 to -0.10 shoulder widths, tracker's largest dip
        0.00; the shoulders drop with the head, so the hands also read just
        past the bottom of the chest band. Only for folded_nod_hold_s after a
        frame that passed everything: a head left down expires, and nothing
        else is relaxed. In particular not `facing` — a nod makes that ratio
        larger, and forgiving it let a sip from a mug (tests/jeannie_resting)
        count as a nod through frames with the head high or turned.
        """
        hold = self.c.folded_nod_hold_s
        if (hold <= 0 or now is None or self._fold_strict_at is None
                or now - self._fold_strict_at > hold):
            return False
        bottom = fold_bottom + self.c.folded_nod_hold_chest_slack * shoulder_w
        return (hands_together and bent and proportioned and facing
                and not reclined and posture is None
                and fold_top < lw[1] < bottom and fold_top < rw[1] < bottom)

    def _note_fold_head(self, now: Optional[float], sh_mid: _Pt, nose: _Pt,
                        shoulder_w: float,
                        hands: Optional[_Pt] = None) -> Tuple[bool, float]:
        """Record the head on a folded frame; return (nodded, best_dip).

        A nod is the head dipping and coming back: the lowest sample in the
        last folded_nod_window_s, with a higher one before it and after it,
        each at least folded_nod_min_dip shoulder widths above it — while the
        folded arms stay still (see folded_nod_arms_ratio_max). A candidate
        is consumed when it completes, accepted or not, so one dip counts
        once and is reported once.

        hands is the midpoint of the two wrists; without it the arms-still
        test is skipped.
        """
        if now is None or shoulder_w <= 1e-6:
            return False, 0.0
        win = self.c.folded_nod_window_s
        if self._fold_heads and now - self._fold_heads[-1][0] > win:
            self._fold_heads.clear()          # the fold was released
            self._fold_best_dip = 0.0
        rel = lambda p: ((p[0] - sh_mid[0]) / shoulder_w,
                         (p[1] - sh_mid[1]) / shoulder_w)
        self._fold_heads.append((now, (sh_mid[1] - nose[1]) / shoulder_w,
                                 rel(nose), rel(hands) if hands else None))
        while self._fold_heads and now - self._fold_heads[0][0] > win:
            self._fold_heads.popleft()
        heads = [h for _t, h, _n, _w in self._fold_heads]
        low = min(range(len(heads)), key=heads.__getitem__)
        if 0 < low < len(heads) - 1:
            dip = min(max(heads[:low]), max(heads[low + 1:])) - heads[low]
            self._fold_best_dip = max(self._fold_best_dip, dip)
            if dip >= self.c.folded_nod_min_dip:
                ratio = self._nod_arms_ratio()
                if (ratio is None or self.c.folded_nod_arms_ratio_max <= 0
                        or ratio <= self.c.folded_nod_arms_ratio_max):
                    self._last_nod_at = now
                    self.nod_events.append(("accepted", ratio, dip))
                else:
                    self.nod_events.append(("rejected", ratio, dip))
                    log.info("FOLDED_ARMS nod rejected: the arms moved with the "
                             "head — hands/head travel %.2f (max %.2f), dip %.2f "
                             "shoulder widths", ratio,
                             self.c.folded_nod_arms_ratio_max, dip)
                self._fold_heads.clear()
        nodded = (self._last_nod_at is not None
                  and now - self._last_nod_at <= self.c.folded_nod_recent_s)
        return nodded, self._fold_best_dip

    def _nod_arms_ratio(self) -> Optional[float]:
        """How far the hands moved relative to the head over the samples in
        the nod window: each one's largest distance from its own median
        position, both measured relative to the shoulders. None if the hands
        were not recorded or the head did not move at all."""
        rows = [(n, w) for _t, _h, n, w in self._fold_heads if w is not None]
        if len(rows) < 2:
            return None
        def travel(pts):
            mx = sorted(p[0] for p in pts)[len(pts) // 2]
            my = sorted(p[1] for p in pts)[len(pts) // 2]
            return max(math.hypot(p[0] - mx, p[1] - my) for p in pts)
        head = travel([n for n, _w in rows])
        if head <= 1e-6:
            return None
        return travel([w for _n, w in rows]) / head

    # ── Public API ────────────────────────────────────────────────────────

    def classify(
        self,
        landmarks: Optional[_Landmarks],
        frame_w: int,
        frame_h: int,
        hand_lm: Optional[np.ndarray] = None,
        now: Optional[float] = None,
    ) -> Optional[ArmReading]:
        """Public entry point — time-based hysteresis + optional grlib snap_roll.

        hand_lm: flat numpy array from grlib Pipeline (21*3 floats, 1 hand).
        snap_roll is attached to SINGLE_UP readings only.
        now: monotonic timestamp; defaults to time.monotonic().
        """
        if now is None:
            now = time.monotonic()
        result = self._hyst_classify(landmarks, frame_w, frame_h, now)
        # The recline veto has to outrank the hysteresis, not just the raw
        # classification. state_release_s deliberately lets a confirmed pose
        # coast through half a second of contradicting frames, and on a
        # recorded false positive that was enough for the sustain timer to
        # complete on frames that plainly showed a reclining body — 51
        # degrees of lean, knees two shoulder-widths above the hips. Seeing
        # the person lying down is not the kind of contradiction to sit out.
        if (result is not None and result.state == ArmState.FOLDED_ARMS
                and self._reclined_recently(now)):
            self._stable_reading = ArmReading(state=ArmState.DOWN)
            self._pending_state = None
            return self._stable_reading
        if result is not None and result.state == ArmState.SINGLE_UP and hand_lm is not None:
            result = dataclasses.replace(result, snap_roll=_hand_snap_roll(hand_lm))
        return result

    def _hyst_classify(self, landmarks: Optional[_Landmarks],
                       frame_w: int, frame_h: int, now: float) -> Optional[ArmReading]:
        """Time-based hysteresis: a new state must persist for state_confirm_s
        seconds before being accepted; a stable state requires state_release_s
        seconds of contradictory frames before being released.
        """
        raw = self._classify_raw(landmarks, frame_w, frame_h, now)
        raw_state = raw.state if raw is not None else ArmState.DOWN

        if self._stable_reading is None:
            if raw_state == ArmState.DOWN:
                self._stable_reading = raw
                self._pending_state = None
                return raw

            if self._pending_state != raw_state:
                self._pending_state = raw_state
                self._pending_since = now
            self._pending_last = now

            if (now - self._pending_since) >= self._confirm_needed(raw):
                self._stable_reading = raw
                self._pending_state = None
                return raw

            return ArmReading(state=ArmState.DOWN, arm_rising=raw.arm_rising if raw else False)

        stable_state = self._stable_reading.state
        if raw_state == stable_state:
            self._stable_reading = raw if raw is not None else self._stable_reading
            # Keep a candidate alive across a brief contradiction rather than
            # discarding it: see confirm_gap_s. Clearing here unconditionally
            # meant a pose only ever confirmed if every single frame agreed.
            if (self._pending_state is None
                    or now - self._pending_last > self.c.confirm_gap_s):
                self._pending_state = None
            return self._stable_reading

        if self._pending_state != raw_state:
            self._pending_state = raw_state
            self._pending_since = now
        self._pending_last = now

        needed = (self.c.state_release_s if raw_state == ArmState.DOWN
                  else self._confirm_needed(raw))

        if (now - self._pending_since) >= needed:
            self._stable_reading = raw if raw is not None else ArmReading(state=ArmState.DOWN)
            self._pending_state = None
            return self._stable_reading

        return self._stable_reading

    def _confirm_needed(self, raw: Optional[ArmReading]) -> float:
        """How long a new non-DOWN state must persist before it is accepted.

        Normally state_confirm_s, which rejects single-frame phantoms. A
        raise that arrives on the end of a substantial sweep skips the wait:
        the sweep is itself multi-frame evidence of real movement, and a
        fast flourish may spend barely longer than state_confirm_s above the
        raise threshold — paying it would drop the gesture entirely.
        """
        if (raw is not None and raw.state == ArmState.SINGLE_UP
                and raw.sweep_climb >= self.c.sweep_confirm_climb
                and raw.sweep_progressive):
            # Not zero: the raise must still be seen on a second frame.
            # Zero let one frame through on its own, and the sweep behind it
            # is not always the arm moving — on 2026-10-03 a chin resting in
            # a hand read as a high, "progressive" arm (the wrist sits above
            # the shoulder however folded the arm is), then a single
            # hallucinated straight-arm frame fired SNAP. Costs a real
            # flourish one pose sample.
            return _FAST_CONFIRM_S
        return self.c.state_confirm_s

    # ── Posture ───────────────────────────────────────────────────────────

    def _note_reclined(self, now: float) -> None:
        self._recline.at = now

    def _note_posture(self, now: Optional[float], sh_mid: _Pt,
                      hip_mid: Optional[_Pt], shoulder_w: float,
                      lk: _Pt, rk: _Pt, hip_vis: float,
                      knee_vis: float) -> None:
        """Remember the last moment this body was clearly seen reclining.

        A per-frame posture test is not enough on its own. On the recorded
        false positives the model alternates, frame to frame, between two
        skeletons of the same reclining body: one correct (knees visible,
        torso leaning 45 degrees) and one hallucinated — a short, upright
        torso with the hips guessed somewhere up the reclining body and the
        knees essentially invisible. The correct frames are rejected and the
        hallucinated ones sail through, so the gesture still fires.

        Posture does not change in a third of a second. So a confident
        sighting of a reclining body discredits the upright-looking frames
        around it, rather than merely losing a vote to them. Measured as the
        age of the most recent reclining frame at the moment of firing:

            genuine gesture      2.5 s, 3.0 s, or never seen at all
            reclining on a couch 0.0 s, 0.0 s, 0.0 s, 1.2 s, 1.2 s

        Hence folded_recline_memory_s at 1.5 s, which sits in that gap.

        Deliberately one-directional: this can only ever suppress the
        gesture, and only on evidence confident enough to be worth trusting —
        hence the visibility floors, which are higher than the ones the
        gesture itself uses.
        """
        if now is None or hip_mid is None or shoulder_w <= 1e-6:
            return
        if hip_vis < self.c.folded_posture_visibility_min:
            return

        tdy = hip_mid[1] - sh_mid[1]
        tdx = hip_mid[0] - sh_mid[0]
        leaning = (tdy <= 0
                   or math.degrees(math.atan2(abs(tdx), tdy))
                   > self.c.folded_lean_max_deg)

        knees_up = False
        if self.c.folded_knees_veto and knee_vis >= self.c.folded_posture_visibility_min:
            knee_y = (lk[1] + rk[1]) / 2.0
            knees_up = ((hip_mid[1] - knee_y) / shoulder_w
                        > self.c.folded_knee_above_hip_max)

        if leaning or knees_up:
            self._note_reclined(now)

    def _reclined_recently(self, now: Optional[float]) -> bool:
        if now is None or self._recline.at is None:
            return False
        return (now - self._recline.at) <= self.c.folded_recline_memory_s

    def _folded_posture_ok(self, sh_mid: _Pt, hip_mid: Optional[_Pt],
                           shoulder_w: float, lk: _Pt, rk: _Pt,
                           vis) -> bool:
        return self._folded_posture_problem(sh_mid, hip_mid, shoulder_w,
                                            lk, rk, vis) is None

    def _folded_posture_problem(self, sh_mid: _Pt, hip_mid: Optional[_Pt],
                                shoulder_w: float, lk: _Pt, rk: _Pt,
                                vis) -> Optional[str]:
        """Is this body sitting or standing, rather than lying down? None if
        so, otherwise what disqualified it, with the measured value.

        FOLDED_ARMS asks a stricter posture question than any other gesture,
        because the pose it looks for is what a reclining body does by
        default: forearms resting on the chest, hands meeting in the middle.
        A couch-facing camera sees that for hours, and the generic `upright`
        flag does not exclude it — it only asks whether the torso is more
        vertical than horizontal, which a 40 degree recline satisfies.

        Two independent measurements, either of which disqualifies:

        * how far the torso leans off vertical, and
        * whether the knees have come up above the hips.

        See folded_lean_max_deg and folded_knee_above_hip_max for the
        recorded distributions each threshold sits between.
        """
        # Torso lean. Required, not merely "not contradicted" — see
        # folded_lean_max_deg.
        if hip_mid is None or shoulder_w <= 1e-6:
            return "hips not visible"
        tdy = hip_mid[1] - sh_mid[1]
        tdx = hip_mid[0] - sh_mid[0]
        if tdy <= 0:                       # hips at or above the shoulders
            return "hips at or above the shoulders"
        lean = math.degrees(math.atan2(abs(tdx), tdy))
        if lean > self.c.folded_lean_max_deg:
            return f"torso lean {lean:.0f} deg (max {self.c.folded_lean_max_deg:.0f})"

        # Knees, when they can be seen at all — and only if asked to; see
        # folded_knees_veto.
        if (self.c.folded_knees_veto
                and (vis(LEFT_KNEE) + vis(RIGHT_KNEE)) / 2.0 >= 0.20):
            knee_y = (lk[1] + rk[1]) / 2.0
            rise = (hip_mid[1] - knee_y) / shoulder_w   # +ve = knees above hips
            if rise > self.c.folded_knee_above_hip_max:
                return (f"knees {rise:.2f} shoulder widths above hips "
                        f"(max {self.c.folded_knee_above_hip_max:.2f})")

        return None

    # ── Classification ────────────────────────────────────────────────────

    def _classify_raw(self, landmarks: Optional[_Landmarks],
                      frame_w: int, frame_h: int,
                      now: Optional[float] = None) -> Optional[ArmReading]:
        """Classify pose landmarks into an ArmReading.

        Returns None if landmarks are missing or visibility is too low.
        now=None (direct/unit-test calls) skips the trajectory checks —
        rose_recently/wrist_still stay at their permissive defaults.
        """
        if landmarks is None:
            return None

        KV = self.c.keypoint_visibility_min

        def px(idx: int) -> _Pt:
            p = landmarks[idx]
            return (p.x * frame_w, p.y * frame_h)

        def vis(idx: int) -> float:
            return landmarks[idx].visibility

        # Furniture/ghost rejection — require at least ONE confident shoulder.
        if max(vis(LEFT_SHOULDER), vis(RIGHT_SHOULDER)) < self.c.pose_visibility_min:
            return None

        ls_ok, rs_ok = vis(LEFT_SHOULDER) >= KV, vis(RIGHT_SHOULDER) >= KV
        ls, rs = px(LEFT_SHOULDER), px(RIGHT_SHOULDER)
        le, re = px(LEFT_ELBOW), px(RIGHT_ELBOW)
        lw, rw = px(LEFT_WRIST), px(RIGHT_WRIST)
        lh, rh = px(LEFT_HIP), px(RIGHT_HIP)

        # Body reference from whichever shoulder(s) are actually visible.
        if ls_ok and rs_ok:
            sh_mid = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)
            shoulder_w = _dist(ls, rs)
        elif ls_ok:
            sh_mid, shoulder_w = ls, 0.0
        else:
            sh_mid, shoulder_w = rs, 0.0

        # Torso, and the upright flag — reported for diagnostics only now;
        # no gesture threshold depends on posture any more.
        hip_vis = (vis(LEFT_HIP) + vis(RIGHT_HIP)) / 2.0
        torso_len = 0.0
        upright: Optional[bool] = None
        hip_mid: Optional[_Pt] = None
        if hip_vis >= 0.20:
            hip_mid = ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)
            torso_len = _dist(sh_mid, hip_mid)
            torso_dy = hip_mid[1] - sh_mid[1]
            torso_dx = hip_mid[0] - sh_mid[0]
            upright = abs(torso_dy) >= abs(torso_dx) and torso_dy > 0

        # Reference length for the foreshortening guard and the cross-arms
        # geometry. Both candidates are now in pixels, so comparing them is
        # meaningful (in normalised coords it was not — see module docstring).
        body_size = max(shoulder_w, torso_len)

        # Scale sanity, before anything records this frame. A collapsed
        # skeleton must not reach the sweep history: the damage it does is
        # not a bad classification on this frame, it is that every later
        # frame's climb and rate get measured against it.
        #
        # Measured on SHOULDER WIDTH, not body_size. body_size is
        # max(shoulder_w, torso_len), and a collapsed skeleton frequently
        # keeps a spurious long torso — shoulders 28 px against a torso of
        # 118 in one recorded frame — so the max stays large and hides
        # exactly the collapse this is looking for. Shoulders are the scale
        # that survives, which is why the folded-arms geometry measures
        # against them too. See body_scale_min_ratio.
        if shoulder_w > 1e-6:
            if len(self._body_hist) >= self.c.body_scale_min_samples:
                median = float(np.median(self._body_hist))
                if (median > 1e-6
                        and shoulder_w < self.c.body_scale_min_ratio * median):
                    self._body_reject_run += 1
                    if self._body_reject_run <= self.c.body_scale_reject_run_max:
                        return None
                    # Persistently this size: it is not a glitch, it is the
                    # person. Forget the old scale and follow them.
                    self._body_hist.clear()
            self._body_reject_run = 0
            self._body_hist.append(shoulder_w)

        # Leg-raise guard: both knees above shoulder level means legs in the
        # air, not arms. Deliberately still frame-relative — a coarse
        # whole-body sanity check rather than a gesture measurement.
        lk, rk = px(LEFT_KNEE), px(RIGHT_KNEE)
        self._note_posture(now, sh_mid, hip_mid, shoulder_w, lk, rk,
                           hip_vis, (vis(LEFT_KNEE) + vis(RIGHT_KNEE)) / 2.0)
        if (vis(LEFT_KNEE) + vis(RIGHT_KNEE)) / 2.0 >= 0.20:
            if (lk[1] + rk[1]) / 2.0 < sh_mid[1] - self.c.leg_raise_margin * frame_h:
                return ArmReading(state=ArmState.DOWN, upright=bool(upright))

        # ── Per-arm metrics ───────────────────────────────────────────────
        # An arm whose elbow has collapsed onto the shoulder or the wrist is
        # not a straight arm, it is a keypoint the model could not place —
        # and it scores extension 1.00, better than any real arm. Treat the
        # side as unreadable rather than as perfect (see
        # _elbow_is_articulated).
        l_ok = (ls_ok and vis(LEFT_WRIST) >= KV and vis(LEFT_ELBOW) >= KV
                and _elbow_is_articulated(ls, le, lw))
        r_ok = (rs_ok and vis(RIGHT_WRIST) >= KV and vis(RIGHT_ELBOW) >= KV
                and _elbow_is_articulated(rs, re, rw))

        l_elev, l_ext, l_len = _arm_metrics(ls, le, lw) if l_ok else (0.0, 0.0, 0.0)
        r_elev, r_ext, r_len = _arm_metrics(rs, re, rw) if r_ok else (0.0, 0.0, 0.0)

        if now is not None:
            self._record(
                now,
                _SideSample(ok=l_ok, x=lw[0], y=lw[1], elevation=l_elev),
                _SideSample(ok=r_ok, x=rw[0], y=rw[1], elevation=r_elev),
            )

        def _judgeable(arm_len: float) -> bool:
            """Is this arm's projection long enough to trust its direction?"""
            if body_size <= 1e-6:
                return True   # nothing to compare against; stay permissive
            return arm_len >= self.c.min_arm_len_frac * body_size

        def _raised(elev: float, ext: float, arm_len: float, ok: bool) -> bool:
            return (ok
                    and _judgeable(arm_len)
                    and elev >= self.c.raise_elevation_min
                    and ext >= self.c.arm_extension_min)

        l_raised = (_raised(l_elev, l_ext, l_len, l_ok)
                    and not self._hand_on_head(ls, lw, shoulder_w))
        r_raised = (_raised(r_elev, r_ext, r_len, r_ok)
                    and not self._hand_on_head(rs, rw, shoulder_w))

        both_sh_ok = ls_ok and rs_ok

        # ── Two-handed gestures (need BOTH shoulders confidently visible) ──
        if both_sh_ok and l_ok and r_ok:
            # Sideways position is measured along the person's OWN left-right
            # axis (right shoulder -> left shoulder), not raw image x.
            #
            # Using image x silently assumes an orientation. A person facing
            # the camera is mirrored: their right shoulder appears on the
            # image's LEFT, so their right wrist sits left of the midline
            # while simply hanging at their side — which the old test read as
            # "crossed past the midline". Both arms resting down therefore
            # classified as CROSS_ARMS, stealing gestures from an obvious
            # raise. Projecting onto the shoulder axis makes "toward my other
            # shoulder" mean the same thing whichever way the person faces.
            axis = ((ls[0] - rs[0]) / shoulder_w,
                    (ls[1] - rs[1]) / shoulder_w) if shoulder_w > 1e-6 else (1.0, 0.0)

            def _toward_left(p: _Pt) -> float:
                """Signed distance from the body midline along the shoulder
                axis: positive = toward this person's left shoulder."""
                return ((p[0] - sh_mid[0]) * axis[0]
                        + (p[1] - sh_mid[1]) * axis[1])

            # Chest band, shared by the two folded-style poses: between the
            # shoulder line and the hip line, with a little slack at each end.
            def _chest_band(pad_frac: float):
                pad = pad_frac * (torso_len or shoulder_w)
                bottom = (hip_mid[1] if hip_mid is not None
                          else sh_mid[1] + 1.2 * shoulder_w)
                return sh_mid[1] - pad, bottom + pad

            # FOLDED_ARMS: hands brought together at the centre of the chest,
            # facing the camera, sitting or standing.
            #
            # Tested before CROSS_ARMS because it is the stricter pose: it
            # additionally demands the wrists stay NEAR the midline rather
            # than crossing past it, that the arms be bent, that the body be
            # square to the camera, and that it be upright.
            if self.c.detect_folded_arms and shoulder_w > 1e-6:
                # Everything below is scaled by shoulder width. See
                # folded_chest_depth for why torso length cannot be used.
                fold_top = sh_mid[1] - self.c.folded_chest_pad * shoulder_w
                fold_bottom = sh_mid[1] + self.c.folded_chest_depth * shoulder_w
                near_mid = self.c.folded_midline_max * shoulder_w
                hands_mid = ((lw[0] + rw[0]) / 2.0, (lw[1] + rw[1]) / 2.0)
                hands_together = (
                    _dist(lw, rw) <= self.c.folded_wrist_proximity * shoulder_w
                    and abs(_toward_left(hands_mid)) <= near_mid)
                at_chest = (fold_top < lw[1] < fold_bottom
                            and fold_top < rw[1] < fold_bottom)
                bent = (l_ext <= self.c.folded_extension_max
                        and r_ext <= self.c.folded_extension_max)
                arms_bent = bent
                hands_gap = (_toward_left(lw) - _toward_left(rw)) / shoulder_w
                standing = (hip_mid is not None
                            and min(vis(LEFT_KNEE), vis(RIGHT_KNEE))
                                >= self.c.folded_posture_visibility_min
                            and ((lk[1] + rk[1]) / 2.0 - hip_mid[1]) / shoulder_w
                                >= self.c.folded_standing_knee_drop)
                gap_max = (self.c.folded_hands_gap_max if standing
                           else self.c.folded_hands_gap_max_seated)
                overlapped = gap_max <= 0 or hands_gap <= gap_max
                # Forearms level across the chest: how far the wrists sit
                # above the elbows, in shoulder widths. See
                # folded_wrist_above_elbow_min.
                lift = (((le[1] - lw[1]) + (re[1] - rw[1])) / 2.0) / shoulder_w
                level = (self.c.folded_wrist_above_elbow_max <= 0
                         or self.c.folded_wrist_above_elbow_min <= lift
                         <= self.c.folded_wrist_above_elbow_max)
                bent = bent and level and overlapped
                # Arm span: upper arm plus forearm, in shoulder widths.
                # extension is |shoulder-wrist| / (upper + fore), so the sum
                # comes straight back out of the two numbers already
                # computed. An occluded body reads long here — the model
                # splays the elbows against narrow visible shoulders.
                span = 0.0
                for _len, _ext in ((l_len, l_ext), (r_len, r_ext)):
                    if _ext > 1e-6:
                        span = max(span, (_len / _ext) / shoulder_w)
                proportioned = span <= self.c.folded_arm_span_max
                # Resolved well enough to trust. A person too small or too
                # poorly detected to measure produces plausible-looking
                # ratios out of noise — the laptop false positive had
                # 40 px shoulders against 80-108 for the real gesture.
                head_len = _dist(sh_mid, px(NOSE))
                resolved = (head_len > 1e-6
                            and shoulder_w / head_len >= self.c.folded_resolution_min
                            and min(vis(LEFT_SHOULDER), vis(RIGHT_SHOULDER),
                                    vis(LEFT_WRIST), vis(RIGHT_WRIST))
                                >= self.c.folded_visibility_min)
                # Square to the camera, and upright — both from the head and
                # shoulders alone. Turned side-on the wrists overlap in the
                # image whatever the hands are doing; lying down, forearms on
                # the chest are this exact shape, and a couch-facing camera
                # sees that for hours. The nose sits above the shoulder line
                # when seated or standing and beside it when reclined.
                facing = resolved
                head_up = (sh_mid[1] - px(NOSE)[1]) > 0
                posture = self._folded_posture_problem(sh_mid, hip_mid,
                                                       shoulder_w, lk, rk, vis)
                reclined = self._reclined_recently(now)
                folded_now = (hands_together and at_chest and bent and proportioned
                              and facing and head_up and not reclined
                              and posture is None)
                if folded_now:
                    self._fold_strict_at = now
                elif self._fold_holds_through_nod(
                        now, hands_together, arms_bent, proportioned, facing, reclined,
                        posture, lw, rw, fold_top, fold_bottom, shoulder_w):
                    nodded, dip = self._note_fold_head(
                        now, sh_mid, px(NOSE), shoulder_w,
                        hands=((lw[0] + rw[0]) / 2.0, (lw[1] + rw[1]) / 2.0))
                    return ArmReading(state=ArmState.FOLDED_ARMS,
                                      upright=bool(upright),
                                      nodded=nodded, nod_dip=dip)
                if not (hands_together and at_chest and bent and proportioned
                        and facing and head_up and not reclined
                        and posture is None):
                    gap = _dist(lw, rw) / shoulder_w
                    if (gap <= self.c.folded_near_miss_slack
                            * self.c.folded_wrist_proximity
                            and fold_top - shoulder_w < min(lw[1], rw[1])
                            and max(lw[1], rw[1]) < fold_bottom + shoulder_w):
                        why = []
                        if not hands_together:
                            why.append(
                                f"hands {gap:.2f} shoulder widths apart or off "
                                f"centre (max {self.c.folded_wrist_proximity:.2f}, "
                                f"centre {self.c.folded_midline_max:.2f})")
                        if not at_chest:
                            low = (max(lw[1], rw[1]) - sh_mid[1]) / shoulder_w
                            why.append(f"hands {low:.2f} shoulder widths below "
                                       f"the shoulders (band "
                                       f"{-self.c.folded_chest_pad:.2f} to "
                                       f"{self.c.folded_chest_depth:.2f})")
                        if not arms_bent:
                            why.append(f"arms too straight (extension "
                                       f"{l_ext:.2f}/{r_ext:.2f}, max "
                                       f"{self.c.folded_extension_max:.2f})")
                        if not overlapped:
                            why.append(f"forearms not overlapped: hands "
                                       f"{hands_gap:+.2f} shoulder widths short of "
                                       f"passing (max {gap_max:.2f})")
                        if not level:
                            why.append(f"forearms not level: wrists {lift:+.2f} "
                                       f"shoulder widths above the elbows (band "
                                       f"{self.c.folded_wrist_above_elbow_min:.2f} to "
                                       f"{self.c.folded_wrist_above_elbow_max:.2f})")
                        if not proportioned:
                            why.append(f"arm span {span:.2f} (max "
                                       f"{self.c.folded_arm_span_max:.2f})")
                        if not facing:
                            ratio = shoulder_w / head_len if head_len > 1e-6 else 0.0
                            why.append(f"not resolved or not facing: shoulders/head "
                                       f"{ratio:.2f} (min "
                                       f"{self.c.folded_resolution_min:.2f})")
                        if not head_up:
                            why.append("head not above shoulders")
                        if reclined:
                            why.append("seen reclining in the last "
                                       f"{self.c.folded_recline_memory_s:.1f}s")
                        if posture is not None:
                            why.append(posture)
                        self._log_fold_miss(now, why)
                if (hands_together and at_chest and bent and proportioned
                        and facing
                        and head_up
                        and not reclined
                        and posture is None):
                    nodded, dip = self._note_fold_head(
                        now, sh_mid, px(NOSE), shoulder_w,
                        hands=((lw[0] + rw[0]) / 2.0, (lw[1] + rw[1]) / 2.0))
                    return ArmReading(state=ArmState.FOLDED_ARMS,
                                      upright=bool(upright),
                                      nodded=nodded, nod_dip=dip)

            # CROSS_ARMS: each wrist past the body midline onto the OTHER
            # side, at chest height, wrists close together. Distances are
            # multiples of shoulder width so this holds at any camera distance.
            if self.c.detect_cross_arms and shoulder_w > 1e-6:
                cross = self.c.cross_arms_min_crossing * shoulder_w
                rw_crossed = _toward_left(rw) >= cross      # right hand gone left
                lw_crossed = _toward_left(lw) <= -cross     # left hand gone right
                pad = self.c.cross_arms_chest_pad * (torso_len or shoulder_w)
                chest_top = sh_mid[1] - pad
                chest_bottom = (hip_mid[1] if hip_mid is not None
                                else sh_mid[1] + 1.2 * shoulder_w) + pad
                at_chest = (chest_top < rw[1] < chest_bottom
                            and chest_top < lw[1] < chest_bottom)
                close = _dist(lw, rw) < self.c.cross_arms_wrist_proximity * shoulder_w
                if rw_crossed and lw_crossed and at_chest and close:
                    return ArmReading(state=ArmState.CROSS_ARMS, upright=bool(upright))

            # T_POSE: both arms straight, level, and reaching to their own sides.
            band = self.c.tpose_elevation_band
            lat = self.c.tpose_lateral_min
            if (self.c.detect_t_pose
                    and abs(l_elev) <= band and abs(r_elev) <= band
                    and l_ext >= self.c.arm_extension_min
                    and r_ext >= self.c.arm_extension_min
                    and _judgeable(l_len) and _judgeable(r_len)
                    # …each reaching out on its OWN side, measured along the
                    # body's left-right axis rather than image x, so this
                    # works whichever way the person faces (see _toward_left).
                    and _toward_left(lw) >= lat * l_len
                    and _toward_left(rw) <= -lat * r_len):
                return ArmReading(state=ArmState.T_POSE, upright=bool(upright))

            # BOTH_UP: both arms raised.
            if (self.c.detect_both_up and l_raised and r_raised
                    and self._arms_spread(lw, rw, le, re)):
                return ArmReading(state=ArmState.BOTH_UP, upright=bool(upright))

        # ── SINGLE_UP — per side, works with only one visible shoulder ─────
        # Not while the other hand is clearly overhead too: see
        # other_arm_overhead_max.
        def _overhead(elev: float, ok: bool, sh: int, el: int, wr: int) -> bool:
            if not ok or min(vis(sh), vis(el), vis(wr)) < self.c.other_arm_overhead_visibility:
                return False
            if self.c.other_arm_overhead_max > 0 and elev >= self.c.other_arm_overhead_max:
                return True
            rise_max = self.c.other_hand_rise_max
            return (rise_max > 0 and shoulder_w > 1e-6
                    and (px(sh)[1] - px(wr)[1]) / shoulder_w >= rise_max)

        # Measured from the shoulder and wrist alone, NOT from l_elev/r_elev:
        # those are zeroed when the side fails _elbow_is_articulated, and
        # whether a hand is overhead has nothing to do with where the model
        # put the elbow. On 2026-10-29 both hands went straight up together;
        # on the one frame the right elbow landed on the shoulder, the right
        # arm became "unreadable", this veto saw no second hand, and the left
        # arm fired a snap.
        def _wrist_elevation(sh_ok: bool, sh: _Pt, wr: int) -> Tuple[float, bool]:
            if not (sh_ok and vis(wr) >= KV):
                return 0.0, False
            w = px(wr)
            d = _dist(sh, w)
            return ((sh[1] - w[1]) / d if d > 1e-6 else 0.0), True

        l_over = _overhead(*_wrist_elevation(ls_ok, ls, LEFT_WRIST),
                           LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
        r_over = _overhead(*_wrist_elevation(rs_ok, rs, RIGHT_WRIST),
                           RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
        need = self.c.other_hand_memory_frames
        if need > 0 and now is not None:
            self._over_hist.append((now, l_over, r_over))
            while now - self._over_hist[0][0] > self.c.other_hand_memory_s:
                self._over_hist.popleft()
            l_over = l_over or sum(h[1] for h in self._over_hist) >= need
            r_over = r_over or sum(h[2] for h in self._over_hist) >= need
        r_raised = r_raised and not l_over
        l_raised = l_raised and not r_over

        if r_raised or l_raised:
            if r_raised:
                side, wrist, elbow = Side.RIGHT, rw, re
                elev, ext, arm_len = r_elev, r_ext, r_len
            else:
                side, wrist, elbow = Side.LEFT, lw, le
                elev, ext, arm_len = l_elev, l_ext, l_len

            if now is not None:
                rose, rise_delta = self._rose_recently(side, elev, now)
                still = self._wrist_still(side, wrist[0], wrist[1], now, arm_len)
                climb, rate, progressive = self._sweep(side, elev, now)
            else:
                rose, still, rise_delta = True, True, 0.0
                climb, rate, progressive = 0.0, 0.0, False

            return ArmReading(
                state=ArmState.SINGLE_UP,
                raised_side=side,
                wrist_x=wrist[0],
                wrist_y=wrist[1],
                elevation=elev,
                extension=ext,
                arm_len_px=arm_len,
                forearm_dy=(elbow[1] - wrist[1]) / frame_h,
                upright=bool(upright),
                rose_recently=rose,
                wrist_still=still,
                rise_delta=rise_delta,
                sweep_climb=climb,
                sweep_rate=rate,
                sweep_progressive=progressive,
            )

        # Nothing raised — report the higher arm's geometry for the overlay,
        # including its sweep, so the chime can fire while the arm is still
        # on its way up rather than after it arrives.
        if l_ok and (not r_ok or l_elev >= r_elev):
            best_side, best_elev, best_ext, best_len = Side.LEFT, l_elev, l_ext, l_len
        else:
            best_side, best_elev, best_ext, best_len = Side.RIGHT, r_elev, r_ext, r_len
        if now is not None and (l_ok or r_ok):
            climb, rate, progressive = self._sweep(best_side, best_elev, now)
        else:
            climb, rate, progressive = 0.0, 0.0, False
        rising = max(l_elev if l_ok else -1.0,
                     r_elev if r_ok else -1.0) >= self.c.arm_rising_elevation
        return ArmReading(state=ArmState.DOWN, upright=bool(upright),
                          elevation=best_elev, extension=best_ext,
                          arm_len_px=best_len, arm_rising=rising,
                          sweep_climb=climb, sweep_rate=rate,
                          sweep_progressive=progressive)
