# Endora — Claude Code Guidelines

## Before every commit / push

1. **Bump the version** in both:
   - `endora/version.py` — `__version__ = "1.9.X"`
   - `endora/config.json` — `"version": "1.9.X"`
   Use the next patch number (check `git log --oneline -1` for current).

2. **Run the test suite** and confirm all pass:
   ```
   cd endora && .venv/bin/python -m pytest tests/ -q
   ```
   Fix any failures before committing.

## Project layout

- `endora/core/` — state machine, fusion, feedback logger
- `endora/cameras/` — YOLO pose model, arm tracker, analyser
- `endora/config/settings.py` — what a user can change (camera view, gesture on/off, a few limits)
- Detection thresholds are fixed: defaults of `ArmTrackerConfig` / `StateMachineConfig`, constants in `cameras/analyser.py`
- `endora/tests/` — pytest suite (no MediaPipe/YOLO needed)

## Python environment

Use `.venv` inside `endora/`: `endora/.venv/bin/python`

## Commit message style

`v1.9.X: short description of change`

## Z-Wave labelling button (Home Assistant)

A Fibaro FGPB-101 button (HA device `f439c6734a5f7e8095f8b7c9d6d66932`) is
dedicated to labelling Endora training samples:

| Press | Action | Endpoint |
|---|---|---|
| 1x | newest fired gesture → `intended` | `POST /label/last` |
| 2x | newest fired gesture → `not_intended` | `POST /label/last` |
| hold (also 3x/4x/5x) | save last 15 s as a missed gesture | `POST /capture` + `/feedback` `fn` |

- `/label/last` writes `capture_labels.json` and refuses a fire older than
  5 min (`LABEL_LAST_MAX_AGE_S` in `cameras/debug_server.py`).
- HA side (`ssh -p 22222 root@homeassistant`): automations `endora_button_intended`,
  `endora_button_fp`, `endora_button_missed` in `/config/automations.yaml`;
  rest commands `endora_label_last`, `endora_missed_gesture`, `endora_feedback`
  in `/config/rest_commands.yaml`, all pointing at `http://10.0.0.141:8765`.
- 2x deliberately does not call `/feedback` `fp`: that log has no age limit
  and once marked an 8-minute-old snap.
- Use hold for misses: this button reported triple presses as double presses
  in testing, even with triple-click scene events enabled.
- If the recorder windows or the debug server routes change, keep the button
  working (`TestRecorder` defaults: 15 s keypoints and crops).
