# Voxel Gesture

Draw in 3D with your bare hands. A webcam (or a local video file) feeds MediaPipe hand tracking; your
fingertip becomes a cursor in a snapped 3D voxel grid, and a pinch lays down voxels.

This repository was rewritten from a 111-line prototype (preserved in `legacy/prototype_main.py`) into a
modular application. See `PROJECT_AUDIT_REPORT.md` for the audit that motivated the rewrite.

## Features

- Right-hand cursor and drawing, left-hand scene rotation, fist erase, two-finger tool/colour change
- Voxels snapped to an integer grid, no duplicates, gap-free strokes at any hand speed (face-connected traversal)
- 9 colours, new voxels take the selected colour, existing voxels keep theirs
- Undo / redo (a whole stroke or clear is one step), clear with confirmation, grid toggle, voxel counter
- Cursor lands exactly under your fingertip at every depth (the audit's depth mismatch is fixed, see below)
- Placement preview with the real brush footprint, depth guides (floor and back-wall shadows plus drop/depth lines), a dot-and-ring
  cursor that cannot be mistaken for a voxel, and a DRAWING / READY / ERASING / HAND LOST state chip
- Brush size 1-5 cells, cursor stabilisation (Off / Low / Medium / High), optional interpolation, depth modes (Hold / Free / Off)
- Rotation / zoom / pan, mouse and keyboard fallback for every action
- Threaded capture and tracking; the render thread never waits on the camera or on MediaPipe
- Webcam or local video file; the source layer is pluggable so other sources can be added later
- Camera loss, missing model and MediaPipe errors are shown in the UI instead of crashing or looping

## Architecture

```
main.py                 CLI entry point
config.py               every tunable value (dataclasses) + model path/URL/SHA-256
core/
  types.py              Frame, HandObservation, TrackingResult (immutable)
  frame_source.py       FrameSource ABC, WebcamSource, VideoFileSource, registry (create_source)
  camera_manager.py     capture thread, LatestSlot mailbox, reconnect, status
  geometry.py           camera/projection maths, SceneTransform, depth-from-hand-size
  application.py        wires everything, input handling, per-frame tick
vision/
  hand_tracker.py       MediaPipe VIDEO mode, model download + checksum, TrackingThread
  landmark_processor.py One-Euro smoothing, hand-size-normalised pinch ratio
  gesture_recognizer.py landmark geometry -> pose features (no hard-coded pixels)
  overlay.py            skeleton drawing
gestures/
  gesture_state.py      per-hand state machine: hysteresis, debounce, tracking-loss grace
  gesture_controller.py (hand, gesture) -> action map, cursor/rotation/depth output
voxel/
  voxel_grid.py         dense uint8 grid, snapping, bounds
  voxel_manager.py      place/erase/recolour/clear, undo/redo, stroke grouping, limits
  voxel_engine.py       tools, stroke traversal, vectorised mesh build (hidden faces culled)
  voxel_materials.py    the 9-colour palette
rendering/              scene manager (video plane, grid, one voxel mesh, cursor, preview), orbit controller, shading
ui/                     layout, theme, procedural icons, widgets, toolbar, HUD, properties panel
assets/hand_landmarker.task   MediaPipe model (official float16 build, checksum verified)
legacy/prototype_main.py      the original prototype (only its model path changed)
tests/                  see "Tests"
```

Data flow: `capture thread -> LatestSlot -> tracking thread -> LatestSlot -> render thread`. Slots hold only the
newest item, so a slow stage drops frames instead of building latency. Recognition (`vision/`, `gestures/`)
produces actions; only `core/application.py` applies them to the voxel engine and scene.

### Coordinate mapping (why there are no magic multipliers)

The camera sits at the origin looking down +z. A fingertip at image position (u, v) defines a ray through the
perspective lens; the cursor is placed at distance `d` along that ray, so it is always exactly under the
fingertip. `d` comes from the hand's apparent size relative to a reference (`D/D_ref = ref_scale/scale`,
clamped), recentred with `C` or the Origin button. Ursina's `camera.fov` is the **horizontal** FOV; the code reads
the lens's real horizontal/vertical FOV instead of assuming. Orbit rotates the voxel scene, not the camera.

## Requirements

- Python 3.10+ (developed and tested on 3.13)
- A webcam, or any local video file (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`)
- Packages in `requirements.txt`. Tested with ursina 8.3.0, mediapipe 1.5.0, numpy 2.5, opencv 5.1, Pillow 13.
  The lower bounds in `requirements.txt` are untested guesses.

## Install

Windows (PowerShell):

```powershell
git clone <repo-url> voxel_gesture_v2
cd voxel_gesture_v2
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If script activation is blocked: `Set-ExecutionPolicy -Scope Process Bypass`.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Model setup

The model ships at `assets/hand_landmarker.task`. If it is missing, the app downloads the official file once
from Google's MediaPipe storage, verifies its SHA-256, and refuses a corrupt download. To use another copy pass
`--model PATH`. Offline: place the file at `assets/hand_landmarker.task` yourself.

## Run

```bash
python main.py                      # webcam 0
python main.py --camera 1           # another webcam
python main.py --video clip.mp4     # local video file
python main.py --video clip.mp4 --loop
python main.py --no-camera          # mouse and keyboard only
python main.py --no-mirror          # do not mirror the image
python main.py --size 1536x800      # window size
```

Web URLs are intentionally not supported: `--video https://...` shows a "not supported, use a local file" notice in the app (mouse editing still works). The source registry
(`core.frame_source.register_source_factory`) is where a URL source can be added later.

## Gesture controls

Defaults (right-handed). All are rebindable in `config.GestureConfig.action_map`; the properties panel's
"Draw hand" button swaps the hands for left-handed use.

| Hand  | Gesture            | Action                                              |
|-------|--------------------|-----------------------------------------------------|
| Right | Index finger point | Move the cursor                                     |
| Right | Thumb + index pinch| Draw (or recolour / erase / per the active tool)    |
| Right | Open palm          | Stop: ends the stroke                               |
| Right | Fist               | Erase voxels under the cursor                       |
| Right | Two fingers (hold) | Cycle tool (once per hold, 1 s cooldown)            |
| Left  | Pinch + move       | Rotate the scene                                    |
| Left  | Open palm          | Stop                                                |
| Left  | Two fingers (hold) | Cycle colour                                        |

Pinch is measured against palm size, so it works at any distance. It uses separate on/off thresholds (0.30 / 0.48
by default; Low/Normal/High sensitivity in the panel) to avoid flicker.

### Depth, stabilisation and stroke safety

- **Depth** comes from apparent hand size and is noisy (a few percent of jitter is normal). Three modes (panel > Depth):
  *Hold* (default) freezes depth for the length of a stroke, so a stroke is planar and the pinch itself cannot move it in z;
  *Free* lets depth follow the hand during a stroke; *Off* ignores hand size. In Hold and Free the depth ignores changes
  smaller than 4 % of the hand distance (a dead band) and is low-passed, so the cursor never steps. Depth is limited to the
  grid's own half-depth, so the pen cannot leave the drawing volume. Press `C` to recentre the depth origin.
- **Stabilise** (Off / Low / Medium / High) sets how strongly the cursor that drives drawing is smoothed.
- **Interpolate**: *Connected* (default) fills every cell between two samples so a fast stroke has no gaps; *Off* places only
  the sampled cells.
- **Tracking loss**: while the hand is lost the cursor turns into an amber ring and nothing is drawn; when the hand returns the
  pen restarts at its new position (no line is drawn across the gap). A one-update cursor leap of more than 10 cells is treated
  as a tracking glitch and ignored.
- **Brush** 1-5 sets the edge length (in cells) of the cube each update affects. It is not the same as voxel size.

## Mouse and keyboard

| Input            | Action                          | Input            | Action                |
|------------------|---------------------------------|------------------|-----------------------|
| Left mouse       | Draw with the active tool       | 1-9              | Select colour         |
| Right mouse drag | Orbit                           | V / B / E / R    | Cursor / Draw / Eraser / Rotate |
| Middle drag      | Pan                             | G                | Toggle grid           |
| Wheel            | Zoom                            | P / H / F        | Panel / skeleton / feed opacity |
| W / S            | Mouse depth                     | C                | Recentre hand depth   |
| Ctrl+Z           | Undo                            | Ctrl+Y, Ctrl+Shift+Z | Redo              |
| X (twice)        | Clear all (undoable)            | Home / 0         | Reset view            |
| [ / ]            | Brush size - / +                | U                | Toggle depth guides   |
| Esc              | Quit                            |                  |                       |

## Tests

```bash
python -m pytest tests                     # pure-logic tests; no webcam, no display
```

`tests/test_app_integration.py` drives the real Ursina app with a fake camera and scripted hands and needs a
display. It is skipped automatically on a Linux machine with no `DISPLAY`. On a headless Linux box:

```bash
xvfb-run -a python -m pytest tests/test_app_integration.py
```

Real MediaPipe is exercised only on blank frames (model loads, VIDEO-mode timestamps, no phantom hands). Gesture
logic is tested on synthetic kinematic hands from `tests/hand_factory.py`; no recorded hand data is used.

## Troubleshooting

- **"Camera unavailable"**: close other apps using the camera, try `--camera 1`, or use `--video`. On Windows the
  app uses DirectShow; check Settings > Privacy > Camera.
- **Hand not detected**: face a light source, keep the whole hand in frame, and try `H` to see the skeleton.
- **Cursor depth feels off**: hold your hand at a comfortable distance and press `C` to recentre.
- **Pinch triggers too easily / not at all**: change Sensitivity in the panel.
- **Left and right swapped**: MediaPipe handedness assumes a mirrored image; with `--no-mirror` the app inverts
  labels. If your camera is already mirrored in hardware, use the panel's "Draw hand" swap.
- **Model download fails**: download `hand_landmarker.task` manually into `assets/` (see Model setup).
- **Linux: `libEGL.so.1` missing** when MediaPipe loads: install your distro's libegl package.
- **Low FPS**: lower the window size, reduce voxel count, or raise voxel size.

## Limitations

- Webcam, display and real-hand behaviour have **not** been verified on real hardware. The depth dead band, the stabilisation
  presets, the 10-cell glitch limit and the default voxel size were chosen from measured noise models and synthetic hands,
  not from recordings of real use. All development ran in
  a headless container with software rendering and synthetic hands. Detection quality, gesture thresholds and
  latency on a real camera still need tuning by someone holding a webcam.
- Depth comes from apparent hand size, so it is relative and noisy; it is not a metric depth measurement.
- Single hand per role (one left, one right); extra detected hands are arbitrated by score.
- The grid is a bounded box (`grid_half_extent`, 12 by default) and capped at `max_voxels` (20000).
- Video files are for testing and demos; URL / streaming sources are not implemented.
- FPS numbers measured in the container (about 33-40 UI FPS, ~12 ms MediaPipe per frame) are specific to that
  CPU and software GL; they are not benchmarks.
- Only tested with Python 3.13 and the package versions listed above.

## Prototype

`legacy/prototype_main.py` is the original script, kept for reference. Run it from the repo root with
`python legacy/prototype_main.py`.
