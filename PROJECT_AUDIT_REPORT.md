# PROJECT AUDIT REPORT — Voxel Gesture ("AR Voxel Builder")

Audit date: 2026-12-26 · Branch: `claude/cool-knuth-i7iv36` · Commit audited: `d0bd47c` ("first commit")

**Evidence convention.** `[V]` = verified by reading the code or running a command in this audit. `[A]` = assumption or inference from library behaviour, not verified here. `[NM]` = not measured (no benchmark was run).

**Audit limits (verified).** The audit sandbox has no `cv2`, `mediapipe` or `ursina` installed, no `/dev/video*` camera, and no display. The application therefore **was not run**. All behavioural claims come from static reading of `main.py`. No runtime, FPS, latency, CPU or memory figures exist in this report, and none are invented. Dependencies were not installed (per the rules). The only files created by this audit are this report and a scratch download outside the repo.

---

## 1. Executive Summary

The repository is a **single 111-line script (`main.py`) plus a 7.8 MB MediaPipe model file**. It is a working-looking prototype of an "AR voxel sketching" toy: the webcam feed is shown as a background, the right-hand index finger is a 3D cursor, a thumb–index pinch draws cubes, and a left-hand pinch rotates the drawing.

**Condition: early proof of concept, not a product.** There is no package structure, no tests, no dependency manifest, no README, no configuration, no persistence, no error handling, and no video-file/URL support. Everything (camera, vision, game engine, state, rendering, UI) lives in module-level globals and one `update()` function.

Biggest problems:

1. **Hard-coded camera index 0 and an unbounded busy-loop at startup** (`main.py:11-17`): with no camera the program hangs forever at 100 % CPU; the camera is also the *only* input, so video files/URLs are unsupported.
2. **Detection is stateless and unfiltered** (`RunningMode.IMAGE`, raw pinch distance, a single fixed threshold, no hysteresis or smoothing, `main.py:28-33, 79, 87`): expect flicker, accidental strokes and stroke fragmentation.
3. **Everything runs synchronously on the render thread** (`cap.read()` + MediaPipe inference + texture upload per frame, `main.py:60-69`): rendering FPS is capped by inference + capture latency.
4. **A new GPU texture is created every frame** (`main.py:66`) and **voxel entities are never removed** (`main.py:92`): likely memory/GPU growth `[A]`.
5. **Depth mismatch between video plane (z=20) and cursor plane (z=15)** (`main.py:37-39, 85`): the cursor is probably not under the fingertip on screen (see §4).
6. The "voxels" are **not on a grid** and "Release to Fill" does nothing but swap a wireframe model for a solid cube.

The project can be made good, but should be restructured before new features (see §13).

---

## 2. Project Overview

| Item | Finding |
|---|---|
| What it does `[V]` | Webcam AR toy: draw freehand 3D cube trails with a right-hand pinch; rotate the whole drawing with a left-hand pinch. |
| Intended users `[A]` | Hobbyists/demo audiences; no documentation states any target user. |
| Window title `[V]` | `'AR Voxel Builder'` (`main.py:22`) — differs from repo name "voxel_gesture_v2". |
| Stack `[V]` | Python (3.13 in sandbox; target version undeclared), **Ursina** (Panda3D wrapper) for 3D/UI, **OpenCV** for capture, **MediaPipe Tasks `HandLandmarker`** (float16 model), **Pillow**, stdlib `math/os/urllib`. Numpy is an implicit dependency of MediaPipe/OpenCV. |
| Dev status | One commit, one file. Prototype / pre-alpha. |

### Startup → shutdown (verified from code)

1. Imports (`ursina *`, cv2, mediapipe, PIL) — module-level side effects begin immediately.
2. Open `cv2.VideoCapture(0)`, request 1280×720, then **spin on `cap.read()` until success** (`:11-17`).
3. Create the Ursina app sized to the first frame's `w×h` (`:19-22`).
4. If `hand_landmarker.task` is absent, download it with `urllib.request.urlretrieve` (`:24-26`); it *is* committed, so the download path is normally dead code.
5. Build `HandLandmarker` in `IMAGE` mode, `num_hands=2` (`:28-33`).
6. Set camera (fov 40), create video-background quad at z=20, `draw_anchor` at z=15, a wireframe cursor, two static `Text` labels (`:35-51`).
7. `app.run()` starts the Ursina loop, which calls `update()` every frame (`:53-111`).
8. **Shutdown:** closing the window ends Ursina. `cap.release()` and `landmarker.close()` are never called `[V]`; the OS reclaims them.

Per-frame `update()`: resize bg quad → read frame → mirror → BGR→RGB → PIL → new `Texture` → MediaPipe detect → per hand: compute thumb–index distance → Right: move cursor, draw/finish stroke; Left: rotate anchor.

---

## 3. Repository Structure

```
voxel_gesture_v2/
├── main.py                 111 lines — the entire application
└── hand_landmarker.task    7,819,105 B binary MediaPipe model (tracked in git)
```

`git ls-files` returns exactly these two files `[V]`.

| Question | Answer |
|---|---|
| Entry point | `main.py` (run `python main.py`; no `if __name__ == "__main__"` guard, so importing it launches the camera and window). |
| Core modules | None — there are no modules. Responsibilities (capture, inference, gesture logic, rendering, UI) are interleaved inside `main.py`. |
| Module communication | Module-level globals (`cap`, `landmarker`, `cursor`, `draw_anchor`, `current_stroke`, `is_drawing`, `last_placed_pos`) read/written by `update()` via `global`. |
| Unused / duplicated files | None. `hand_landmarker.task` is the sole asset; verified SHA-256 `fbc2a300…cde1` is **identical to the official Google download** `[V]`, so the auto-download branch is redundant but harmless. |
| Missing standard files | `README`, `requirements.txt`/`pyproject.toml`, `.gitignore`, `LICENSE`, tests, CI, config, docs. |
| Configuration | None. All values are literals: resolution 1280×720, fov 40, `cam_dist` 20, `PINCH_THRESHOLD` 0.05, lerp rates 15 and 5, voxel spacing 0.8, `num_hands` 2, camera index 0. No env vars or config file. |
| Name drift | The repo is `voxel_gesture_v2` but there is no v1 artefact or history to compare against `[V]`. |

---

## 4. Technical Architecture

### Execution & data flow

```mermaid
flowchart TD
    CAM["Webcam 0 (cv2.VideoCapture)"] -->|"BGR frame, blocking read()"| UPD["update() — Ursina main loop"]
    UPD --> FLIP["cv2.flip + BGR→RGB"]
    FLIP --> PIL["PIL.Image → new ursina Texture every frame"]
    PIL --> BG["video_bg quad (z=20, child of camera)"]
    FLIP --> MPI["mp.Image"]
    MPI --> HL["HandLandmarker.detect() — IMAGE mode, synchronous"]
    HL -->|"21 landmarks + handedness ×≤2"| G{"Hand label?"}
    G -->|Right| R["pinch = dist(thumb4, index8) < 0.05"]
    R -->|"always"| CUR["cursor lerp to index tip (z=15)"]
    R -->|pinched| ADD["spawn wireframe_cube under draw_anchor if >0.8 from last"]
    R -->|"released after drawing"| FILL["model → 'cube' for current stroke"]
    G -->|Left| L["pinch → set draw_anchor rotation_x/y"]
    ADD --> SCENE["Ursina scene graph (unbounded Entities)"]
    FILL --> SCENE
    L --> SCENE
    CUR --> SCENE
    BG --> SCENE
    SCENE --> WIN["Window render"]
    UI["2 static Text labels"] --> SCENE
```

### Pipelines (all verified in `main.py`)

- **Video input:** `cv2.VideoCapture(0)`, requested 1280×720 (`:11-13`); actual resolution is whatever the driver returns, and the window is sized to it (`:19-21`).
- **Frame processing:** mirror (`:62`), colour convert (`:64`), PIL wrap (`:65`), Texture (`:66`).
- **CV pipeline:** MediaPipe Tasks HandLandmarker, `IMAGE` mode, `num_hands=2`, default confidence thresholds (never configured).
- **Gesture pipeline:** only two "gestures": thumb–index pinch on the right hand and on the left hand. Finger states (extended/curled) are never computed.
- **Rendering:** Ursina quad textured with the camera frame, cursor entity, voxel entities, 2 text labels.
- **Dependencies between components:** tightly coupled; no interfaces. Camera size drives window size; window aspect drives plane geometry; `cam_dist` constant couples the background plane and the cursor mapping.

### Architectural problems (verified by reading)

1. **No separation of concerns** — a single function mixes I/O, ML inference, gesture math, game state and scene mutation.
2. **Import-time side effects** — camera, window and model are created at import (`:11-33`); untestable and unrunnable headless.
3. **Geometry inconsistency `[V]` (arithmetic) / visual effect `[A]`:** `plane_w/plane_h` are computed for depth `cam_dist = 20` (`:56-57`), but the cursor is placed at local depth `z = 15` (`:85`). The camera frustum at depth 15 is 0.75× the size of that at depth 20, so a fingertip at normalised coordinate `x` maps to an on-screen position scaled by about 1/0.75 ≈ 1.33× from the true fingertip position (cursor appears to land farther from screen centre than the finger). The 3D cursor therefore does not sit on the fingertip image. Not confirmed on a live run.
4. **World-vs-local space mixing:** `last_placed_pos` stores `cursor.position` (camera-local), compared against current camera-local position (`:91, 95`) — consistent as long as the camera never moves, so OK, but fragile.

---

## 5. Computer Vision Audit

| Area | Finding |
|---|---|
| OpenCV | Used only for capture, flip, colour conversion (`:11-13, 62-64`). No exposure/focus/FPS control, no backend selection (CAP_DSHOW/V4L2/AVFOUNDATION), no `cap.release()`. |
| MediaPipe | Tasks API `HandLandmarker`, float16 model. Confidence thresholds (`min_hand_detection_confidence`, presence, tracking) left at defaults `[V]` (not set). |
| Running mode | **`IMAGE`** (`:30`). In this mode MediaPipe treats every frame independently: the palm detector runs on each frame and there is no inter-frame tracking. `VIDEO` (with timestamps) or `LIVE_STREAM` would enable tracking and are more stable/faster `[A: per MediaPipe docs]`. |
| Landmarks | Only indices 4 (thumb tip) and 8 (index tip) are used (`:76-77`). The other 19 landmarks and the z coordinate are ignored. |
| Finger state | Not implemented. |
| Multi-hand | `num_hands=2`; hands handled by `handedness` label. Nothing prevents two hands carrying the **same** label (MediaPipe can mislabel); then both loops control the same cursor/rotation and the last one wins `[V logic]`. |
| Handedness correctness | Frame is mirrored *before* inference (`:62`), which is the convention MediaPipe expects for selfie input, so "Right" should be the user's right hand `[A]`. If a user's camera is already mirrored by the driver this inverts `[A]`. |
| Pinch metric | Euclidean distance in **normalised image coordinates** with a fixed 0.05 threshold (`:79, 87`). Problems: (a) x and y are normalised by different pixel extents (1280 vs 720), so the metric is anisotropic (≈1.78× weaker vertically); (b) it is not scaled by hand size, so the pinch is far easier to trigger when the hand is farther from the camera; (c) z/depth is ignored, so the fingers can overlap in projection without touching (false positive); (d) no hysteresis — one threshold for enter and exit. |
| Smoothing | Only the cursor has a `lerp` (`:85`). The pinch decision itself is raw per-frame; there is no debounce, minimum duration, or landmark filter (e.g. One-Euro). |
| Tracking loss | If no hand is detected the block is skipped (`:71`); cursor stays where it was; **`is_drawing` stays True and `current_stroke` is not finalised** until a right hand is seen again unpinched `[V]`. Hand leaves frame mid-stroke → stroke "hangs". Re-entering with a pinched hand continues the stroke without a visual break. Left-hand rotation just stops. |
| Latency/FPS | `[NM]` Not measured. Theoretically: capture (blocking) + RGB conversion + PIL + texture upload + inference are serialised on the main thread, so per-frame time is the sum of all of them, and render FPS equals camera/inference FPS. |
| Accuracy | `[NM]` Not measured; no dataset, no logging. |

**Impact summary:** the pipeline will "work" under ideal lighting and distance, but be sensitive to hand scale, jitter, occlusion and mislabeled handedness; flicker around the pinch threshold fragments strokes and creates stray voxels.

---

## 6. Gesture Recognition Audit

| Gesture | Hand | Condition (`main.py`) | Action |
|---|---|---|---|
| Cursor move | Right (always) | index tip (`landmarks[8]`) | `cursor.position` lerps to `(x, y, 15)` (`:81-85`) |
| Pinch-draw | Right | thumb–index dist < 0.05 (`:87`) | spawn wireframe cube if > 0.8 from last (`:91-95`) |
| Release-fill | Right | dist ≥ 0.05 and `is_drawing` (`:96-103`) | convert stroke cubes to solid `'cube'` model |
| Rotate | Left | pinch | set `draw_anchor.rotation_x/y` proportionally to **absolute** index position (`:105-110`) |

Weaknesses:

- **Only one gesture type** (pinch); no classifier, no state machine, no gesture vocabulary.
- **Absolute rotation mapping** (`rot = (x-0.5)*180`): the object snaps to the pinch location the moment a pinch starts (lerp rate 5 softens but still jumps), and a pinch near frame edge ≈ ±90°. A relative/delta mapping is the usual solution.
- **No Z/depth control** — all voxels are placed at one depth (`z=15` in camera space), so the "3D" drawing is effectively 2D until the left hand rotates it.
- **Draw while rotating:** both hands run concurrently; nothing arbitrates (e.g. cursor continues to draw while the object rotates).
- **No hysteresis/debounce** → pinch flicker around 0.05 ends strokes early (the "fill" triggers mid-line) and starts new ones.
- **No undo, clear, erase, colour or mode switching.** No gesture exists for any of these.
- **"Release to Fill" is cosmetic** (swap `model='wireframe_cube'` → `'cube'`); it does not fill the area enclosed by the stroke, despite the on-screen text.
- **Not voxels:** positions are free-floating (`new_voxel.world_position = cursor.world_position`, `:93`), not snapped to a grid, so cubes overlap/gap at arbitrary offsets. Spacing 0.8 vs. cube scale 0.8 means a straight stroke tiles only if movement is axis-aligned and continuous.
- **Tracking-loss bug** (see §5): `is_drawing` stuck True.
- **False positives:** any right-handed pinch in view draws; no "activation" gesture or dwell.

---

## 7. UI/UX Audit

What exists `[V]`: a full-window camera background, a cyan wireframe cursor that brightens on pinch (alpha 100→255), and two `Text` labels at fixed positions (`:50-51`): "AR Mode Active" and a two-line instruction string.

Findings:

- **Status/feedback:** "AR Mode Active" is permanent and static — it conveys nothing about state. No FPS, hand-detected indicator, pinch indicator for the left hand, stroke count, or tracking-lost warning. Cursor brightness is the sole feedback.
- **Misleading copy:** "Release to Fill" implies filling a region; implementation only changes cube style.
- **Cursor visibility:** thin wireframe cursor with alpha 100 when idle is hard to see on bright/busy video `[A]`; no hand skeleton overlay is drawn, so users cannot see what the system thinks they are doing.
- **No error messages** at all: missing camera hangs silently; model download failure raises a traceback in the console.
- **Controls:** no buttons, no keyboard fallbacks (reset, quit, undo, save), no on-screen tool for clearing the scene. Only the OS window close.
- **Layout/responsiveness:** window size = camera frame size (`:21`) and cannot adapt to monitor sizes (a 1280×720 or larger camera frame can overflow small screens); text positions are Ursina UI units, so they scale with the window, but nothing is tested at other sizes `[A]`. Background plane is re-scaled each frame to follow aspect ratio (`:56-58`) but the video is stretched (not letterboxed) if the window aspect ≠ camera aspect `[A]`.
- **Accessibility:** none — no colour-blind-safe palette (cyan on arbitrary video), no contrast guarantee for white text on video, no alternative to hand input, no left-handed mode (right=draw, left=rotate is hard-wired), no font scaling.
- **Visual consistency:** one colour (cyan) and default fonts — consistent but minimal; unfinished feel overall (no title/onboarding/calibration, no help overlay, no visual depth cues like shadows, grid or axes — so the user cannot judge cube depth).
- **Gesture UX:** no calibration or "ready" state, no haptic/audio cue, no visible pinch threshold, no way to know the distance range that works.

---

## 8. Video Processing Audit

| Capability | Status | Evidence / required work |
|---|---|---|
| Webcam input | **Supported (index 0 only)** | `main.py:11`. No device selection, no resolution/FPS verification, no reconnect. |
| Local video file input | **Not supported** | Source is hard-coded to `0`. `cv2.VideoCapture(path)` can open files, so this is a small change, **but** current code has issues that make it incorrect for files: reads as fast as possible with no timing (plays at the decode speed rather than the video's FPS), no end-of-stream handling (`if not success: return`, `:61`, silently freezes at the last frame), and the startup `while not success` loop (`:15-17`) would spin forever on a bad path. |
| Frame extraction / frame-by-frame | Not supported | No frame-step, seek, pause or export. |
| Video playback | Not supported | No timeline, controls, or FPS pacing. |
| Real-time gesture recognition from recorded video | Not supported | IMAGE mode needs no timestamps, but proper video analysis needs `VIDEO` mode with monotonic timestamps from `CAP_PROP_POS_MSEC` or frame index/FPS. |
| External video URL processing | **Not supported.** No URL parsing, downloader, or network code exists beyond the one model download. | `cv2.VideoCapture("http…")` works only for direct media streams and only when OpenCV's FFmpeg backend was built with network support `[A]`; page URLs (YouTube/TikTok) are *not* media streams. |
| TikTok URLs specifically | **Not supported; not implied by any installed library** (the project has no manifest; no `yt-dlp`/`youtube-dl`). | Would need a downloader such as yt-dlp (third-party, fragile, platform ToS considerations; anti-bot and geo/auth issues), a temp-file cache, URL validation and a sandboxed download step. |

**Conclusion:** the architecture is camera-centric and unsupportive of video sources as-is. Supporting files needs an input abstraction (see §14), not just a CLI flag, because pacing, end-of-stream, timestamps, and the mirror assumption (selfie flip) differ between sources.

---

## 9. Code Quality & Security

**Organisation & naming**
- Monolithic script; no functions other than `update()`; no classes, types or docstrings.
- Names are generally clear (`PINCH_THRESHOLD`, `draw_anchor`) but a single constant is named; other magic numbers are inline: `1280/720`, `40`, `20`, `15`, `0.8`, `0.05`, `15`, `5`, `180`.
- `from ursina import *` pollutes the namespace (shadows `time`, `color`, `distance`, `lerp`, `Vec3`, etc.) and hides where names originate. `math` and `os` imports follow the star import, so a future Ursina export named `math`/`os` would be overridden silently `[A]`.
- Missing trailing newline at EOF `[V: file ends without newline per `cat` output]` — trivial.

**Error handling**
- No try/except anywhere. Failure modes: camera absent (infinite loop at `:15-17`), camera busy, model download error (no timeout/retry/message), `landmarker.detect` exception on bad frame, texture creation failure.
- `if not success: return` silently masks capture failures with no log or user notice.

**Resource management**
- `cap.release()` and `landmarker.close()` are never called `[V]`.
- **Texture churn:** `Texture(img)` constructed every frame (`:66`); Ursina/Panda3D textures wrap GPU resources, and the previous one is only dropped when Python GC releases it `[A]`. Potentially visible memory growth/GC hitches `[NM]`. A persistent texture updated in place would avoid this.
- **Entity growth:** every voxel is a permanent `Entity`, never destroyed (`:92`); there is no cap or clear. Long sessions at ≈1 voxel per 0.8 units of movement can accumulate thousands of entities `[A]`, each with its own draw call unless Ursina batches them (it doesn't by default) `[A]`.
- Stroke list is reset to a new list on release — fine; voxels persist in the scene graph.

**Threading/concurrency**
- Single-threaded. Capture, inference and render share the main thread, so any I/O stall freezes the UI. No locks needed today; introducing capture/inference threads will require frame queues and thread-safe scene updates.

**Hardcoded values:** see Organisation; additionally the model URL (`:26`), window title and text positions.

**Dependency management:** no `requirements.txt`/`pyproject.toml`, no version pins, no Python version, no lock file `[V]`. The project cannot be reproduced from the repo alone (this sandbox confirms `cv2`, `mediapipe`, `ursina` are missing).

**Input validation:** none (no external input exists apart from the camera frames).

**Security**
- **Model download (`:24-26`)**: `urllib.request.urlretrieve` from a fixed HTTPS URL; no timeout, no checksum/signature verification, written to CWD (`model_path` is relative). Risk is low since the URL is a fixed Google bucket and the file is already committed (hash identical to upstream `[V]`), but an integrity check should exist. Relative path → behaviour depends on the working directory; if run elsewhere it silently downloads a second copy.
- **Binary in git:** 7.8 MB model committed; fine for now but bloats history; no `.gitattributes`/LFS.
- **Privacy:** the app opens the webcam immediately at import with no consent prompt/indicator beyond the OS; frames are not stored or sent anywhere `[V]` (no network code besides the model fetch).
- **No secrets, no `eval`/`exec`, no subprocess, no file writes** other than the model download `[V]`.
- **Future risk:** URL/video import (if added) introduces SSRF, arbitrary-file, and malformed-media parsing risks; plan validation up front.

**Maintainability:** poor for growth (all state global, no tests), good for a 100-line demo.

---

## 10. Testing & Reliability

- **Existing tests:** none. No `tests/`, no pytest config, no CI `[V]` (`git ls-files` shows two files). Test coverage: **0 %**.
- **What I ran:** `ast.parse(main.py)` — syntax is valid `[V]`. The application itself could not be executed (missing dependencies and camera, see Audit limits). pytest is present in the sandbox but there is nothing to run.
- **Potential runtime errors** (static analysis `[A]` unless stated):
  1. **No camera → infinite loop** (`:15-17`) `[V]`.
  2. Window sized to camera frame; if the camera returns another size than 1280×720 the layout still follows it, but very large frames may exceed the screen.
  3. `lerp(cursor.position, (target_x, target_y, 15), …)` passes a tuple as the target; Ursina's `lerp` is designed for numbers/Vec3, and whether a Vec3-to-tuple lerp works depends on the Ursina version `[A, unverified]`. This is the highest-priority line to confirm on a real run.
  4. `time.dt` relies on Ursina exporting a `time` object with `dt` via the star import `[A]`.
  5. `results.handedness[i][0].category_name` — fine for MediaPipe Tasks output.
  6. Stuck `is_drawing` on tracking loss (§5) `[V logic]`.
  7. `Texture(img)` every frame — possible slowdowns/leak.
- **Reproducibility:** poor — no pinned dependencies, no Python version, no instructions; the code uses Ursina's `from ursina import *` API and MediaPipe Tasks API, both of which have changed across versions.
- **Missing tests (recommended):** pure-function tests for pinch detection (with hysteresis), coordinate mapping, stroke state machine, and tracking-loss handling; an input-source abstraction with a fake source; golden-landmark tests using recorded landmark JSON (no camera needed); a smoke test that constructs the pipeline with a mock detector.

---

## 11. Performance Audit

**Measured:** nothing. No profiling, FPS counter, latency probe or memory sampling exists in the repo, and the app could not be run in this sandbox (sandbox: 4 CPUs, ≈16 GB RAM, no GPU/camera/display). **No benchmark numbers are claimed.**

**Theoretical observations (from code, `[A]`/`[NM]`):**

| Area | Observation |
|---|---|
| Frame loop | Per frame, in order and on one thread: `cap.read()` (blocks to camera cadence), `cv2.flip`, `cvtColor`, `Image.fromarray` (copy), `Texture(img)` (allocation + upload at up to 1280×720×3 B ≈ 2.8 MB), `mp.Image` (wraps the array), `landmarker.detect` (CPU inference by default; no delegate chosen). |
| Inference mode | IMAGE mode re-runs palm detection every frame, which is the more expensive path versus tracked VIDEO/LIVE_STREAM modes. |
| Resolution | 1280×720 is requested for both display and inference; MediaPipe resizes internally, so the larger resolution mostly adds copy/colour-convert cost. |
| Memory | Per-frame `Texture` and PIL image allocations (garbage churn); unbounded voxel entities. |
| Rendering | Each voxel is a separate Entity/draw call; many solid cubes plus the video quad should be fine for hundreds, degrading for thousands `[A]`. |
| GPU | Only Panda3D rendering; MediaPipe is not configured for GPU delegate. |
| Per-frame constant work | Plane size recomputed and `video_bg.scale` reassigned every frame (`:56-58`), negligible but unneeded. |

**Optimisation opportunities (not implemented):** reuse one texture and update its pixel buffer; run capture/inference on a worker thread with a latest-frame slot; use `VIDEO`/`LIVE_STREAM`; downscale frames for inference; add an FPS/latency overlay; instance or merge voxel meshes; cap voxel count.

---

## 12. Critical Issues & Technical Debt (prioritised)

### CRITICAL

| # | File / function | Problem | Why it matters | Recommended fix |
|---|---|---|---|---|
| C1 | `main.py:11-17` (module level) | `while not success: success, test_frame = cap.read()` with no sleep, timeout or `isOpened()` check. | No/blocked camera ⇒ app hangs at 100 % CPU with no message; unusable and unattended hang risk. | Check `cap.isOpened()`, bounded retries with a timeout, clear error message and exit code. |
| C2 | Entire repo | No dependency manifest, no Python/library versions, no README. | Cannot be reproduced; APIs of Ursina/MediaPipe differ across versions (e.g. `lerp` on tuples, `time.dt`). Verified: the sandbox cannot even import the three core libs. | Add `pyproject.toml`/`requirements.txt` with pinned versions and run instructions. |

### HIGH

| # | File / function | Problem | Why | Fix |
|---|---|---|---|---|
| H1 | `update()` `:60-69` | Capture + inference + texture upload run synchronously on the render thread. | Frame rate bound by the sum of all stages; UI stalls on camera hiccups. | Worker thread(s) with a latest-frame buffer; render at display rate. |
| H2 | `:66` `Texture(img)` | New texture every frame. | GPU/memory churn, GC pauses, possible leak. | Create one texture and update its pixels. |
| H3 | `:28-33` | `RunningMode.IMAGE`, default confidences, no smoothing. | Jitter, flicker, repeated palm detection cost. | `VIDEO`/`LIVE_STREAM` mode with timestamps; tune confidences; add landmark filtering. |
| H4 | `:79, 87` | Pinch metric is raw, anisotropic, scale-dependent, no hysteresis. | False positives/negatives; stroke fragmentation. | Normalise by hand size (e.g. wrist–middle MCP), use aspect-correct/3D distance, add enter/exit thresholds + debounce. |
| H5 | `:99-103, 71` | Tracking loss mid-stroke leaves `is_drawing=True` and stroke unfinished. | Stuck state, broken stroke continuity. | Explicit state machine with a lost-hand timeout that ends the stroke. |
| H6 | `:37-39, 56-57, 85` | Video plane at z=20 but cursor mapped at z=15 with plane size from z=20. | Cursor misaligned with the fingertip (≈1.33× offset from centre). | Compute the extents at the same depth used for the cursor (or place both at the same depth). |
| H7 | `:92` | Entities never destroyed; no clear/undo/limit. | Unbounded growth in a long session. | Voxel container with cap, clear/undo, pooled/instanced rendering. |
| H8 | Source handling | Only `VideoCapture(0)`. | The requested video-file/URL scenarios are impossible without refactor. | Introduce a `FrameSource` abstraction (see §14). |

### MEDIUM

| # | File / function | Problem | Fix |
|---|---|---|---|
| M1 | `:105-110` | Absolute left-hand rotation snaps to pinch position. | Delta-based rotation with a pinch-start anchor. |
| M2 | `:93` | Free-floating cubes, not voxels; "fill" is cosmetic. | Grid snapping, real fill/extrude, or rename the feature/text. |
| M3 | `:81` | Two same-label hands both control the cursor; no arbitration. | Track by hand identity/position; ignore duplicates. |
| M4 | `:21` | Window size tied to camera frame size. | Fixed/resizable window with letterboxed video. |
| M5 | `:24-26` | Model download: relative path, no timeout, no checksum. | Resolve path from `__file__`, verify SHA-256, handle errors. |
| M6 | Module level | Import-time side effects; no `__main__` guard. | Wrap in `main()`; construct objects in functions. |
| M7 | Whole file | `from ursina import *`. | Explicit imports. |
| M8 | Repo | No tests / CI / `.gitignore`. | Add per §10. |
| M9 | UI `:50-51` | Static copy, misleading "Release to Fill", no status feedback. | Dynamic HUD (hand detected, pinch state, FPS, errors). |

### LOW

| # | Item |
|---|---|
| L1 | Missing newline at EOF; no docstrings/type hints. |
| L2 | Plane scale recomputed every frame (`:56-58`). |
| L3 | No `cap.release()` / `landmarker.close()` on exit. |
| L4 | 7.8 MB binary tracked in git without LFS; auto-download branch redundant. |
| L5 | Hard-wired right-draw/left-rotate; no left-handed mode. |
| L6 | No licence file. |

---

## 13. Recommended Improvements (do these before adding features)

**Must-fix first (foundation):** C1, C2, H6 (correctness of the core interaction), H5 (stuck state), H2/H1 (frame loop), H3/H4 (stability), then H7 and H8.

Order of operations:
1. Add reproducibility: manifest, pinned versions, README, `.gitignore`, `main()` guard.
2. Split into modules (input, vision, gestures, scene, UI) with pure, unit-testable gesture logic.
3. Fix geometry (H6) and state handling (H5), then add smoothing + hysteresis (H3/H4) behind a config object.
4. Move capture/inference off the render thread; reuse textures.
5. Add tests using recorded landmark fixtures and a fake frame source.
6. Only then add features (video files, new gestures, voxel grid, undo/save).

---

## 14. Proposed Future Architecture

```mermaid
flowchart LR
    subgraph Input
      S1["WebcamSource"] --> FS
      S2["FileSource (paced, EOS)"] --> FS
      S3["URL/Download adapter → cached local file"] --> S2
      FS["FrameSource interface\n(frame, timestamp_ms)"]
    end
    FS --> Q["latest-frame queue (thread)"]
    Q --> V["HandTracker\n(MediaPipe VIDEO/LIVE_STREAM,\nsmoothing filter)"]
    V --> F["Features\n(finger states, pinch w/ hysteresis,\nhand-scale-normalised)"]
    F --> GSM["Gesture state machine\n(idle / draw / rotate / erase…)"]
    GSM --> CMD["Action commands\n(add, undo, rotate, clear)"]
    CMD --> W["VoxelWorld\n(grid, history, serialisation)"]
    W --> R["Renderer (Ursina/Panda3D)\ninstanced meshes"]
    FS --> R
    GSM --> HUD["HUD / status / errors"]
    CFG["Config (file/CLI)"] -.-> V & F & GSM & R
```

Principles: one reader thread per source with latest-frame semantics; timestamps carried with every frame; pure gesture logic with no engine imports; commands to a world model (enables undo/save/replay); a fake source and recorded landmarks for tests.

### Feasibility of future ideas

| Idea | Verdict |
|---|---|
| Better gesture recognition (finger states, hysteresis, per-user calibration) | **Realistic** — all available from the 21 landmarks already produced. |
| More natural interactions (relative rotation, two-hand scale/grab, depth via hand size/z) | **Realistic** after the foundation fixes; depth from monocular landmarks is approximate. |
| Advanced combinations/sequences | **Realistic** once a state machine and command layer exist. |
| Local video processing | **Realistic** (moderate): needs `FrameSource` + timestamped `VIDEO` mode + pacing + EOS. |
| TikTok URL import | **Feasible but not trivial and fragile**: needs a downloader (e.g. yt-dlp), temp-file handling, validation, and has ToS/legal/stability concerns. Treat as an optional, isolated module; prefer "import a local file" first. |
| Video-based gesture recognition (offline) | **Realistic** by running the hand tracker over files and classifying landmark sequences. |
| AI action recognition (dynamic gestures/actions) | **Major change** — requires a sequence model (landmark LSTM/transformer or video model), training data and evaluation. |
| Improved 3D voxel interactions | **Realistic** (grid snapping, undo, save/export, erase) but **needs a world model first**; true depth-aware placement is a larger change. |
| Better UI/UX | **Realistic** and high impact (HUD, hand skeleton overlay, calibration, help). |
| Performance optimisation | **Realistic** (threading, texture reuse, mode change, instancing). |

**Major architectural change required:** AI sequence recognition, true 3D hand-to-world mapping (depth), multi-user/persistent scenes, and anything network-dependent (URL import).

---

## 15. Overall Project Assessment

- **Strength:** concise, readable prototype; sensible choice of MediaPipe Tasks + a 3D engine; committed model is authentic (hash-verified).
- **Weakness:** everything else — no structure, tests, config, docs, error handling, or reproducibility; core interaction has a likely geometric misalignment and unstable gesture detection; video-file/URL features do not exist.
- **Maturity:** prototype (~1 of 5). **Risk to build upon as-is:** high.
- **Confidence:** structural and logical findings are verified from source. Behavioural/performance claims are explicitly marked and unmeasured; run the app on a machine with a camera and the pinned dependencies to confirm items marked `[A]`/`[NM]`, especially the `lerp`-with-tuple call (`:85`), the cursor/fingertip offset (H6), and memory behaviour over a long session.

### Concise summary

The project is a **111-line single-file webcam demo** that lets you sketch cubes with a right-hand pinch and rotate with a left-hand pinch. It likely runs on a correctly set-up machine, but it is a proof of concept: no tests, no manifest, no error handling, no video input beyond camera 0, and unstable/unfiltered gesture detection.

**Five most important improvements:**
1. **Make it reproducible and safe to start** — pinned dependency manifest, README, camera-open validation (fix the infinite loop), `main()` guard.
2. **Restructure into modules** with a `FrameSource` abstraction (webcam/file/URL-later) and pure, testable gesture logic.
3. **Stabilise gesture detection** — VIDEO/LIVE_STREAM mode, landmark smoothing, hand-size-normalised pinch with hysteresis, and a proper stroke state machine that survives tracking loss.
4. **Fix the frame loop and rendering** — off-thread capture/inference, a single reusable video texture, bounded/instanced voxels, and correct cursor-depth geometry (H6).
5. **Add tests and a HUD** — landmark-fixture unit tests plus visible status/error feedback, then build features (grid voxels, undo/save, video files) on that base.
