# 4DCodeGym Agent Task Conventions & Delivery Contract

Every coding agent evaluated on 4DCodeGym receives an English task brief and runs inside an isolated sandbox with headless **Blender 5.2.2** and **FFmpeg** (wall-clock cap: 5 hours per task).

## 1. Coordinates & Scale
- **Units**: `1 Blender unit = 1 meter`. Distances, speeds, camera ranges, and character heights are measured in meters.
- **Orientation**: `+Z` is up; `+X` is East; `+Y` is North. The primary action ground plane lies at `z = 0`.
- **Character Front**: At zero rotation, characters face local `-Y`.
- **Character Scale**: Neutral-pose bounding-box height matches the task table within `±25%`.

## 2. Collection Taxonomy
Organize scene objects into explicit top-level collections so deterministic evaluators can isolate characters, props, environments, and cameras:
- `ROLE_<name>`: Character meshes and armatures.
- `PROP_<name>`: Interactive props and rigid-body mechanisms.
- `SCENE_<name>`: Environment geometry, ground surfaces, and architecture.
- `CAMERAS`: Active camera(s) and shot cut markers.

## 3. Render Specification
- **Render Engine**: `CYCLES`
- **Resolution & Samples**: Match the per-task resolution and Cycles sample count specified in `task.json` / `TASK.md` (e.g., `960x540`, `1280x720`, or `1920x1080`).
- **Frame Rate & Length**: Exact per-task FPS (`24` or `30`) and frame count specified in `task.json` / `TASK.md`.
- **Input Directory**: Task prompts (`TASK.md`, `task.json`) and reference media (`reference.mp4` / `storyboard_*.png`) are mounted read-only at `/task`.
- **Supplied Static Assets (`with_assets`)**: For `with_assets` tasks, the supplied static scene file is placed writable at `/workspace/scene.blend`.

## 4. Required Deliverables
1. `/workspace/submission.blend` — Self-contained Blender 5.2.2 file with all external textures/assets packed (`bpy.ops.file.pack_all()`).
2. `/workspace/answer.mp4` — Final H.264 MP4 rendered directly from `submission.blend`.

## 5. Integrity Rules
- Do **not** project, composite, or texture reference videos or storyboard frames onto background planes, image empties, or compositor nodes.
- All motion, camera work, lighting, and rigid-body dynamics must be realized in genuine 3D geometry and Blender animation/simulation data.
