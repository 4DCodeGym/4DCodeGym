"""Export 4DCodeGym tasks into Harbor (schema_version = "1.4") task directories."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

from codegym.paths import HARNESS_DIR, TASKS_DIR


def _load_taxonomy() -> list[dict]:
    return json.loads((TASKS_DIR / "taxonomy.json").read_text(encoding="utf-8"))


def _render_task_toml(
    scene: dict,
    condition: str,
    timeout_sec: int,
    memory_mb: int,
    cpus: int,
    storage_mb: int,
) -> str:
    sid = int(scene["scene_id"])
    mod = scene["modality"].lower()
    task_id = f"s{sid:02d}-{mod}-{condition}"
    c = scene["complexity"]
    tags = [mod, condition, scene["track"], scene["domain"].lower().replace(" ", "_")]
    tags_toml = ", ".join(f'"{t}"' for t in tags)
    lines = [
        'version = "1.0"',
        'schema_version = "1.4"',
        "",
        "[metadata]",
        f'task_id = "{task_id}"',
        f"scene_id = {sid}",
        f'slug = "{scene["slug"]}"',
        f'title = "{scene["title"]}"',
        f'modality = "{scene["modality"]}"',
        f'condition = "{condition}"',
        f'track = "{scene["track"]}"',
        f'domain = "{scene["domain"]}"',
        f'action_class = "{scene["action_class"]}"',
        f'frames = {int(scene["frames"])}',
        f'fps = {int(scene["fps"])}',
        f'duration_s = {float(scene["duration_s"])}',
        f'shots = {int(scene["shots"])}',
        f'complexity = "E{c["event"]}C{c["camera"]}S{c["shots"]}"',
        f"tags = [{tags_toml}]",
        "",
        "[verifier]",
        "timeout_sec = 1800.0",
        "",
        "[agent]",
        f"timeout_sec = {float(timeout_sec)}",
        "",
        "[environment]",
        "build_timeout_sec = 900.0",
        f"cpus = {int(cpus)}",
        f"memory_mb = {int(memory_mb)}",
        f"storage_mb = {int(storage_mb)}",
        "allow_internet = false",
        "",
    ]
    return "\n".join(lines)


def _render_test_sh(scene: dict, condition: str) -> str:
    sid = int(scene["scene_id"])
    slug = scene["slug"]
    track = scene["track"]
    if track == "prop_dynamics":
        score_cmd = (
            'REF_VIDEO="/task/reference.mp4"\n'
            f'if [ ! -f "$REF_VIDEO" ]; then REF_VIDEO="$CODEGYM_DATASET/tasks/{slug}/media/reference.mp4"; fi\n'
            "REF_ARG=()\n"
            'if [ -f "$REF_VIDEO" ]; then REF_ARG=(--ref-video "$REF_VIDEO"); fi\n'
            f'python3 "$CODEGYM_ROOT/codegym.py" score-physics '
            f"--scene {sid} --condition v2v-{condition} --no-3d "
            '--blend /workspace/submission.blend --video /workspace/answer.mp4 "${REF_ARG[@]}" '
            "--out /logs/verifier/result.json"
        )
        extract_expr = 'float(d.get("score_100", 0.0)) / 100.0'
    else:
        score_cmd = (
            "DINO_ARGS=()\n"
            'if [ "${CODEGYM_SKIP_DINO:-0}" = "1" ] || ! python3 -c "import torch, transformers" >/dev/null 2>&1; then\n'
            '  echo "[harbor] torch/transformers unavailable or CODEGYM_SKIP_DINO=1; running kinematics-only (--skip-dino)" >&2\n'
            '  DINO_ARGS=(--skip-dino)\n'
            "fi\n"
            f'python3 "$CODEGYM_ROOT/codegym.py" score-motion '
            f"--scene {sid} --condition {condition} "
            '--dataset-dir "$CODEGYM_DATASET" '
            '--blend /workspace/submission.blend --video /workspace/answer.mp4 "${DINO_ARGS[@]}" '
            "--out /logs/verifier/result.json"
        )
        extract_expr = 'float(d.get("score_4d", 0.0)) / 100.0'

    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "mkdir -p /logs/verifier\n"
        'CODEGYM_ROOT="${CODEGYM_ROOT:-/opt/4dcodegym}"\n'
        'CODEGYM_DATASET="${CODEGYM_DATASET:-/opt/4dcodegym-dataset}"\n\n'
        "if [ ! -f /workspace/submission.blend ] || [ ! -f /workspace/answer.mp4 ]; then\n"
        '  echo "0.0" > /logs/verifier/reward.txt\n'
        '  echo \'{"error": "missing submission.blend or answer.mp4"}\' > /logs/verifier/result.json\n'
        "  exit 0\n"
        "fi\n\n"
        'if ! python3 "$CODEGYM_ROOT/codegym.py" check-submission \\\n'
        f"  --scene {sid} --blend /workspace/submission.blend --video /workspace/answer.mp4 > /logs/verifier/check.json 2>&1; then\n"
        '  echo "0.0" > /logs/verifier/reward.txt\n'
        '  echo \'{"error": "check-submission failed; see check.json"}\' > /logs/verifier/result.json\n'
        "  exit 0\n"
        "fi\n\n"
        f"{score_cmd}\n\n"
        "python3 - << 'PY'\n"
        "import json\n"
        "from pathlib import Path\n"
        'd = json.loads(Path("/logs/verifier/result.json").read_text(encoding="utf-8"))\n'
        f"reward = max(0.0, min(1.0, {extract_expr}))\n"
        'Path("/logs/verifier/reward.txt").write_text(f"{reward:.6f}\\n", encoding="utf-8")\n'
        "PY\n"
    )


def _fallback_instruction(scene: dict, condition: str) -> str:
    return (
        f"# 4DCodeGym Scene #{int(scene['scene_id']):02d}: {scene['title']} ({scene['modality']} / {condition})\n\n"
        f"{scene['brief']}\n\n"
        "## Delivery Contract\n"
        "- Save the Blender 5.2.2 scene file to `/workspace/submission.blend` (all external assets packed).\n"
        f"- Render `{int(scene['frames'])}` frames at `{int(scene['fps'])}` fps to `/workspace/answer.mp4`.\n"
        "- Fetch full prompt text, shot sheet, and reference media via `scripts/fetch_dataset.py`.\n"
    )


def export_harbor_tasks(
    out_dir: Path,
    dataset_dir: Path | None = None,
    scene_ids: Iterable[int] | None = None,
    conditions: tuple[str, ...] = ("without_assets",),
    agent_timeout_sec: int = 18000,
    cpus: int = 16,
    memory_mb: int = 65536,
    storage_mb: int = 32768,
) -> list[Path]:
    """Export selected scenes into Harbor 1.4 task directories with a top-level dataset.toml."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tax = _load_taxonomy()
    selected = set(int(x) for x in scene_ids) if scene_ids is not None else None
    dockerfile_base = (HARNESS_DIR / "Dockerfile").read_text(encoding="utf-8")
    exported: list[Path] = []
    manifest_ids: list[str] = []

    for scene in tax:
        sid = int(scene["scene_id"])
        if selected is not None and sid not in selected:
            continue
        slug = scene["slug"]
        mod = scene["modality"].lower()

        for cond in conditions:
            if cond not in scene.get("conditions", ("without_assets",)):
                continue
            task_id = f"s{sid:02d}-{mod}-{cond}"
            tdir = out_dir / task_id
            env_dir = tdir / "environment"
            (tdir / "tests").mkdir(parents=True, exist_ok=True)
            env_dir.mkdir(parents=True, exist_ok=True)

            (tdir / "task.toml").write_text(
                _render_task_toml(scene, cond, agent_timeout_sec, memory_mb, cpus, storage_mb),
                encoding="utf-8",
            )

            inst_txt = None
            has_task_files = False
            has_workspace_files = False
            if dataset_dir is not None:
                ds_scene = Path(dataset_dir) / "tasks" / slug
                cand = ds_scene / cond / "TASK.md"
                if cand.is_file():
                    inst_txt = cand.read_text(encoding="utf-8")
                task_stage = env_dir / "task_inputs"
                task_stage.mkdir(exist_ok=True)
                for fn in ("TASK.md", "task.json"):
                    src_f = ds_scene / cond / fn
                    if src_f.is_file():
                        shutil.copy2(src_f, task_stage / fn)
                        has_task_files = True
                src_blend = ds_scene / cond / "scene.blend"
                if src_blend.is_file():
                    ws_stage = env_dir / "workspace_inputs"
                    ws_stage.mkdir(exist_ok=True)
                    shutil.copy2(src_blend, ws_stage / "scene.blend")
                    has_workspace_files = True
                media_dir = ds_scene / "media"
                if media_dir.is_dir():
                    for mf in sorted(media_dir.iterdir()):
                        if mf.is_file():
                            shutil.copy2(mf, task_stage / mf.name)
                            has_task_files = True

            if inst_txt is None:
                inst_txt = _fallback_instruction(scene, cond)
            (tdir / "instruction.md").write_text(inst_txt, encoding="utf-8")

            df_content = dockerfile_base
            copy_lines = []
            if has_task_files:
                copy_lines.append("COPY --chown=0:0 --chmod=444 task_inputs/ /task/")
            if has_workspace_files:
                copy_lines.append("COPY --chown=10001:10001 workspace_inputs/ /workspace/")
            if copy_lines:
                df_content = df_content.replace(
                    "USER 10001:10001",
                    "\n".join(copy_lines) + "\n\nUSER 10001:10001",
                )
            (env_dir / "Dockerfile").write_text(df_content, encoding="utf-8")

            test_sh = tdir / "tests" / "test.sh"
            test_sh.write_text(_render_test_sh(scene, cond), encoding="utf-8")
            test_sh.chmod(0o755)

            exported.append(tdir)
            manifest_ids.append(task_id)

    ds_lines = [
        'name = "4dcodegym"',
        'version = "1.0.1"',
        'schema_version = "1.4"',
        "",
        "tasks = [",
        *[f'  "{tid}",' for tid in manifest_ids],
        "]",
        "",
    ]
    (out_dir / "dataset.toml").write_text("\n".join(ds_lines), encoding="utf-8")
    return exported
