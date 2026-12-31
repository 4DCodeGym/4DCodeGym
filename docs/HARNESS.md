# Sandbox Harness & Delivery Contract

## Isolated Container Environment
Build the pinned Blender 5.2.2 sandbox image from `harness/Dockerfile`:

```bash
docker build -t 4dcodegym-sandbox:latest -f harness/Dockerfile .
```

The container provides:
- **Blender 5.2.2** (verified by SHA-256 checksum)
- **Python 3.12**, **FFmpeg**, `g++`, `make`, `numpy`, `Pillow`, `opencv-python-headless`, `huggingface_hub`
- Non-root user `contestant` (`uid=10001`), `--network none`, configurable CPU/RAM (Harbor default `16` vCPU / `64 GB` RAM; official benchmark runs up to `64` vCPU / `128 GB` RAM via `--cpus` and `--memory-mb`), and a **5-hour** wall-clock limit per condition.

## Launching a Task Workspace
```bash
python harness/run_sandbox.py --scene 15 --condition without_assets --workdir ./runs/scene_15 --dry-run
```

## Validating a Delivery
Before scoring, run the contract and anti-cheat validator:
```bash
python codegym.py check-submission --scene 15 --blend ./runs/scene_15/workspace/submission.blend --video ./runs/scene_15/workspace/answer.mp4
```
See [`harness/TASK_CONVENTIONS.md`](../harness/TASK_CONVENTIONS.md) for full coordinate, scale, collection, and anti-cheat rules.

## Harbor Format Export

4DCodeGym supports exporting all 50 scenes into standard Harbor (`schema_version = "1.4"`) task directories (`task.toml`, `instruction.md`, `environment/Dockerfile`, `tests/test.sh` writing `/logs/verifier/reward.txt`):

```bash
python codegym.py export-harbor --out ./harbor_tasks --dataset-dir ./dataset
```

### Verifier Mounts & Offline DINOv2 Notes
- During Harbor verification, mount this repository to `/opt/4dcodegym` (or set `CODEGYM_ROOT`) and the downloaded Hugging Face dataset to `/opt/4dcodegym-dataset` (or set `CODEGYM_DATASET`).
- Because Harbor sandboxes run with `allow_internet = false`, full DINOv2 visual-gate scoring on S2V/V2V scenes requires `torch` + `transformers` (`pip install -e ".[dino]"`) and a pre-populated Hugging Face cache (`HF_HOME`). If `torch`/`transformers` are not installed (or `CODEGYM_SKIP_DINO=1`), `tests/test.sh` automatically falls back to kinematics-only (`--skip-dino`) rather than crashing.
- Any `check-submission` contract or anti-cheat violation writes `0.0` cleanly to `/logs/verifier/reward.txt`.

