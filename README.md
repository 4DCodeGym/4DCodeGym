<p align="center">
  <a href="https://www.4dcodegym.site">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.png">
      <img alt="4DCodeGym: Benchmarking Coding Agents for Cinematic Video Creation" src="docs/assets/banner-light.png" width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://www.4dcodegym.site"><img alt="Website" src="https://img.shields.io/badge/Website-3343ce?style=for-the-badge&logo=googlechrome&logoColor=white"></a>
  <a href="https://www.4dcodegym.site/blog/"><img alt="Research Blog" src="https://img.shields.io/badge/Research%20Blog-111827?style=for-the-badge&logo=bookstack&logoColor=white"></a>
  <a href="https://www.4dcodegym.site/#leaderboard"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-0d9488?style=for-the-badge"></a>
  <a href="https://huggingface.co/datasets/4DCodeGym/4DCodeGym-Dataset"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Dataset-f59e0b?style=for-the-badge"></a>
  <a href="https://www.4dcodegym.site/media/4dcodegym-promo.mp4"><img alt="Promo Video" src="https://img.shields.io/badge/Promo%20Video-dc2626?style=for-the-badge&logo=youtube&logoColor=white"></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code License" src="https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg"></a>
  <a href="#dataset--open-source-scope"><img alt="Data License" src="https://img.shields.io/badge/Dataset-CC--BY--4.0%20%2F%20Eval--Only-blue.svg"></a>
  <a href="docs/EVALUATION.md"><img alt="Blender" src="https://img.shields.io/badge/Blender-5.2.2-EA7600.svg?logo=blender&logoColor=white"></a>
  <a href="docs/HARNESS.md"><img alt="Harbor" src="https://img.shields.io/badge/Harbor-Schema%201.4-6366f1.svg"></a>
  <a href="#citation"><img alt="Paper" src="https://img.shields.io/badge/Paper-Coming%20Soon-b91c1c.svg?logo=arxiv&logoColor=white"></a>
</p>

<p align="center">
  <b>4DCodeGym</b> benchmarks coding agents on <b>Executable Cinematic Video Creation</b>: writing self-contained 3D Blender programs (<code>submission.blend</code> + <code>answer.mp4</code>) from text prompts (<b>T2V</b>), storyboards (<b>S2V</b>), or reference videos (<b>V2V</b>), graded by deterministic Blender engineering checks and decoupled 3D asset rubrics.
</p>

https://github.com/user-attachments/assets/6a99868d-2bf3-4bf9-95fb-c22f01ef7c5b

---

## News

- **[2026-12-31 · v1.0.1]** **Evaluator & CLI Bug-Fix Update**: Fixed Python 3.10/3.11 compatibility in `score-physics`, upgraded 3D engineering probes (dual-pose rig actuation/reset & frustum relief) and 4D motion physics checks, added Prop Dynamics `without_assets` 3D blending, upgraded two-stage VLM review with V2V reference frames, hardened Harbor sandbox export, and added `scene_07`/`scene_16` role collection alias resolution. **If you cloned earlier, please run `git pull` (or re-clone) to get the latest fixes.**
- **[2026-12]** Launched the **[4DCodeGym Website](https://www.4dcodegym.site)**, interactive 12-model video arena, and **[technical blog](https://www.4dcodegym.site/blog/)**.
- **[2026-12]** Released the full open-source evaluation suite: C++17 geometry & frustum analyzers, headless Blender 5.2.2 probes, Docker sandbox, Harbor 1.4 exporter, and all 50 scenes + white-box rubrics on **[Hugging Face](https://huggingface.co/datasets/4DCodeGym/4DCodeGym-Dataset)**.
- **[Upcoming]** Technical report (arXiv) and open community submission tracks for new high-difficulty 4D scenes & frontier agents.

---

## Visual Showcase

Every submission is a real, editable Blender `.blend` scene plus rendered `.mp4` video generated purely through code. Below are climax excerpts from top-scoring frontier runs across all three input modalities and domains—click any scene title to inspect all 12 models, frame-level curves, and full rubrics on the website.

<table width="100%">
  <tr>
    <td width="33.3%" align="center">
      <b>T2V</b> · <a href="https://www.4dcodegym.site/#cases/27">Fetch the Branch</a><br>
      <sub>Claude Opus 5.6</sub>
      <br><br>
      <img src="docs/assets/showcase-t2v-fetch.webp" alt="T2V Fetch the Branch by Claude Opus 5.6" width="100%">
    </td>
    <td width="33.3%" align="center">
      <b>S2V</b> · <a href="https://www.4dcodegym.site/#cases/1">Cliffside Chase &amp; Ascent</a><br>
      <sub>Claude Opus 5.6</sub>
      <br><br>
      <img src="docs/assets/showcase-s2v-cliff.webp" alt="S2V Cliffside Chase and Ascent by Claude Opus 5.6" width="100%">
    </td>
    <td width="33.3%" align="center">
      <b>V2V</b> · <a href="https://www.4dcodegym.site/#cases/38">Colossus Awakening</a><br>
      <sub>GPT-6.3 Astra</sub>
      <br><br>
      <img src="docs/assets/showcase-v2v-colossus.webp" alt="V2V Colossus Awakening by GPT-6.3 Astra" width="100%">
    </td>
  </tr>
  <tr>
    <td width="33.3%" align="center">
      <b>Combat</b> · <a href="https://www.4dcodegym.site/#cases/13">Boxing &amp; Dodge</a><br>
      <sub>Claude Opus 5.6</sub>
      <br><br>
      <img src="docs/assets/showcase-combat-boxing.webp" alt="Multi-character Boxing and Dodge by Claude Opus 5.6" width="100%">
    </td>
    <td width="33.3%" align="center">
      <b>Wildlife</b> · <a href="https://www.4dcodegym.site/#cases/23">Dive &amp; Wingbeat</a><br>
      <sub>GPT-6.3 Astra</sub>
      <br><br>
      <img src="docs/assets/showcase-flight-wingbeat.webp" alt="Aerial Dive and Wingbeat Escape by GPT-6.3 Astra" width="100%">
    </td>
    <td width="33.3%" align="center">
      <b>Physics</b> · <a href="https://www.4dcodegym.site/#cases/50">Chain Reaction</a><br>
      <sub>GPT-6.3 Astra</sub>
      <br><br>
      <img src="docs/assets/showcase-physics-chain.webp" alt="Rigid-body Multi-Stage Chain Reaction by GPT-6.3 Astra" width="100%">
    </td>
  </tr>
</table>

---

## Official 12-Model Leaderboard

> [!NOTE]
> **From Scratch (`without_assets`)** and **With Supplied Assets (`with_assets`)** are evaluated and reported separately: building custom 3D geometry & rigs from code vs. driving externally provided static assets/rigs test distinct capabilities. `Comp. (Excl.)` weights **40% 4D Motion + 30% Character + 30% Scene** across scenes `#01–#39` and **100% 4D Motion** on motion-only scene `#40` (*Unfolding mech*, `has_3d: false`); `Comp. (Incl.)` adds the 10 dedicated **Prop Dynamics** rigid-body scenes (`#41–#50`).

### From Scratch (`without_assets` · 50 Scenes)

| # | Model | Comp. (Excl.) | Comp. (Incl.) | 4D | T2V/S2V/V2V | Char | Scene | Rigid | $/Task |
|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1 | **Claude Opus 5.6** | **55.01** | **59.11** | **53.61** | 71.5/57.9/42.4 | **56.73** | **53.69** | **75.49** | $25.29 |
| 2 | **GPT-6.3 Astra** | **52.41** | 54.78 | 50.76 | 66.3/53.3/41.9 | 54.77 | 50.59 | 64.26 | $9.99 |
| 3 | **GPT-6.2 Sol** | **48.43** | 50.28 | 44.18 | 62.6/45.9/34.7 | 53.30 | 47.51 | 57.68 | $3.03 |
| 4 | **Gemini Neon** | **39.41** | 42.10 | 38.98 | 61.4/41.6/27.0 | 39.93 | 37.22 | 52.85 | $10.73 |
| 5 | **MiniMax M4** | **36.59** | 39.49 | 37.02 | 58.3/39.8/25.6 | 34.93 | 34.87 | 50.79 | $12.22 |
| 6 | **Gemini Helium** | **36.53** | 39.29 | 33.98 | 61.2/33.4/22.3 | 36.61 | 37.64 | 50.34 | $3.17 |
| 7 | **DeepSeek V4.1 Flash** | **34.79** | 37.05 | 33.62 | 56.7/33.1/23.8 | 32.17 | 36.60 | 46.13 | $6.84 |
| 8 | **Kimi K3.1 Pro** | **30.19** | 31.94 | 24.28 | 50.6/26.0/11.2 | 32.69 | 33.15 | 38.95 | $11.58 |
| 9 | **GLM 5.4** | **28.81** | 31.20 | 29.41 | 55.6/33.4/14.6 | 25.52 | 28.35 | 40.77 | $7.22 |
| 10 | **Seed Evolving** | **27.52** | 30.00 | 25.74 | 49.6/27.3/13.9 | 23.89 | 30.48 | 39.95 | $13.90 |
| 11 | **Qwen4 Max** | **25.33** | 28.58 | 28.25 | 56.0/30.3/14.3 | 19.24 | 24.29 | 41.55 | $11.80 |
| 12 | **HY4** | **22.04** | 24.05 | 23.03 | 50.1/24.0/10.2 | 16.51 | 22.75 | 32.06 | $15.34 |

<details>
<summary><b>View With Supplied Assets Leaderboard (<code>with_assets</code>)</b></summary>

<br>

When static 3D assets or character rigs are supplied upfront, 3D modeling tracks are omitted and general cinema scenes are scored directly on **4D Motion & Camera** alongside **Prop Dynamics** rigid-body scenes. `Asset Δ` shows the change in overall score (`Comp. Incl.`) relative to building from scratch.

| # | Model | 4D Motion | Comp. (Incl.) | T2V/S2V/V2V | Rigid | Asset Δ |
|---:|---|---:|---:|:---:|---:|---:|
| 1 | **Claude Opus 5.6** | **57.46** | **64.74** | 65.9/60.6/51.9 | **91.69** | +5.63 |
| 2 | **GPT-6.3 Astra** | **54.02** | 61.54 | 61.7/60.4/46.1 | 89.36 | +6.76 |
| 3 | **GPT-6.2 Sol** | **47.64** | 54.66 | 58.3/52.1/40.2 | 80.64 | +4.38 |
| 4 | **Gemini Neon** | **44.28** | 52.68 | 56.9/53.1/32.5 | 83.74 | **+10.58** |
| 5 | **Gemini Helium** | **40.51** | 47.30 | 54.5/45.5/31.4 | 72.46 | +8.01 |
| 6 | **MiniMax M4** | **36.54** | 42.49 | 55.6/43.3/24.6 | 63.91 | +3.00 |
| 7 | **DeepSeek V4.1 Flash** | **33.67** | 39.42 | 52.0/37.7/23.8 | 60.70 | +2.37 |
| 8 | **GLM 5.4** | **31.81** | 35.89 | 54.2/39.6/17.5 | 50.98 | +4.69 |
| 9 | **Seed Evolving** | **30.31** | 34.38 | 51.9/36.0/18.0 | 49.45 | +4.38 |
| 10 | **Kimi K3.1 Pro** | **26.85** | 31.06 | 49.4/28.0/18.0 | 46.62 | -0.88 |
| 11 | **Qwen4 Max** | **25.30** | 29.97 | 44.6/30.3/14.4 | 47.27 | +1.39 |
| 12 | **HY4** | **23.35** | 25.56 | 41.9/29.5/11.7 | 33.75 | +1.51 |

</details>

<details>
<summary><b>View Blender Studio Subset Leaderboard (<code>blender_studio</code> · 27 CC-BY Scenes)</b></summary>

<br>

Standalone leaderboard on the **27 Cinematic 4D scenes** derived from 13 CC-BY Blender Studio Open Movies (`subsets/blender_studio.json` in [`4DCodeGym/4DCodeGym-Dataset`](https://huggingface.co/datasets/4DCodeGym/4DCodeGym-Dataset)).

#### From Scratch (`without_assets`)

| # | Model | Comp. | 4D | T2V/S2V/V2V | Char | Scene |
|---:|---|---:|---:|:---:|---:|---:|
| 1 | **Claude Opus 5.6** | **53.81** | **53.06** | 69.5/55.2/39.4 | **55.31** | **53.31** |
| 2 | **GPT-6.3 Astra** | 50.13 | 48.21 | 63.5/50.9/34.8 | 52.50 | 50.33 |
| 3 | **GPT-6.2 Sol** | 46.83 | 42.61 | 59.4/44.7/28.7 | 51.38 | 47.90 |
| 4 | **Gemini Neon** | 38.31 | 38.66 | 58.3/40.2/23.4 | 39.01 | 37.16 |
| 5 | **Gemini Helium** | 34.80 | 32.93 | 58.3/29.1/19.0 | 34.50 | 37.58 |
| 6 | **MiniMax M4** | 34.61 | 34.89 | 53.7/37.4/19.5 | 33.79 | 35.06 |
| 7 | **DeepSeek V4.1 Flash** | 33.68 | 32.12 | 53.1/31.9/17.6 | 32.46 | 36.99 |
| 8 | **Kimi K3.1 Pro** | 29.38 | 24.22 | 46.1/24.2/8.9 | 32.33 | 33.31 |
| 9 | **GLM 5.4** | 28.49 | 30.29 | 51.3/31.0/15.0 | 25.53 | 29.03 |
| 10 | **Seed Evolving** | 27.24 | 26.92 | 44.1/29.5/12.2 | 24.86 | 30.05 |
| 11 | **Qwen4 Max** | 24.94 | 28.08 | 51.6/27.9/11.8 | 20.25 | 25.45 |
| 12 | **HY4** | 20.33 | 21.21 | 44.5/19.3/6.8 | 16.45 | 23.04 |

#### With Supplied Assets (`with_assets`)

| # | Model | 4D Motion | T2V/S2V/V2V |
|---:|---|---:|:---:|
| 1 | **Claude Opus 5.6** | **51.43** | 62.9/53.1/44.1 |
| 2 | **GPT-6.3 Astra** | 47.80 | 56.7/56.6/34.5 |
| 3 | **GPT-6.2 Sol** | 42.94 | 53.4/49.9/30.7 |
| 4 | **Gemini Neon** | 41.98 | 51.5/50.3/28.9 |
| 5 | **Gemini Helium** | 34.22 | 49.2/40.0/20.9 |
| 6 | **MiniMax M4** | 31.66 | 50.1/37.4/17.3 |
| 7 | **GLM 5.4** | 30.54 | 48.8/37.1/14.8 |
| 8 | **DeepSeek V4.1 Flash** | 29.49 | 45.6/35.6/15.4 |
| 9 | **Seed Evolving** | 28.22 | 46.3/33.2/14.2 |
| 10 | **Kimi K3.1 Pro** | 24.14 | 44.1/25.7/12.6 |
| 11 | **Qwen4 Max** | 20.76 | 37.3/25.1/8.1 |
| 12 | **HY4** | 19.61 | 35.0/25.9/5.6 |
</details>

> Explore full per-modality slices, cost-efficiency Pareto curves, and side-by-side 12-model videos on the **[Interactive Leaderboard](https://www.4dcodegym.site/#leaderboard)**.

---

## White-Box Evaluation Protocol

Instead of relying on opaque single-prompt VLM scores, 4DCodeGym inspects the submitted `.blend` scene graph directly inside headless **Blender 5.2.2** + C++17 geometry analyzers, paired with decoupled two-stage multi-view visual checklists (official leaderboard: **Stage 1 blind observer = GPT-6.3 Astra**, **Stage 2 verdict judge = GPT-6.2 Sol**).

<p align="center">
  <img src="docs/assets/rubric-architecture.png" alt="4DCodeGym Four-Track White-Box Evaluation Rubric" width="88%">
</p>

| Evaluation Track | Scoring Split | What It Measures |
|---|---|---|
| **4D Motion & Camera** | `100% Deterministic` (Zero-VLM) | Core action completion, joint/limb tracking, interaction, timing & pacing, spatial blocking, camera trajectory, framing, lighting continuity, 3D physics penalties (clipping / floating / foot-slide), and DINOv2 structure gate |
| **3D Character Fidelity** | `60% Blender Eng` + `40% VLM Checklist` | 6-view clay silhouette, skeleton actuation & zero-pose return, surface relief & craft, isolated neutral-studio turntable inspection, plus 10 decoupled visual checklist axes |
| **3D Scene & Props** | `60% Blender Eng` + `40% VLM Checklist` | Foreground-stripped clean-plate grounding & layout, camera-frustum mesh sculpture vs. primitive blockouts, 4-direction PBR response, plus 10 reference-aligned visual axes |
| **Prop Dynamics (#41–#50)** | `100% Deterministic` | Rigid-body collision kinematics, momentum transfer, multi-body collapse dynamics, and temporal alignment |

See [`docs/EVALUATION.md`](docs/EVALUATION.md) for the complete mathematical specification and scoring formulas.

---

## Five Key Findings

1. **Reference video widens the motion gap** — Video references help models match static scenes and framing, yet 4D motion drops **31.0 pts** on average from T2V to V2V and the spread between leading and trailing models widens past **3×**. ([Analysis →](https://www.4dcodegym.site/blog/#finding-1))
2. **Pre-built rigs split strong and weak agents** — Supplied 3D assets boost rigid-body physics across all 12 models (top 5 up +16 to +31 pts), but on rigged character scenes gains narrow to +3–6 pts on 4D motion for leaders while weaker models misread bone hierarchies and trigger severe rig collapse. ([Analysis →](https://www.4dcodegym.site/blog/#finding-2))
3. **Multi-character contact breaks across cuts** — Simple mechanical motion already reaches **63.4**, while close-contact multi-character combat drops to **23.7** as agents lose facing, contact timing, and momentum across camera cuts. ([Analysis →](https://www.4dcodegym.site/blog/#finding-3))
4. **Lighting hides blocky geometry; best-of-12 hits 57.3** — Scene visual scores are roughly double their mesh geometry scores as shaders mask primitive blockouts. Even taking the per-task best of all 12 models reaches only **57.3** on 4D motion. ([Analysis →](https://www.4dcodegym.site/blog/#finding-4))
5. **More budget does not guarantee better video** — GPT-6.3 Astra plans cleanly at ~$10/task and Claude Opus 5.6 climbs to #1 through 200+ render-and-refine loops, while trailing agents outspend Astra and exhaust the 5-hour sandbox for under half the score. ([Analysis →](https://www.4dcodegym.site/blog/#finding-5))

---

## Quickstart

```bash
# 1. Install Python dependencies (Python >= 3.10, g++, make)
pip install -r requirements.txt
# Optional: install DINOv2 visual-gate dependencies for S2V/V2V motion scoring (or pass --skip-dino)
# pip install -e ".[dino]"

# 2. Compile native C++17 geometry & frustum rasterization libraries
python codegym.py build-native

# 3. Check environment and tasks
python codegym.py doctor

# 4. Run unit tests
pytest
```

### Inspecting Tasks & Evaluating Submissions

```bash
# List all 50 scenes
python codegym.py list
python codegym.py list --mode v2v --track prop_dynamics

# Inspect English prompt, shot breakdown, and rubric for a scene
python codegym.py inspect 15

# Validate a candidate .blend + .mp4 submission
python codegym.py check-submission \
  --scene 45 --blend submission.blend --video answer.mp4

# Run end-to-end 4D Motion evaluation on a candidate .blend + .mp4 submission
python codegym.py score-motion \
  --scene 3 --condition without_assets --dataset-dir ./dataset \
  --blend submission.blend --video answer.mp4 --out s03_motion.json

# Run end-to-end 3D Character & Scene evaluation (60-pt engineering + optional 40-pt VLM visual)
python codegym.py score-3d \
  --scene 1 --dataset-dir ./dataset --blend submission.blend \
  --render-views ./views_s01 --out s01_3d.json

# Export tasks in standard Harbor (schema_version 1.4) format
python codegym.py export-harbor --out ./harbor_tasks --dataset-dir ./dataset

# Run Prop Dynamics evaluation on scenes #41-#50 (pass --ref-video for V2V alignment)
python codegym.py score-physics \
  --scene 45 --blend submission.blend --video answer.mp4 \
  --ref-video ./dataset/tasks/scene_45_tower_collapse/media/reference.mp4 --out s45.json
```

---

## Dataset & Open-Source Scope

4DCodeGym benchmarks coding agents across **100 tasks** (**50 scenes × 2 settings**: `without_assets` from scratch and `with_assets` with supplied static 3D assets). All 50 scenes and rubrics are hosted on Hugging Face ([`4DCodeGym/4DCodeGym-Dataset`](https://huggingface.co/datasets/4DCodeGym/4DCodeGym-Dataset)) with clear subset separation:

- **Open-Sourced Code & Rubrics (GitHub + Hugging Face)**: Complete automated evaluation suite, C++17 geometry & frustum probes, Harbor 1.4 exporter, official leaderboard results for all **100 tasks** (plus standalone **Blender Studio 27-scene** subset leaderboard), and per-scene white-box rubrics.
- **All 50 Scenes (`without_assets`)**: Full English from-scratch task prompts & contracts across all 50 scenes, plus evaluation-only reference media (V2V reference clips and S2V storyboards).
- **Blender Studio Open-Asset Subset (`subsets/blender_studio.json` · 27 CC-BY Scenes · ~20 GB)**: Full static `scene.blend` packages, English `with_assets` prompts, and contracts derived from 13 CC-BY Blender Studio Open Movies.
- **Additional Evaluation-Only Assets (`subsets/research_eval_only.json` · 23 Scenes · ~23 GB)**: Static `scene.blend` packages for the remaining 13 Cinematic 4D and 10 Prop Dynamics scenes, provided strictly for **non-commercial academic evaluation only** (no AI training, no commercial use or redistribution; prompt takedown available upon rights-holder request).

> **Data License Note:** Benchmark prompts, metadata, and white-box rubrics are released under **CC-BY-4.0**. Static `scene.blend` assets in `subsets/blender_studio.json` remain under **CC-BY-3.0 / CC-BY-4.0** (© Blender Foundation, `studio.blender.org`). Assets in `subsets/research_eval_only.json` and non-CC-BY reference media are strictly **Evaluation-Only (no AI training, no commercial use or redistribution)**.

Download the public benchmark dataset with:

```bash
# Lightweight download (all 50 scenes prompts, rubrics, and reference media — skips large .blend files)
python scripts/fetch_dataset.py --out-dir ./dataset --without-assets-only

# Download ONLY the 27-scene CC-BY Blender Studio Open-Asset Subset (~20 GB)
python scripts/fetch_dataset.py --out-dir ./dataset --subset blender_studio

# Full download (all 50 scenes including all with_assets/scene.blend, ~43 GB)
python scripts/fetch_dataset.py --out-dir ./dataset
```

---

## Repository Layout

<details>
<summary><b>Show directory structure</b></summary>

```text
4DCodeGym/
├── codegym.py                   # Unified CLI
├── native/                      # C++17 source + Makefile (mesh_probe, normal_curvature, scene_frustum_rast)
├── codegym/
│   ├── checker/submission.py    # Delivery contract & anti-cheat validator
│   ├── probes/                  # Headless Blender 5.2.2 character & scene frustum probes
│   └── eval/
│       ├── motion.py            # 4D Motion scorer (zero-VLM)
│       ├── asset3d.py           # 3D Character & Scene Fidelity scorer
│       ├── vlm_rubric.py        # 40-pt two-stage VLM rubric & OpenAI-compatible client
│       ├── composite.py         # Task-level composite weighting
│       └── rigid_physics/       # Prop Dynamics evaluator (#41-#50)
├── harness/                     # Blender 5.2.2 Dockerfile, TASK_CONVENTIONS.md & sandbox runner
├── tasks/                       # 50-scene benchmark taxonomy
├── scripts/fetch_dataset.py       # Companion Hugging Face media fetcher
├── docs/                        # Evaluation specification, harness guide & README media assets
└── tests/                       # Unit test suite
```

</details>

---

## Documentation

- [Evaluation Specification](docs/EVALUATION.md) — Formal definitions of 4D Motion, 3D Character, 3D Scene, and Prop Dynamics scoring.
- [Sandbox Harness & Delivery Contract](docs/HARNESS.md) — Docker environment, 5-hour sandbox budget, and submission validation rules.
- [Contributing Guide](CONTRIBUTING.md) — Pull request checklist and local verification commands.

---

## Community & Contributions

**Open Author & Contributor List:** Our [project author list](https://www.4dcodegym.site/#authors) is actively maintained and open to new contributors. We welcome **Blender, Maya, and Three.js creators & researchers** to contribute higher-difficulty 4D animation scenes, physics benchmarks, or evaluation modules—accepted contributors will be added to the author list across the **website, blog, and upcoming technical paper**. We also welcome **foundation model teams** interested in deep diagnostic evaluations and verifiable 4D environments. Feel free to open an issue or check [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Citation

If you find 4DCodeGym useful in your research, please cite:

```bibtex
@misc{4dcodegym2026,
  title  = {4DCodeGym: Benchmarking Coding Agents for Cinematic Video Creation},
  author = {Sixiang Chen and Zixu Lin and Yunlong Lin and Yuanming Li and Chenxin Li
            and Zhengkai Jiang and Minghao Wu and Yibo Zhang and Hejia Zhang and Tongxu Luo
            and Yuxin Chen and Tianjie Ju and Shuyi Zhang and Shengnan Chen and Xuanhua He
            and Xinyu Geng and Tian Ye and Wenxue Li and Donghao Zhou and Panwang Pan
            and Xinli Xu and Jiaming Han and Kaituo Feng and Fei Xiong and Xiangyu Yue
            and Aiden Lin and David Tang and Xierui Song and Lei Zhu},
  year   = {2026},
  url    = {https://www.4dcodegym.site}
}
```
