# Evaluation Specification

4DCodeGym scores candidate deliveries across four tracks: **4D Motion**, **3D Character**, **3D Scene & Props**, and **Prop Dynamics**.

---

## 1. 4D Motion

Evaluated deterministically on the 40 general cinema scenes (`80` conditions).

- **Pillar 1 (Core Action)**: `completion`, `tracking`, `interaction`, `timing` (rate $R_{\text{act}}$, budget share $w_{\text{act}}$).
- **Pillar 2 (Staging & Cinematography)**: `blocking`, `camera`, `composition`, `lighting`, `quality` (rate $R_{\text{stg}}$, budget share $w_{\text{stg}} = 1 - w_{\text{act}}$).

$$S_{\text{pos}} = 100 \cdot R_{\text{act}}^{w_{\text{act}}} \cdot R_{\text{stg}}^{w_{\text{stg}}}, \qquad F_{\text{phys}} = \max\!\left(0,\; 1 - \frac{D_{\text{phys}}}{100}\right), \qquad S_{\text{4D}} = S_{\text{pos}} \cdot F_{\text{phys}} \cdot F_{\text{vis}}$$

- **S2V / V2V (both conditions)**: $F_{\text{vis}} = \sqrt{\text{DINO} / 100}$, where `DINO` is the official `DINOv2` similarity (`0–100`) against the public storyboards / reference video.
- **T2V (`with_assets`)**: $F_{\text{vis}} = \sqrt{\text{DINO}_{\text{nn}} / 100}$, where `DINO_nn` is the timing-free nearest-frame `DINOv2` similarity against the supplied `scene.blend` studio reference render (verifying asset, material, and environment preservation without constraining action timing).
- **T2V (`without_assets`)**: $F_{\text{vis}} = 1$ (no supplied assets or visual reference; 3D asset fidelity is scored directly by 3D Character + 3D Scene).

---

## 2. 3D Character Fidelity

Evaluated on `without_assets` tasks for the 39 scenes with characters (`60` pts Blender engineering + `40` pts visual review).

### Blender Engineering (60 pts)
$$R_{\text{eng}} = 60 \cdot \left(P_{\text{struct}}^{0.30}\; P_{\text{geo}}^{0.45}\; P_{\text{craft}}^{0.25}\right)^{1.65}$$

- $P_{\text{struct}} = \sum_{i=0}^{2} b_i / \sum_{i=0}^{2} c_i$
- $P_{\text{geo}} = \operatorname{clip}\!\left((0.20\,b_3/c_3 + 0.80\,G_{\text{fine}})\cdot(0.50 + 0.50\sqrt{G_{\text{nonquad}}}),\; 0,\; 1\right)$
- $P_{\text{craft}} = \operatorname{clip}\!\left((\sum_{i=4}^{6} b_i / \sum_{i=4}^{6} c_i)\cdot\sqrt{P_{\text{orient}}},\; 0,\; 1\right)$

### Visual Review (40 pts)
Two-stage VLM review (`0 / 0.5 / 1` tiering) on isolated 6-view neutral-studio renders + close-ups (`codegym/eval/vlm_rubric.py`). Reference frames are withheld on T2V and S2V.

---

## 3. 3D Scene & Props Fidelity

Evaluated on `without_assets` tasks for the 39 scenes with environments (`60` pts Blender engineering + `40` pts clean-plate visual review).

### Blender Engineering (60 pts)
$$S_{\text{eng}} = 60 \cdot \left(f_0^{0.50}\; P_{\text{geo,scene}}^{0.50}\right)^{1.65}$$

- $f_0 = \operatorname{clip}(S_{\text{base}} / 60,\; 0,\; 1)$
- $P_{\text{geo,scene}} = 0.40\,P_{\text{geo,relief}} + 0.60\,S_{\text{mesh}}$
- $S_{\text{mesh}} = (0.50\,S_{\text{fine1}} + 0.50\,S_{\text{det1}})\cdot(0.50 + 0.50\sqrt{S_{\text{nconv}}})$ computed via 320x180 camera-frustum Z-buffer rasterization (`native/scene_frustum_rast.cpp`) with character occlusion (`oid = -2`).

### Visual Review (40 pts)
Two-stage VLM review on foreground-stripped clean-plate renders across Visual Realism (20 pts) and Artistic Direction (20 pts), reference-free on T2V/S2V.

---

## 4. Prop Dynamics

Evaluated deterministically on scenes `#41`--`#50` (`10` V2V scenes) via `codegym/eval/rigid_physics/`:
- **Positive budget (100 pts)**:
  - `without_assets`: Scene Physics (30) + Spatiotemporal/Foreground Alignment (38) + Visual/Contour/Lighting (32).
  - `with_assets`: Scene Physics (35) + Spatiotemporal/Foreground Alignment (52) + Visual/Contour/Lighting (13).
- **Additive anomaly deductions** (capped at `-25.0`): `u08` interpenetration (`-12`), `u09` rolling spin direction (`-10`), `u10` multi-body continuity (`-10`), `u11` contact-before-motion causality (`-8`), `u01` per-axis stretch (`-8`), `u04` static mesh (`-15`), `u06` hidden force-field/pusher (`-15`), `u02/u03/u05/u07/v01/v02/v03` engineering/video checks.

---

## 5. Composite Aggregation

- **Per-task composite**:
  - Cinema `without_assets` (39 scenes with 3D assets): $0.40 \cdot S_{\text{4D}} + 0.30 \cdot R_{\text{tot}} + 0.30 \cdot S_{\text{tot}}$.
  - Cinema `with_assets` and motion-only scene `#40`: $S_{\text{4D}}$.
  - Prop Dynamics (`#41`--`#50`): $S_{\text{rigid}}$.
- **Composite (Excl. Rigid)** averages over the 40 cinema scenes (`80` conditions); **Composite (Incl. Rigid)** averages over all 50 scenes (`100` conditions).


## Prop Dynamics (`#41–#50`) Asset-Condition Scoring
- **`with_assets`**: Scored **100%** on deterministic 4D physics simulation & video alignment (`s4d`, 0–100).
- **`without_assets`**: Scored as a composite combining 4D physics and 3D asset modeling (`codegym/eval/rigid_physics/asset3d_eval.py`):
  $$\text{PropDynamics}_{\text{without}} = 0.40 \cdot S_{\text{4D}} + 0.30 \cdot S_{\text{Entity 3D}} + 0.30 \cdot S_{\text{Scene 3D}}$$

### Why T2V `with_assets` Enables the DINOv2 Nearest-Neighbor Gate
On T2V `without_assets`, there is no reference imagery or supplied 3D asset, so `F_vis = 1.0`. On T2V `with_assets`, static 3D assets/rigs are supplied upfront; enabling the nearest-neighbor DINOv2 visual gate (`sqrt(DINO_nn / 100)`) ensures agents actually incorporate and render the provided assets rather than discarding or replacing them with trivial geometry.
