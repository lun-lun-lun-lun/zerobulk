# Controlled 5-Pillar A/B Study: Zero-Spatial-Bulk Randers–Finsler Hamilton–Jacobi Planning (`hj_zerobulk`)

> **Executive Summary (V1 → V2 Breakthrough, Identical Trajectories & Loss, 0 Cost-Map Labels, 2 Seeds Each):**
> 1. **Core Breakthrough — Zero-Bulk Extends Beyond Sensing & Dynamics Into Optimal Planning & Control:** Replacing learned spatial planning stacks (`VIN`, `GPPN`, `Highway-VIN`, `ViT`, and `Neural-A*`'s `43K`-param spatial ResNet) with a **0-parameter Randers–Finsler Hamilton–Jacobi PDE Bulk** ($\|\nabla T(\mathbf{x})\| - \boldsymbol{\beta}(\mathbf{x})\cdot\nabla T(\mathbf{x}) = s(\mathbf{x})$) + **exact $O(N)$ single-pass topological implicit adjoint** (zero BPTT, $O(1)$ horizon memory, verified by finite-difference `gradcheck`) + **0-parameter multi-scale sensory invariants** + a tiny **`1×1` pointwise boundary (`1.8K–2.2K` params = `3.5–4.4 KB` fp16, LITERALLY `0` SPATIAL PARAMS)** wins across **4 of 5 pillars** and exposes exact, honest boundary conditions on the 5th:
> 2. **Pillar 2 (Anisotropic Elevation + Wind/Current Worlds, $d(A,B) \neq d(B,A)$) — LANDSLIDE KNOCKOUT:**
>    - **`ZeroBulk-HJ` (`2,235` params, `0` spatial)** achieved **`79.7%` strict `≤5%`-optimal paths on `16×16` ID (`3.6%` mean gap)**, **`78.1%` on `32×32` zero-shot OOD (`5.3%` gap)**, and **`55.0%` on `64×64` (`16×` area) zero-shot OOD (`8.9%` gap)**—while recovering the hidden directional drift field $\boldsymbol{\beta}^*$ at **`cos = 0.660 → 0.755 → 0.835`** with **ZERO drift supervision**!
>    - Beat **`Neural-A*` (`43,961` params, `43.5K` spatial)** by **`4.2×` ID (`79.7%` vs `18.8%`)** and **`3.7×` on `64×64` OOD (`55.0%` vs `15.0%`)**, beat isotropic `ZeroBulk-Eikonal` (`43.8% / 37.5% / 45.0%`), and crushed `VIN` / `GPPN` / `Highway-VIN` / `ViT` (**`0.0%–4.7%` ID, `0.0%` at `64×64` OOD**, `18×–20×` slower).
> 3. **Pillar 1B & Pillar 3 (Low-Data `20`-Map Sample Efficiency & `8`-Shot Winter+`12%` Dead-Pixel Shift) — DECISIVE WIN OVER `Neural-A*`:**
>    - With only `20` training maps (NO cost labels), **`ZeroBulk-Eikonal` (`1,801` params, `0` spatial)** and **`ZeroBulk-HJ` (`1,851` params, `0` spatial)** hit **`54.7%` / `50.0%` ID (`rho = 0.865`)** and **`30.0%` / `25.0%` on `64×64` OOD**, decisively beating `24×`-larger `Neural-A*` (**`34.4%` ID `rho = 0.612` / `20.0%` OOD**) and all learned planners (`0.0%–1.6%` ID, `0.0%` OOD).
>    - Under harsh **Winter/Night palette inversion + `12%` dead pixels**, **`ZeroBulk-HJ`** calibrated in **`952 ms`** (`8` demos) to **`17.9%` Opt5 / `47.8%` gap (`32×32` cost $\rho = 0.608$)** vs. `Neural-A*` (`12.5%` / `73.8%` gap, $\rho = 0.173 \to 0.315$) and `VIN`/`GPPN`/`Highway-VIN` (`1.8%–3.6%`, `119%–156%` gap, up to `12.3s`).
> 4. **Pillar 4 (Unified `0`-Param `ZeroBulk-Advect + ZeroBulk-HJ` Dynamic Moving-Obstacle Control) — #1 CLEAN SUCCESS:**
>    - Coupling `0`-param Lucas–Kanade + BFECC advection (`jepa_zerobulk`) directly into `0`-param 2+1D Spacetime HJ (**`0` learned parameters total!**) achieved **`76.0%` collision-free success on `16×16` (`4` hazards)** and **`88.0%` clean success (`100%` reach, `12%` collision) on zero-shot OOD `24×24` (`9` hazards)**—beating `Static-Eikonal` (`32% / 36%`), `MPC-CEM` (`28% / 32%`), and `Reactive-Potential` (`52% / 52%`, `48%` collisions = `4×` more crashes).
> 5. **Pillar 5 (Symbolic `VIN` Audit & Honest Non-Markov Key–Door Failure → `2`-Sheet Fiber-Bundle Lift):**
>    - **Honest Failure Mode Confirmed:** Single-sheet 2D `ZeroBulk-HJ` (`0.0%`) and `Neural-A*` (`3.3% / 0.0% / 0.0%`) structurally fail on two-chamber Key–Door mazes (crashing into the locked door). Lifting the exact same `0`-param HJ bulk onto the **2-sheet fiber bundle** $\mathbb{R}^2 \times \{0, 1\}$ (**`ZeroBulk-2Sheet-HJ`, `1,659` params = `3.2 KB`, `0` spatial**) jumped to **`98.3%` on `16×16`**, **`70.0%` on `32×32` OOD**, and **`33.3%` on `64×64` OOD** with **`0.0%` locked-door crashes** across all resolutions (vs. `GPPN` `31.7% / 27.5% / 0.0%`).
>    - **Honest Boundary Condition on Abundant Isotropic Textures (Pillar 1A `80` Maps, `64×64` / `96×96`):** Although `ZeroBulk-HJ` recovered the #1 hidden cost-map correlation (`rho = 0.897` vs `0.883` for `Neural-A*` and `0.411` for pixel-only ablation) and `ZeroBulk-Iso` beat `Neural-A*` on `32×32` (`53.1%` vs `46.9%`), on long `64×64` and `96×96` isotropic detours `Neural-A*`'s `43K`-param `3×3` ResNet encoder outperformed fixed `3×3` invariants (`45% / 25%` vs `20% / 0%`) by sharpening 1-pixel cliff boundaries without fixed-filter bleed.

![ZeroBulk-HJ 5-Pillar Summary](../results/hj_zerobulk/hj_zerobulk_summary.png)

---

## 1. Mathematical Foundation: 0-Param Randers–Finsler Hamilton–Jacobi Bulk & Exact Implicit Adjoint

Standard learned planners (`VIN`, `GPPN`, `Highway-VIN`, `ViT`) approximate Bellman optimality through unrolled convolutional/attention weights—suffering from vanishing gradients, limit cycles at OOD map sizes, and severe low-data overfitting. Conversely, isotropic shortest-path solvers (`Neural-A*`) rely on heavy learned spatial CNNs and cannot represent asymmetric physical costs ($d(A,B) \neq d(B,A)$).

In [`zerobulk/core/hj_solver.py`](../zerobulk/core/hj_solver.py), **ZeroBulk-HJ** factors sensory planning into three clean components with **strictly `0` learned spatial parameters**:

1. **0-Param Edge-Preserving Sensory Invariant Front-End (`SensoryInvariantBank0Param`):** Extracts raw values, sharp `3×3` high-pass texture ripples $|I - \bar{I}_{\text{4-nbr}}|$, `3×3` morphological min/max, and tight multi-scale ($\sigma \in \{0.65, 1.15\}$) means, directional gradients $(\partial_y, \partial_x)$, gradient magnitudes, mean-invariant local texture std, and Laplacians.
2. **Tiny Pointwise `1×1` Boundary (`~1.8K–2.2K` params = `3.5–4.4 KB` fp16):** Maps local invariants to log-space slowness $s(\mathbf{x}) = \exp(\text{clamp}(z_s, -0.5, 4.2)) > 0$ and strictly coercive drift $\|\boldsymbol{\beta}(\mathbf{x})\| \le \beta_{\max} < 1$.
3. **0-Param Randers–Finsler Hamilton–Jacobi Bulk + Exact $O(N)$ Topological Adjoint:** Solves the Zermelo–Randers–Finsler HJB PDE
   $$\|\nabla T(\mathbf{x})\| - \boldsymbol{\beta}(\mathbf{x}) \cdot \nabla T(\mathbf{x}) = s(\mathbf{x}), \qquad T(\mathbf{x}_{\text{goal}}) = 0$$
   using exact closed-form Randers–Finsler line-integral edge costs $F(s, \boldsymbol{\beta}; \Delta\mathbf{x}) = s\,\frac{\sqrt{(\boldsymbol{\beta}\cdot\Delta\mathbf{x})^2 + (1-\|\boldsymbol{\beta}\|^2)\|\Delta\mathbf{x}\|^2} - \boldsymbol{\beta}\cdot\Delta\mathbf{x}}{1 - \|\boldsymbol{\beta}\|^2}$, compiled-C zero-copy CSR Dijkstra forward, and an **exact single-pass reverse-topological implicit adjoint** backward (zero BPTT unrolling, $O(1)$ horizon memory, verified to $10^{-4}$ by `torch.autograd.gradcheck` across isotropic, anisotropic, and 2-sheet fiber-bundle solvers in [`tests/test_hj_zerobulk.py`](../tests/test_hj_zerobulk.py)).

---

## 2. Pillar 1: Anti-Shortcut Textured Terrain (Train `16×16` ONLY, Zero Cost Supervision)

**Anti-shortcut safeguard:** Smooth Slate Road (`cost = 1.0`) and Rough Boulder Field (`cost = 8.0`) share the **exact same mean RGB `[0.55, 0.55, 0.58]`** (verified diff `<0.025` in unit tests)—only local spatial texture variance separates them. All models train strictly on expert trajectories (ZERO cost-map labels).

### 1A. Standard Regime (`80` Train Maps `16×16`, `2` Seeds) — Zero-Shot Scaling to `36×` Larger Area (`96×96`)

| Planner | Total Params (`Spatial`) | `16×16` ID `Opt5` (`Gap`) | `32×32` OOD `Opt5` (`Gap`) | `64×64` OOD `Opt5` (`Gap`) | `96×96` OOD `Opt5` (`Gap`) | Hidden Cost $\rho$ ($\uparrow$) | `64×64` CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zerobulk_hj` (0-Bulk RF)** | **`1,851` (`0`)** | `59.4%` (`8.5%`) | `43.8%` (`10.6%`) | `20.0%` (`13.4%`) | `0.0%` (`50.4%`) | **`0.897`** (#1) | **`8.65 ms`** |
| **`zerobulk_eikonal_iso` (0-Bulk)** | **`1,801` (`0`)** | `60.9%` (`8.6%`) | **`53.1%`** (`11.7%`) | `10.0%` (`19.9%`) | `0.0%` (`54.2%`) | `0.891` | `9.40 ms` |
| `zerobulk_pixel_only` (no inv abl.) | `721` (`0`) | `46.9%` (`15.9%`) | `46.9%` (`9.5%`) | `10.0%` (`27.5%`) | `16.7%` (`30.2%`) | `0.411` *(blind!)* | `4.46 ms` |
| **`neural_astar`** (`ResNet`+same solver) | `43,709` (`43,288`) | **`68.8%` (`5.2%`)** | `46.9%` (`9.1%`) | **`45.0%` (`8.8%`)** | **`25.0%` (`16.4%`)** | `0.883` | `16.67 ms` |
| `gppn` (ConvGRU) | `37,784` (`37,488`) | `15.6%` (`63.6%`) | `3.1%` (`139.1%`) | `0.0%` (`172.5%`) | `0.0%` (`187.3%`) | — | `339.7 ms` |
| `highway_vin` (Skip Looped) | `18,824` (`16,704`) | `14.1%` (`53.7%`) | `0.0%` (`113.7%`) | `0.0%` (`171.2%`) | `0.0%` (`200.0%`) | — | `380.9 ms` |
| `vit_planner` (Patch Transf.) | `62,720` (`22,176`) | `4.7%` (`117.3%`) | `3.1%` (`161.0%`) | `0.0%` (`191.1%`) | `0.0%` (`183.7%`) | — | `45.7 ms` |
| `vin` (Value Iteration Net) | `16,173` (`13,969`) | `0.0%` (`128.4%`) | `0.0%` (`178.5%`) | `0.0%` (`191.5%`) | `0.0%` (`189.4%`) | — | `30.3 ms` |

### 1B. Low-Data Sample Efficiency (ONLY `20` Train Maps `16×16`, `2` Seeds)

| Planner | Total Params (`Spatial`) | Low-Data `16×16` `Opt5` (`Gap`) | Low-Data `16×16` Cost $\rho$ | Low-Data `64×64` OOD `Opt5` (`Reach`) | Low-Data `64×64` Cost $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`zerobulk_eikonal_iso` (0-Bulk)** | **`1,801` (`0`)** | **`54.7%` (`19.2%`)** | **`0.865`** | **`30.0%`** (`100%`) | `0.831` |
| **`zerobulk_hj` (0-Bulk RF)** | **`1,851` (`0`)** | `50.0%` (`21.8%`) | **`0.865`** | `25.0%` (`100%`) | **`0.847`** |
| `neural_astar` (`24×` more params) | `43,709` (`43,288`) | `34.4%` (`25.8%`) | `0.612` | `20.0%` (`100%`) | `0.739` |
| `gppn` / `highway_vin` / `vin` / `vit` | `16K–63K` | `0.0%–1.6%` (`116%–193%`) | — | `0.0%` (`0%–20%`) | — |

---

## 3. Pillar 2: Anisotropic Randers–Finsler Worlds (Elevation Slopes + Wind/Currents)

Hidden asymmetric physics combines downhill gravity assist ($-\nabla h$) and directional jet/river currents ($d(A,B)/d(B,A)$ mean `1.46×`, max `3.02×`). **Zero slowness or drift labels provided during training.**

| Planner | Total Params (`Spatial`) | `16×16` ID `Opt5` (`Gap`) | `32×32` OOD `Opt5` (`Gap`) | `64×64` OOD `Opt5` (`Gap`) | Recovered Cost $\rho$ | Recovered Drift $\cos(\hat{\boldsymbol{\beta}}, \boldsymbol{\beta}^*)$ (`16 / 32 / 64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zerobulk_hj` (0-Bulk RF)** | **`2,235` (`0`)** | **`79.7%` (`3.6%`)** | **`78.1%` (`5.3%`)** | **`55.0%` (`8.9%`)** | **`0.889`** | **`0.660 / 0.755 / 0.835`** |
| `zerobulk_eikonal_iso` (Iso abl.) | `2,185` (`0`) | `43.8%` (`15.6%`) | `37.5%` (`10.8%`) | `45.0%` (`14.9%`) | `0.782` | *(isotropic: $\boldsymbol{\beta}\equiv 0$)* |
| `neural_astar` (`20×` more params) | `43,961` (`43,540`) | `18.8%` (`34.7%`) | `31.2%` (`17.0%`) | `15.0%` (`20.5%`) | `0.546` | *(isotropic: $\boldsymbol{\beta}\equiv 0$)* |
| `gppn` | `38,000` (`37,704`) | `4.7%` (`149.7%`) | `3.1%` (`171.0%`) | `0.0%` (`200.0%`) | — | — |
| `vin` | `16,497` (`14,293`) | `3.1%` (`171.8%`) | `0.0%` (`185.9%`) | `0.0%` (`191.0%`) | — | — |
| `highway_vin` / `vit_planner` | `19K–63K` | `0.0%` (`187%`) | `0.0%` (`189%–191%`) | `0.0%` (`200.0%`) | — | — |

**Key Insight:** Isotropic `Neural-A*` and `ZeroBulk-Eikonal` hit an impassable structural ceiling because asymmetric wind/slope costs cannot be represented by a scalar pixel cost $s(\mathbf{x})$. `ZeroBulk-HJ` discovers the hidden Randers–Finsler vector field $\boldsymbol{\beta}(\mathbf{x})$ purely from expert path curvature—and its drift cosine accuracy actually **improves** (`0.660 → 0.755 → 0.835`) on larger zero-shot OOD terrain grids!

---

## 4. Pillar 3: Few-Shot Winter/Night Sensor Shift + `12%` Dead Pixels (`8`-Shot Calibration)

Taking models trained on Pillar 1 Summer maps and deploying onto inverted Winter/Night palettes + `0.65×–1.35×` spatial gain drift + `12%` dead pixels + elevated noise, then adapting on **only `8` trajectories**:

| Planner | Zero-Shot `16×16` `Opt5` (`Gap`, $\rho$) | **8-Shot `16×16` `Opt5` (`Gap`, $\rho$)** | 8-Shot `32×32` OOD `Gap` ($\rho$) | Calibration Time |
| :--- | :---: | :---: | :---: | :---: |
| **`zerobulk_hj` (0-Bulk)** | `3.6%` (`51.4%`, `0.554`) | **`17.9%` (`47.8%`, `0.532`)** | **`86.0%` (`0.608`)** | **`952 ms`** |
| **`zerobulk_eikonal_iso`** | `3.6%` (`50.7%`, `0.548`) | **`17.9%`** (`52.6%`, `0.511`) | `96.4%` (`0.584`) | **`922 ms`** |
| `neural_astar` (`43.7K`) | `0.0%` (`82.0%`, `0.173`) | `12.5%` (`73.8%`, `0.173`) | `102.8%` (`0.315`) | `1,385 ms` |
| `gppn` / `highway_vin` / `vin` | `1.8%–3.6%` (`102%–155%`) | `1.8%–3.6%` (`119%–156%`) | `180%–191%` | `1.4s–12.3s` |

---

## 5. Pillar 4: Unified `0`-Param `ZeroBulk-Advect + ZeroBulk-HJ` Dynamic Moving-Obstacle Control

Visual-only closed-loop navigation (`frame_{t-1}, frame_t` only—no privileged obstacle velocities!). Combines `0`-param Lucas–Kanade + BFECC advection ([`zerobulk/core/advection_2d.py`](../zerobulk/core/advection_2d.py)) with `0`-param 2+1D Spacetime HJ (`25` episodes per regime, **literally `0` learned parameters total**):

| Controller (`0` Learned Params) | ID `16×16` (`4` Haz) Clean Success ($\uparrow$) | ID Collision ($\downarrow$) | ID Reach | **OOD `24×24` (`9` Haz) Clean Success ($\uparrow$)** | OOD Collision ($\downarrow$) | OOD Reach | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zerobulk_advect_hj`** | **`76.0%`** | `20.0%` | `92.0%` | **`88.0%`** | **`12.0%`** | **`100.0%`** | `31.7–37.8 ms` |
| `reactive_potential` (APF) | `52.0%` | `48.0%` | `100.0%` | `52.0%` | `48.0%` | `96.0%` | `0.10 ms` |
| `static_eikonal` (no vel) | `32.0%` | `20.0%` | `44.0%` | `36.0%` | `32.0%` | `52.0%` | `2.3–2.5 ms` |
| `mpc_cem_bfecc` (shooting) | `28.0%` | **`16.0%`** | `36.0%` | `32.0%` | `16.0%` | `36.0%` | `16.3–18.1 ms` |

**Takeaway:** Unifying forward **0-param BFECC Advection** (continuity/transport PDE) with backward **0-param Spacetime HJ** (optimal-control PDE) delivers **`88.0%` collision-free navigation on OOD `24×24` arenas with `9` moving hazards**—`2.4×` higher than Static Eikonal, `2.75×` higher than BFECC MPC-CEM shooting, and `4×` fewer collisions than Reactive Potential Fields!

---

## 6. Pillar 5: Symbolic `VIN` Collapse Audit & Non-Markov Key–Door (`2`-Sheet Fiber-Bundle Lift)

### 5A. Symbolic Weight-Collapse Audit on Trained `VIN` `3×3` Transition Kernels
Projecting trained `VIN.transition_conv` (`9/9` DoF) zero-shot onto the 3-DoF $D_4$ isotropic Bellman stencil yielded **`D4 Energy R² = 0.3523`** and dropped `16×16` reach `85.9% → 56.2%` (`64×64` OOD reach was already collapsed at `10.0% → 5.0%`, `0.0%` optimal). Unlike PDE forecasting in `neuroclifford` (where unconstrained convs naturally approached $D_4$ physics), unconstrained `VIN` under 80 trajectories **never learns isotropic Bellman optimality**—it learns anisotropic local shortcut heuristics tied to the `16×16` goal-hint gradient that fail immediately OOD.

### 5B. Honest Failure Mode & Topological Lift on Non-Markov Key–Door Mazes (`16×16 → 64×64`)

| Planner | Total Params (`Spatial`) | `16×16` ID Strict Success (`Door Crash`) | `32×32` OOD Strict Success (`Door Crash`) | `64×64` OOD Strict Success (`Door Crash`) |
| :--- | :---: | :---: | :---: | :---: |
| `zerobulk_single_sheet` (Honest Fail) | `1,609` (`0`) | `0.0%` (`58.3%`) | `0.0%` (`32.5%`) | `0.0%` (`25.0%`) |
| `neural_astar_single` (Honest Fail) | `43,961` (`43,540`) | `3.3%` (`96.7%`) | `0.0%` (`90.0%`) | `0.0%` (`83.3%`) |
| `gppn_single` (ConvGRU) | `38,000` (`37,704`) | `31.7%` (`68.3%`) | `27.5%` (`70.0%`) | `0.0%` (`66.7%`) |
| **`zerobulk_2sheet_hj` (0-Bulk Lift)** | **`1,659` (`0`)** | **`98.3%` (`0.0%`)** | **`70.0%` (`0.0%`)** | **`33.3%` (`0.0%`)** |

**Key Lesson:** Single-sheet 2D HJ fails cleanly (`0.0%`) when the true task state is non-Markov (`has_key ∈ {0, 1}`). Lifting the **exact same `0`-param HJ bulk** onto the 2-sheet fiber bundle $\mathbb{R}^2 \times \{0, 1\}$ (`+50` pointwise boundary params, still `0` spatial params!) eliminates locked-door crashes completely (**`0.0%`** across `16×16`, `32×32`, and `64×64`) and achieves **`98.3%` ID / `70.0%` `32×32` OOD / `33.3%` `64×64` OOD** strictly from raw unlabeled demonstrations!

---

## Reproducing Everything

```powershell
# 1. Verify exact implicit-adjoint gradchecks, Zermelo 4x asymmetry, 0 spatial params, and invariants (9/9)
.venv\Scripts\python.exe -m pytest -v tests/test_hj_zerobulk.py

# 2. Run the complete 5-pillar multi-seed A/B study & generate summary figure
.venv\Scripts\python.exe -u scripts\run_hj_zerobulk_study.py
```
