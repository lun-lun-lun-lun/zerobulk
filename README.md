# ZeroBulk: Zero-Bulk-Parameter Physics Cores for Real-Time Sensing, JEPA World Models & Optimal Planning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25522843.svg)](https://doi.org/10.5281/zenodo.25522843)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**ZeroBulk** is an open-source research library built on one simple physical principle: **don't waste parameters, training data, or battery life forcing a neural network to re-learn universal space-time physics from scratch.**

Instead, split the architecture in two:
1. **The Bulk (`0` learned spatial parameters):** Hard-code the canonical mathematical generator of the domain's governing physics—**Clifford–Dirac waves**, **parabolic cable diffusion**, **2nd-order BFECC semi-Lagrangian advection + $SE(2)$ rigid-body torque**, or **Randers–Finsler Hamilton–Jacobi optimal planning** with an exact $O(N)$ topological implicit adjoint. It never forgets, cannot overfit, and generalizes zero-shot across grid sizes.
2. **The Boundary (`~690–6,100` learned parameters, `1.3–12.0 KB` in `fp16`):** Train *only* a tiny task-, collision-, or patient-specific adapter at the boundary—calibrating in milliseconds on scarce data and streaming at microsecond-to-millisecond latencies on bare CPU / int16 silicon.

---

## Pillar 1: Zero-Spatial-Bulk Semi-Lagrangian JEPA World Models (Beating SOTA JEPA)

Full controlled A/B reports: [`docs/JEPA_ZEROBULK_AB_REPORT.md`](docs/JEPA_ZEROBULK_AB_REPORT.md) (Continuous Physics + 3-Seed Surgical Ablation) & [`docs/PUSHT_JEPA_REPORT.md`](docs/PUSHT_JEPA_REPORT.md) (Real `64×64` RGB `gym-pusht` Manipulation).

Combining **0-param Multi-Field BFECC Clamped Advection** (moving bodies) + **0-param Static Inertia** (walls) + **0-param Clifford–Dirac Wave Ripples** + **0-param Lucas–Kanade Optical Flow** + **0-param Ray-Lookahead & Surface Normals** into a `1×1` pointwise boundary (`4,769` params = `9.3 KB fp16`, **`0` learned spatial parameters**) **beat every SOTA JEPA baseline (`ConvResNet_JEPA`, `LeHami_JEPA`, and `ViT_JEPA`) simultaneously under identical conditions**:

![JEPA Advect Showdown](results/jepa/jepa_advect_showdown.png)

| JEPA Predictor | Pred Params (`Spatial`) | ID `Pos R²` (`H=5/10/20/40`) | Low-Data `40ep` (`H=10/20`) | OOD `3-Puck` (`H=10/20`) | OOD `24×24` (`H=10/20`) | MPC Dist ($\downarrow$, rand=`0.716`) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zerobulk_advect_jepa`** | **`4,769`** (**`0`**) | **`0.85 / 0.64 / 0.07 / -0.42`** | `0.66 / +0.02` | **`+0.605 / +0.203`** | `+0.497 / -0.047` | **`0.342`** (`200 ms`) | `106s` |
| **`zerobulk_advect_contact`** | **`5,617`** (`144`) | **`0.85`** / `0.61` / **`0.11 / -0.13`** | **`0.67 / +0.12`** | `+0.538 / +0.085` | **`+0.586 / +0.324`** | `0.518` (`224 ms`) | **`90s`** |
| `conv_resnet_jepa` (Dreamer/MuZero) | `105,176` (`105K`) | `0.81 / 0.63 / 0.07 / -1.00` | `0.51 / -0.10` | `+0.156 / -0.176` | `+0.096 / -0.311` | `0.456` (`789 ms`) | `565s` |
| `lehami_jepa` (2026 Symplectic) | `19,232` (`19.2K`) | `0.62 / -0.13 / -4.55 / -19.34` | `0.10 / -5.20` | `-0.253 / -4.473` | `+0.081 / -3.410` | `0.454` (`999 ms`) | `538s` |
| `vit_jepa` (V-JEPA Patch Transf.) | `83,728` (`83.7K`) | `0.75 / 0.39 / -0.40 / -1.01` | `0.33 / -0.43` | `+0.426 / -0.137` | `+0.213 / -0.187` | `0.827` (fail) | `283s` |

- **7.5× better data efficiency:** Trained on only **40 episodes**, `zerobulk_advect` (`H=10 Pos R² = 0.66–0.67`, rising to **`0.740 ± 0.064`** in the simplified Pure 16-ch BFECC ablation!) beats `105K` `ConvResNet_JEPA` trained on **300 episodes** (`0.63`) with **22× fewer params** and **5.3×–6.3× faster training**.
- **25% tighter MPC goal control (`0.342` 2-seed; `0.390 ± 0.040` 3-seed Pure 16-ch BFECC vs `0.454`)** at **4×–5× faster planning** (`200 ms` vs `789–999 ms`).
- **4×–7× higher zero-shot OOD physical tracking** on unseen 3-puck scenes (`+0.575–0.605`) and unseen `24×24` arenas (`+0.704 ± 0.185` Pure 16-ch BFECC vs `ConvResNet` `+0.096`).
- **3-Seed Surgical Ablation (`results/jepa/jepa_ablation_summary.png`):** Removing *any* of `Lucas–Kanade` (`MPC → 0.838`), `AgentGate` (`0.526`), `RayLookahead` (`0.495`), or `BFECC+Clamp` (`0.469`) degrades control below `ConvResNet`/`LeHami`; meanwhile, dropping the hard-coded 8/4/4 channel split (`No_MultiFieldSplit`, pure 16-ch BFECC) strictly **improves every metric** and cuts MPC seed variance by **4.5×** (`±0.040`).
- **Real `64×64` RGB PushT Manipulation V2 — `ZeroBulkRigidSE2` ([`docs/PUSHT_JEPA_REPORT.md`](docs/PUSHT_JEPA_REPORT.md), `results/pusht/pusht_v2_jepa_showdown.png`):** Adding 0-param Median Background Split + exact 0-param 2D **SE(2) Rigid-Body Torque Projection** (`5.3K` params, **`0` spatial bulk**; `6.1K` with `+144dw`) **beats `105K` `ConvResNet` at EVERY rollout horizon** (`H=10/15/25: +0.437 / +0.381 / +0.247` (`0` sp) and **`+0.447 / +0.432 / +0.381`** (`+144dw`) vs `ConvResNet` `+0.431 / +0.258 / +0.082` — **`4.6×` higher at `H=25`**, `2.4×` lower MSE, `3.2×` faster training!), sweeps **Low-Data `35ep` #1 at every horizon** (`+0.346 / +0.364 / +0.344` vs `ConvResNet` `+0.289 / +0.094 / -0.322`), and matches `105K` `ConvResNet` on live `gym-pusht` visual CEM-MPC (`+12.1 px` vs `+12.4 px`) at **`2.2×` faster planning** (`393 ms` vs `863 ms`).

---

## Pillar 2: Zero-Spatial-Bulk Randers–Finsler Hamilton–Jacobi Planning (`ZeroBulk-HJ`)

Full 5-pillar controlled A/B report: [`docs/HJ_ZEROBULK_AB_REPORT.md`](docs/HJ_ZEROBULK_AB_REPORT.md).

Extending ZeroBulk from sensing and forward dynamics into **optimal planning & control**, [`zerobulk/core/hj_solver.py`](zerobulk/core/hj_solver.py) pairs a `0`-parameter **Randers–Finsler Hamilton–Jacobi PDE Bulk** ($\|\nabla T(\mathbf{x})\| - \boldsymbol{\beta}(\mathbf{x})\cdot\nabla T(\mathbf{x}) = s(\mathbf{x})$) and an **exact $O(N)$ single-pass topological implicit adjoint** (zero BPTT, $O(1)$ memory, `torch.autograd.gradcheck`-verified) with a `1×1` pointwise boundary (`1.7K–2.2K` params = `3.2–4.4 KB fp16`, **`0` learned spatial parameters**):

![ZeroBulk-HJ 5-Pillar Summary](results/hj_zerobulk/hj_zerobulk_summary.png)

| Benchmark Pillar (Zero Cost-Map Labels) | ZeroBulk-HJ (`0` Spatial Bulk) | Best Learned-Bulk Baseline | Key Result |
| :--- | :---: | :---: | :--- |
| **Anisotropic Wind + Elevation** ($d(A,B)\neq d(B,A)$) | **`79.7%`** ID / **`78.1%`** `32²` / **`55.0%`** `64²` (`2.2K`p) | `Neural-A*` (`44K`): `18.8%` / `31.2%` / `15.0%` | **`4.2×` ID, `3.7×` OOD**; recovers hidden drift `cos = 0.66→0.84` |
| **Low-Data 20-Map Textured Terrain** (Equal-Mean RGB) | **`54.7%`** ID (`ρ=0.865`) / **`30.0%`** `64²` (`1.8K`p) | `Neural-A*` (`44K`): `34.4%` (`ρ=0.612`) / `20.0%` | **`24×` smaller**, beats `Neural-A*`, crushes `VIN`/`GPPN`/`ViT` (`0–1.6%`) |
| **8-Shot Winter/Night + 12% Dead Pixels** | **`17.9%`** Opt5 (`47.8%` gap, `32²` `ρ=0.608`, `952 ms`) | `Neural-A*`: `12.5%` (`73.8%` gap, `ρ=0.315`, `1.4s`) | Better OOD transfer & faster adaptation under harsh drift |
| **Unified `0`-Param `Advect + HJ` Moving Hazards** | **`76.0%`** `16²` (`4` haz) / **`88.0%`** `24²` (`9` haz) (**`0` params!**) | `Reactive APF`: `52%` (`48%` crash); `MPC-CEM`: `32%` | **`4×` fewer collisions** than APF, **`2.75×` higher success** than CEM |
| **Non-Markov Key–Door (`2`-Sheet Fiber Bundle)** | **`98.3%`** ID / **`70.0%`** `32²` / **`33.3%`** `64²` (`0%` crash, `1.7K`p) | `GPPN` (`38K`): `31.7%` / `27.5%` / `0.0%` (`67%` crash) | Lifts single-sheet `0%` honest failure to `98.3%` with `0` spatial params |

*(Honest boundary condition: on abundant `80`-map isotropic textured terrain at `64×64`/`96×96`, `43.7K` `Neural-A*` outperforms fixed `3×3` invariants `45%/25%` vs `20%/0%` by sharpening 1-pixel cliff boundaries, despite `ZeroBulk-HJ` achieving the #1 hidden cost correlation `ρ = 0.897`.)*

---

## Pillar 3: Real-Time Wave, Cable-PDE & Neuromorphic Sensing (10 High-Impact Domains)

Full controlled reports: [`docs/NEUROCLIFFORD_AB_REPORT.md`](docs/NEUROCLIFFORD_AB_REPORT.md), [`docs/MULTIDOMAIN_BENCHMARK_REPORT.md`](docs/MULTIDOMAIN_BENCHMARK_REPORT.md), and full 106-subject PhysioNet audit in [`results/physionet_109_results.json`](results/physionet_109_results.json).

![Full 106-Subject PhysioNet EEG Benchmark](results/physionet_109_summary.png)

![ZeroBulk Multi-Domain Summary](results/multidomain_summary.png)

| Domain | Real Data / Physics Engine | ZeroBulk (`0` Bulk) | Baseline | Streaming CPU |
| :--- | :--- | :---: | :---: | :---: |
| **Neurotech (EEG BCI)** | **Real Full PhysioNet** 64-ch (**106 humans, 4,768 trials**, 3 seeds) | `66.8%` Clean / **`62.4%` Cap-Drift** (`1.79 KB`, $p=2.9\times 10^{-7}$) | `EEGNet-8,2`: **`70.7%`** Clean / `57.6%` Drift (`4.07 KB`) | **`123 µs`** |
| **Biocomputing (2D MEA)** | `16×16` FitzHugh–Nagumo Cortical Tissue (V2 `+div(s·v)`) | **`87.0%`** Cls / `r=0.972` Fcst (`1.2–3.6 KB`) | `CNN-2D`: `100%` / `r=0.995` (`154 KB`) | **`147 µs`** |
| **Prosthetic EMG** | **Real** UCI #481 8-ch Myo Armband (6 gestures, unseen subj) | **`77.0%`** (`4.0 KB`) | `CNN-1D`: `81.0%` (`66.4 KB`, 16.6× bigger) | **`120 µs`** |
| **Robotic Tactile Skin** | `16×16` 3-Axis Elastomer Slip & CW/CCW Chirality | **`100.0%`** Clean & Shift (`3.6 KB`) | `CNN-2D`: `100.0%` (`95.3 KB`, 26.7× bigger) | **`263 µs`** |
| **RF Phased-Array Radar** | `16`-Antenna Complex I/Q Micro-Doppler (Low-SNR) | **`100.0%`** Clean & Low-SNR (`4.1 KB`) | `CNN-1D`: `100.0%` / `99.4%` (`65.3 KB`) | **`147 µs`** |
| **Seismology Array** | `12×12` 2D Elastic P-Wave (div) / S-Wave (curl) + Azimuth | **`99.2%`** P/S, **`R²=0.980`** Azim (`3.0 KB`) | `CNN-2D`: `100.0%`, `R²=0.993` (`101.4 KB`) | **`237 µs`** |
| **HH Neuron Surrogate** | True 16-Compartment Active Hodgkin–Huxley Cable PDE | **`r=0.427`**, `1.35 KB` (**`2.3×` vs HH**) | `CNN-1D`: `r=0.358` (`21.2 KB`, 15.7× bigger) | `34.5 ms / 80ms` |
| **Cardiac AFib Rotors** | `8×8` Aliev–Panfilov Cardiac PDE (Sinus/Focal/CW/CCW) | **`96.2%`** (`3.6 KB`) | `CNN-2D`: `100.0%` (`82.9 KB`, 23× bigger) | **`236 µs`** |
| **Tokamak Fusion MHD** | `16`-Coil Mirnov Toroidal Ring (Tearing / Locked Disruption) | **`100.0%`** (`3.5 KB`) | `CNN-1D`: `100.0%` (`64.1 KB`, 18.3× bigger) | **`139 µs`** |
| **Portable Ultrasound** | `16`-Element 2D Acoustic FDTD Single-Shot Speckle Echo | `R²=-0.92` *(single-shot speckle limit)* | `CNN-1D`: `R²=-0.05` (`63.4 KB`) | **`139 µs`** |
| **Neuromorphic Silicon** | Int16 Q3.12 Fixed-Point + Event-Driven AER Spiking Core | **`12.05 KB` SRAM**, **`r=0.999998`** vs FP32 | **`72.8%` MACs saved** on sparse spikes | **`568 µs`** |

---

## Repository Structure

```text
zerobulk/
  core/
    advection_2d.py        # 0-bulk BFECC Semi-Lagrangian Advection + Lucas-Kanade + SE(2) Torque JEPA
    hj_solver.py           # 0-bulk Randers-Finsler HJ PDE + exact O(N) implicit adjoint + 2-sheet & 2+1D spacetime HJ
    clifford_2d.py         # 0-bulk 2+1D Clifford-Dirac wave core, impedance inpaint, NumPy kernel
    clifford_1d.py         # 0-bulk 1+1D linear/ring & complex I/Q Clifford core + ToF gates
    neuromorphic.py        # Int16 Q3.12 fixed-point core, AER event-driven core, Cable-PDE surrogate
  data/
    edf_reader.py          # Pure-Python EDF+ reader & PhysioNet 64-ch EEG 10-10 cortical mapper
    mea_biocomputing.py    # 16x16 FitzHugh-Nagumo MEA traveling-wave & 6-hr drift simulator
  domains/
    world_model_physics.py # Continuous 2D controlled elastic multi-body + collision-ripple engine
    pusht_env.py           # Official gym-pusht (pymunk) 64x64 RGB dataset & Chroma-PatchAE JEPA wrapper
    hj_envs.py             # 5-pillar textured, anisotropic wind/slope, Winter shift, moving-hazard & Key-Door envs
    emg_prosthetics.py     # Real UCI #481 8-ch forearm EMG armband loader
    tactile_skin.py        # 16x16 3-axis elastomer tactile slip & rotational chirality
    wave_imaging.py        # 2D acoustic FDTD handheld 16-element ultrasound probe
    rf_radar.py            # 16-element complex I/Q phased-array micro-Doppler radar
    seismology.py          # 12x12 2D elastic P-wave (div) / S-wave (curl) seismic array
    neuron_surrogate.py    # True 16-compartment active Hodgkin-Huxley cable PDE solver
    extra_wave_domains.py  # Cardiac Aliev-Panfilov AFib rotors & Tokamak 16-coil MHD ring
  models/
    clifford_pde.py        # Neurotech A/B baselines (EEGNet, CNN, Transformer, LoopedConv)
    jepa_baselines.py      # JEPA A/B baselines (ViT_JEPA, ConvResNet_JEPA, LeHami_JEPA)
    hj_planners.py         # ZeroBulk-HJ, 2-Sheet HJ & Neural-A*/VIN/GPPN/Highway-VIN/ViT baselines
  analysis/
    symbolic_collapse.py   # D4 & Clifford-Dirac basis R^2 zero-shot weight collapse audit
scripts/
  run_neuroclifford_study.py
  run_physionet_109_benchmark.py
  run_mea_v2_ablation.py
  run_multidomain_benchmarks.py
  run_jepa_zerobulk_study.py
  run_jepa_advect_showdown.py
  run_jepa_ablation_study.py
  run_pusht_jepa_showdown.py
  run_pusht_v2_showdown.py
  run_hj_zerobulk_study.py
tests/
  test_zerobulk.py
  test_multidomain.py
  test_advection_jepa.py
  test_pusht_jepa.py
  test_hj_zerobulk.py
```

## Quickstart

```bash
# 1. Run all unit tests (Wave, Cable, Int16, AER, BFECC, Lucas-Kanade, SE(2) Torque, PushT, Randers-Finsler HJ gradcheck)
pytest -v tests/

# 2. Run full 109-subject PhysioNet EEG benchmark (auto-downloads EDF files) & 2D MEA suite
python -u scripts/run_physionet_109_benchmark.py
python -u scripts/run_neuroclifford_study.py

# 3. Run the 8-domain physical & neuromorphic suite (auto-downloads real UCI #481 EMG)
python -u scripts/run_multidomain_benchmarks.py

# 4. Run the Semi-Lagrangian JEPA World Model, PushT V2 SE(2), and 5-Pillar ZeroBulk-HJ studies
python -u scripts/run_jepa_advect_showdown.py
python -u scripts/run_jepa_ablation_study.py
python -u scripts/run_pusht_v2_showdown.py
python -u scripts/run_hj_zerobulk_study.py
```

## Citation

If you use ZeroBulk or its benchmarks in your research, please cite:

```bibtex
@software{lewis2026zerobulk,
  author       = {Lewis, Laeron},
  title        = {{ZeroBulk: Zero-Bulk-Parameter Physics Cores for Real-Time Sensing, JEPA World Models, and Hamilton-Jacobi Planning}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v0.1.5},
  doi          = {10.5281/zenodo.25522843},
  url          = {https://doi.org/10.5281/zenodo.25522843}
}
```
