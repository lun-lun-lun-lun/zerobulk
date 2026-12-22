"""Controlled 5-Pillar A/B Study: Zero-Spatial-Bulk Randers-Finsler Hamilton-Jacobi Planning (hj_zerobulk).

Runs all 5 pillars head-to-head on identical data, losses, and rollout protocols:
  - Pillar 1A/1B: Anti-Shortcut Textured Terrain (Standard 120 maps & Low-Data 24 maps)
                  Train 16x16 ONLY -> Zero-Shot OOD 32x32, 64x64, 96x96 + Cost Recovery + Latency
  - Pillar 2:     Anisotropic Randers-Finsler Elevation + Wind/Current Worlds (d(A,B) != d(B,A))
                  Train 16x16 ONLY -> Zero-Shot OOD 32x32 & 64x64 + Drift Cosine Recovery
  - Pillar 3:     Few-Shot Winter/Night Biome + 12% Dead-Pixel Sensor Shift (8-Shot Adaptation)
  - Pillar 4:     Unified 0-Param ZeroBulk-Advect + ZeroBulk-HJ Dynamic Moving-Obstacle Control
                  ID 16x16 (4 hazards) & Zero-Shot OOD 24x24 (9 hazards) vs Static-Eikonal / MPC-CEM / APF
  - Pillar 5A/5B: Symbolic VIN 3x3 Kernel Collapse Audit + Non-Markov Key-Door Honest Failure & 2-Sheet Lift

Saves full JSON to results/hj_zerobulk/study_results.json and multi-panel figure to
results/hj_zerobulk/hj_zerobulk_summary.png.
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zerobulk.domains.hj_envs import (
    DynamicHazardArena,
    KeyDoorSample,
    PlanningSample,
    evaluate_path_cost,
    generate_anisotropic_dataset,
    generate_keydoor_dataset,
    generate_textured_terrain_dataset,
)
from zerobulk.models.hj_planners import (
    GPPNPlanner,
    HighwayVINPlanner,
    NeuralAStarPlanner,
    VINPlanner,
    ViTPlanner,
    ZeroBulkHJPlanner,
    ZeroBulkTwoSheetHJPlanner,
    compute_trajectory_loss,
    count_parameters,
    rollout_policy,
)
from zerobulk.core.hj_solver import OFFSETS_8, solve_randers_finsler_hj, solve_spacetime_hj
from zerobulk.core.advection_2d import bfecc_advect_clamped, lucas_kanade_flow_0param


RESULTS_DIR = ROOT / "results" / "hj_zerobulk"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# Training & Evaluation Helpers
# =============================================================================

def train_planner(
    model: nn.Module,
    train_data: List[PlanningSample],
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 3e-3,
    ioc_weight: float = 0.25,
    seed: int = 0,
) -> float:
    """Train any planner strictly from (obs, goal, expert_trajectory) — NO cost supervision!"""
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
    n = len(train_data)
    rng = np.random.default_rng(seed + 1000)

    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            idxs = perm[i : i + batch_size]
            batch = [train_data[int(j)] for j in idxs]
            obs = torch.from_numpy(np.stack([s.obs for s in batch]))
            goals = torch.tensor([s.goal_rc for s in batch], dtype=torch.long)
            paths = [s.expert_path for s in batch]
            acts = [s.expert_actions for s in batch]

            opt.zero_grad(set_to_none=True)
            out = model(obs, goals)
            loss = compute_trajectory_loss(model, out, paths, acts, ioc_weight=ioc_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    return float(time.perf_counter() - t0)


@torch.no_grad()
def evaluate_planner(
    model: nn.Module,
    test_data: List[PlanningSample],
    batch_size: int = 16,
) -> Dict[str, float]:
    """Evaluate reach rate, strict <=5% optimality, suboptimality gap, cost/drift recovery, latency."""
    model.eval()
    n = len(test_data)
    reached_cnt = 0
    opt5_cnt = 0
    subopt_gaps: List[float] = []
    penalized_gaps: List[float] = []
    cost_rhos: List[float] = []
    beta_cosines: List[float] = []

    latencies_ms: List[float] = []
    for i in range(0, n, batch_size):
        batch = test_data[i : i + batch_size]
        obs = torch.from_numpy(np.stack([s.obs for s in batch]))
        goals = torch.tensor([s.goal_rc for s in batch], dtype=torch.long)

        t0 = time.perf_counter()
        out = model(obs, goals)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / len(batch)
        latencies_ms.append(dt_ms)

        logits = out["action_logits"]
        pred_s = out.get("slowness", None)
        pred_b = out.get("beta", None)

        for b, sample in enumerate(batch):
            max_steps = 3 * len(sample.expert_path) + 16
            path, reached = rollout_policy(logits[b], sample.start_rc, sample.goal_rc, max_steps=max_steps)
            if reached:
                reached_cnt += 1
                p_cost = evaluate_path_cost(path, sample.true_slowness, sample.true_beta)
                gap_pct = max(0.0, (p_cost / max(sample.opt_cost, 1e-6) - 1.0) * 100.0)
                subopt_gaps.append(gap_pct)
                penalized_gaps.append(min(gap_pct, 200.0))
                if p_cost <= 1.05 * sample.opt_cost + 1e-4:
                    opt5_cnt += 1
            else:
                penalized_gaps.append(200.0)

            if pred_s is not None:
                ps = pred_s[b].cpu().numpy().ravel()
                ts = sample.true_slowness.ravel()
                rho = spearmanr(ps, ts).statistic
                if np.isfinite(rho):
                    cost_rhos.append(float(rho))

            if pred_b is not None and sample.true_beta is not None:
                pb = pred_b[b].cpu().numpy()       # (2, H, W)
                tb = sample.true_beta              # (2, H, W)
                # Measure alignment where true drift is non-trivial
                tmag = np.sqrt(tb[0] ** 2 + tb[1] ** 2)
                mask = tmag > 0.15
                if mask.any():
                    dot = pb[0, mask] * tb[0, mask] + pb[1, mask] * tb[1, mask]
                    pmag = np.sqrt(pb[0, mask] ** 2 + pb[1, mask] ** 2) + 1e-6
                    cos = float(np.mean(dot / (pmag * tmag[mask])))
                    beta_cosines.append(cos)

    return {
        "reach_pct": 100.0 * reached_cnt / max(n, 1),
        "opt5_pct": 100.0 * opt5_cnt / max(n, 1),
        "subopt_reached_pct": float(np.mean(subopt_gaps)) if subopt_gaps else 200.0,
        "subopt_all_pct": float(np.mean(penalized_gaps)) if penalized_gaps else 200.0,
        "cost_spearman": float(np.mean(cost_rhos)) if cost_rhos else float("nan"),
        "beta_cosine": float(np.mean(beta_cosines)) if beta_cosines else float("nan"),
        "ms_per_map": float(np.mean(latencies_ms)),
    }


def make_model(name: str, in_channels: int) -> nn.Module:
    if name == "zerobulk_hj":
        return ZeroBulkHJPlanner(in_channels, hidden_dim=24, anisotropic=True, use_invariants=True)
    if name == "zerobulk_eikonal_iso":
        return ZeroBulkHJPlanner(in_channels, hidden_dim=24, anisotropic=False, use_invariants=True)
    if name == "zerobulk_pixel_only":
        return ZeroBulkHJPlanner(in_channels, hidden_dim=24, anisotropic=False, use_invariants=False)
    if name == "neural_astar":
        return NeuralAStarPlanner(in_channels, base_ch=28, n_blocks=3)
    if name == "vin":
        return VINPlanner(in_channels, hidden_ch=36, q_ch=16, k_train=16)
    if name == "gppn":
        return GPPNPlanner(in_channels, hidden_ch=24, k_train=16)
    if name == "highway_vin":
        return HighwayVINPlanner(in_channels, hidden_ch=24, k_train=16)
    if name == "vit_planner":
        return ViTPlanner(in_channels, d_model=48, n_heads=4, n_layers=3, patch_size=2)
    raise ValueError(f"Unknown model {name}")


def aggregate_seed_dicts(seed_results: List[Dict[str, float]]) -> Dict[str, float]:
    keys = seed_results[0].keys()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [d[k] for d in seed_results if not (isinstance(d[k], float) and math.isnan(d[k]))]
        if vals:
            out[k] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals))
        else:
            out[k] = float("nan")
            out[f"{k}_std"] = float("nan")
    return out


# =============================================================================
# Pillar 1 & 3: Anti-Shortcut Textured Terrain + Low-Data + 8-Shot Sensor Shift
# =============================================================================

def run_pillar1_and_3(seeds: Tuple[int, ...] = (0, 1)) -> Tuple[Dict, Dict, Dict, Dict]:
    print("\n" + "=" * 78)
    print("PILLAR 1: Anti-Shortcut Textured Terrain (16x16 -> 32x32 / 64x64 / 96x96 OOD)")
    print("=" * 78)

    train_std = generate_textured_terrain_dataset(80, grid_size=16, seed=101)
    train_low = train_std[:20]
    test_16 = generate_textured_terrain_dataset(32, grid_size=16, seed=201)
    test_32 = generate_textured_terrain_dataset(16, grid_size=32, seed=202)
    test_64 = generate_textured_terrain_dataset(10, grid_size=64, seed=203)
    test_96 = generate_textured_terrain_dataset(6, grid_size=96, seed=204)

    # Pillar 3 shifted biome datasets
    shift_cal = generate_textured_terrain_dataset(8, grid_size=16, seed=301, sensor_shift=True)
    shift_test_16 = generate_textured_terrain_dataset(28, grid_size=16, seed=302, sensor_shift=True)
    shift_test_32 = generate_textured_terrain_dataset(14, grid_size=32, seed=303, sensor_shift=True)

    model_names = [
        "zerobulk_hj",
        "zerobulk_eikonal_iso",
        "zerobulk_pixel_only",
        "neural_astar",
        "vin",
        "gppn",
        "highway_vin",
        "vit_planner",
    ]

    p1_std: Dict[str, Dict] = {}
    p1_low: Dict[str, Dict] = {}
    p3_shift: Dict[str, Dict] = {}
    saved_vins: List[VINPlanner] = []

    for name in model_names:
        seed_16, seed_32, seed_64, seed_96 = [], [], [], []
        seed_low_16, seed_low_64 = [], []
        seed_zs16, seed_cal16, seed_cal32, cal_times = [], [], [], []
        train_times = []
        p_info = None

        for sd in seeds:
            # --- 1A: Standard 80-map training ---
            m = make_model(name, in_channels=3)
            p_info = count_parameters(m)
            lr = 4e-3 if name.startswith("zerobulk") or name == "neural_astar" else 3e-3
            t_tr = train_planner(m, train_std, epochs=28, batch_size=16, lr=lr, seed=sd)
            train_times.append(t_tr)

            r16 = evaluate_planner(m, test_16)
            r32 = evaluate_planner(m, test_32, batch_size=8)
            r64 = evaluate_planner(m, test_64, batch_size=4)
            r96 = evaluate_planner(m, test_96, batch_size=2)
            seed_16.append(r16)
            seed_32.append(r32)
            seed_64.append(r64)
            seed_96.append(r96)

            if name == "vin":
                saved_vins.append(copy.deepcopy(m))

            # --- Pillar 3: Winter/Night + 12% Dead Pixel 8-Shot Calibration ---
            if name in ("zerobulk_hj", "zerobulk_eikonal_iso", "neural_astar", "vin", "gppn", "highway_vin"):
                r_zs = evaluate_planner(m, shift_test_16)
                seed_zs16.append(r_zs)
                m_cal = copy.deepcopy(m)
                cal_lr = 7e-3 if name.startswith("zerobulk") else 2e-3
                t_cal = train_planner(m_cal, shift_cal, epochs=24, batch_size=8, lr=cal_lr, seed=sd + 50)
                cal_times.append(t_cal * 1000.0)
                seed_cal16.append(evaluate_planner(m_cal, shift_test_16))
                seed_cal32.append(evaluate_planner(m_cal, shift_test_32, batch_size=8))

            # --- 1B: Low-Data 20-map training ---
            if name != "zerobulk_pixel_only":
                m_low = make_model(name, in_channels=3)
                train_planner(m_low, train_low, epochs=38, batch_size=10, lr=lr, seed=sd + 10)
                seed_low_16.append(evaluate_planner(m_low, test_16))
                seed_low_64.append(evaluate_planner(m_low, test_64, batch_size=4))

        p1_std[name] = {
            "params": p_info,
            "train_s": float(np.mean(train_times)),
            "id_16": aggregate_seed_dicts(seed_16),
            "ood_32": aggregate_seed_dicts(seed_32),
            "ood_64": aggregate_seed_dicts(seed_64),
            "ood_96": aggregate_seed_dicts(seed_96),
        }
        print(
            f"[P1-Std] {name:20s} | params={p_info['total']:6d} (sp={p_info['spatial']:6d}) | "
            f"16x16 Opt5={p1_std[name]['id_16']['opt5_pct']:5.1f}% | "
            f"32x32={p1_std[name]['ood_32']['opt5_pct']:5.1f}% | "
            f"64x64={p1_std[name]['ood_64']['opt5_pct']:5.1f}% | "
            f"96x96={p1_std[name]['ood_96']['opt5_pct']:5.1f}% | "
            f"rho={p1_std[name]['id_16']['cost_spearman']:.3f}"
        )

        if seed_low_16:
            p1_low[name] = {
                "params": p_info,
                "id_16": aggregate_seed_dicts(seed_low_16),
                "ood_64": aggregate_seed_dicts(seed_low_64),
            }
            print(
                f"[P1-Low24] {name:18s} | 16x16 Opt5={p1_low[name]['id_16']['opt5_pct']:5.1f}% "
                f"(Reach={p1_low[name]['id_16']['reach_pct']:5.1f}%) | "
                f"64x64 OOD Opt5={p1_low[name]['ood_64']['opt5_pct']:5.1f}% "
                f"(Gap={p1_low[name]['ood_64']['subopt_all_pct']:5.1f}%)"
            )

        if seed_cal16:
            p3_shift[name] = {
                "params": p_info,
                "zs_16": aggregate_seed_dicts(seed_zs16),
                "cal8_16": aggregate_seed_dicts(seed_cal16),
                "cal8_32": aggregate_seed_dicts(seed_cal32),
                "cal_ms": float(np.mean(cal_times)),
            }
            print(
                f"[P3-Shift8] {name:17s} | ZS-16={p3_shift[name]['zs_16']['opt5_pct']:5.1f}% -> "
                f"8-Shot-16={p3_shift[name]['cal8_16']['opt5_pct']:5.1f}% | "
                f"8-Shot-32 OOD={p3_shift[name]['cal8_32']['opt5_pct']:5.1f}% | "
                f"CalTime={p3_shift[name]['cal_ms']:.0f} ms"
            )

    # --- Pillar 5A: Symbolic Collapse Audit on Trained VIN 3x3 Transition Kernels ---
    p5a_audit = run_pillar5a_vin_audit(saved_vins, test_16, test_64)
    return p1_std, p1_low, p3_shift, p5a_audit


# =============================================================================
# Pillar 2: Anisotropic Randers-Finsler Elevation + Wind/Current Worlds
# =============================================================================

def run_pillar2_anisotropic(seeds: Tuple[int, ...] = (0, 1)) -> Dict:
    print("\n" + "=" * 78)
    print("PILLAR 2: Anisotropic Randers-Finsler Worlds (Elevation Slopes + Wind/Currents)")
    print("=" * 78)

    train_aniso = generate_anisotropic_dataset(80, grid_size=16, seed=401)
    test_16 = generate_anisotropic_dataset(32, grid_size=16, seed=402)
    test_32 = generate_anisotropic_dataset(16, grid_size=32, seed=403)
    test_64 = generate_anisotropic_dataset(10, grid_size=64, seed=404)

    # Quantify true environmental asymmetry d(A->B) vs d(B->A) on test_16
    asym_ratios = []
    for s in test_16:
        s_t = torch.from_numpy(s.true_slowness[None])
        b_t = torch.from_numpy(s.true_beta[None])
        with torch.no_grad():
            T_rev, _, _ = solve_randers_finsler_hj(
                s_t, torch.tensor([[s.start_rc[0], s.start_rc[1]]]), beta=b_t, stencil="8"
            )
        rev_cost = float(T_rev[0, s.goal_rc[0], s.goal_rc[1]])
        asym_ratios.append(max(s.opt_cost / max(rev_cost, 1e-6), rev_cost / max(s.opt_cost, 1e-6)))
    print(f"Environment true directional asymmetry max(d(A,B)/d(B,A)) mean = {np.mean(asym_ratios):.2f}x (max {np.max(asym_ratios):.2f}x)")

    model_names = [
        "zerobulk_hj",
        "zerobulk_eikonal_iso",
        "neural_astar",
        "vin",
        "gppn",
        "highway_vin",
        "vit_planner",
    ]
    results: Dict[str, Dict] = {"env_asymmetry_mean": float(np.mean(asym_ratios))}

    for name in model_names:
        s16, s32, s64, times = [], [], [], []
        p_info = None
        for sd in seeds:
            m = make_model(name, in_channels=4)
            p_info = count_parameters(m)
            lr = 4e-3 if name.startswith("zerobulk") or name == "neural_astar" else 3e-3
            t_tr = train_planner(m, train_aniso, epochs=28, batch_size=16, lr=lr, seed=sd + 20)
            times.append(t_tr)
            s16.append(evaluate_planner(m, test_16))
            s32.append(evaluate_planner(m, test_32, batch_size=8))
            s64.append(evaluate_planner(m, test_64, batch_size=4))

        results[name] = {
            "params": p_info,
            "train_s": float(np.mean(times)),
            "id_16": aggregate_seed_dicts(s16),
            "ood_32": aggregate_seed_dicts(s32),
            "ood_64": aggregate_seed_dicts(s64),
        }
        print(
            f"[P2-Aniso] {name:20s} | params={p_info['total']:6d} (sp={p_info['spatial']:6d}) | "
            f"16x16 Opt5={results[name]['id_16']['opt5_pct']:5.1f}% (Gap={results[name]['id_16']['subopt_all_pct']:5.1f}%) | "
            f"32x32={results[name]['ood_32']['opt5_pct']:5.1f}% | "
            f"64x64={results[name]['ood_64']['opt5_pct']:5.1f}% | "
            f"beta_cos={results[name]['id_16']['beta_cosine']:.3f}"
        )

    return results


# =============================================================================
# Pillar 4: Unified 0-Param ZeroBulk-Advect + ZeroBulk-HJ Dynamic Control
# =============================================================================

def _forecast_hazards_bfecc(prev_haz: np.ndarray, curr_haz: np.ndarray, horizon: int) -> torch.Tensor:
    """0-parameter Lucas-Kanade optical flow + 2nd-order clamped BFECC hazard forecast."""
    z_prev = torch.from_numpy(prev_haz[None, None].astype(np.float32))
    z_curr = torch.from_numpy(curr_haz[None, None].astype(np.float32))
    vel = lucas_kanade_flow_0param(z_prev, z_curr, reg=0.05)  # (1, 2, H, W) [vx, vy]
    # Clamp optical flow to physically plausible speed (<1.5 cell/step)
    vel = vel.clamp(-1.5, 1.5)

    seq = [z_curr[0, 0]]
    cur = z_curr
    v_cur = vel
    for _ in range(horizon - 1):
        cur = bfecc_advect_clamped(cur, v_cur)
        v_cur = bfecc_advect_clamped(v_cur, v_cur)
        seq.append(cur[0, 0])
    return torch.stack(seq, dim=0)  # (horizon, H, W)


def _control_zerobulk_advect_hj(obs: Dict[str, np.ndarray], horizon: int = 15) -> np.ndarray:
    # Forecast 15 real dt=0.5 frames, then stride by 2 (and take max over each 2-frame pair!)
    # so 1 grid step (1.0 cell) aligns EXACTLY with 2 real dt=0.5 steps (1.0 cell agent motion)!
    haz_fine = _forecast_hazards_bfecc(obs["prev_haz"], obs["curr_haz"], horizon=horizon)
    haz_aligned = torch.stack(
        [haz_fine[0]] + [torch.maximum(haz_fine[2 * k - 1], haz_fine[2 * k]) for k in range(1, (horizon + 1) // 2)],
        dim=0,
    )
    static_t = torch.from_numpy(obs["static"].astype(np.float32))
    gy, gx = int(round(float(obs["goal_pos"][0]))), int(round(float(obs["goal_pos"][1])))
    _, steer = solve_spacetime_hj(
        haz_aligned, goal_rc=(gy, gx), static_obs=static_t,
        hazard_weight=110.0, static_weight=160.0, step_cost=1.0, wait_cost=1.15,
    )
    ay = int(np.clip(round(float(obs["agent_pos"][0])), 0, steer.shape[1] - 1))
    ax = int(np.clip(round(float(obs["agent_pos"][1])), 0, steer.shape[2] - 1))
    v = np.array([float(steer[0, ay, ax]), float(steer[1, ay, ax])], dtype=np.float32)
    d_goal = obs["goal_pos"] - obs["agent_pos"]
    if float(np.linalg.norm(d_goal)) < 1.8:
        v = d_goal / max(float(np.linalg.norm(d_goal)), 1e-6)
    return v


def _control_static_eikonal(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """Ablation: instantaneous 2D Eikonal using curr_haz only (ignores hazard velocity!)."""
    H, W = obs["curr_haz"].shape
    s = 1.0 + 45.0 * obs["curr_haz"] + 80.0 * obs["static"]
    s_t = torch.from_numpy(s[None].astype(np.float32))
    gy, gx = int(round(float(obs["goal_pos"][0]))), int(round(float(obs["goal_pos"][1])))
    T, _, _ = solve_randers_finsler_hj(s_t, torch.tensor([[gy, gx]]), beta=None, stencil="8")
    tp = F.pad(T.unsqueeze(1), (1, 1, 1, 1), mode="replicate")[0, 0]
    ay = int(np.clip(round(float(obs["agent_pos"][0])), 0, H - 1))
    ax = int(np.clip(round(float(obs["agent_pos"][1])), 0, W - 1))
    gy_grad = 0.5 * float(tp[ay + 2, ax + 1] - tp[ay, ax + 1])
    gx_grad = 0.5 * float(tp[ay + 1, ax + 2] - tp[ay + 1, ax])
    v = np.array([-gy_grad, -gx_grad], dtype=np.float32)
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-6)


def _control_mpc_cem(
    obs: Dict[str, np.ndarray],
    rng: np.random.Generator,
    horizon: int = 8,
    n_samples: int = 64,
    n_iters: int = 3,
) -> np.ndarray:
    """Sampling-based CEM MPC shooting using the EXACT SAME 0-param BFECC forecast."""
    haz_seq = _forecast_hazards_bfecc(obs["prev_haz"], obs["curr_haz"], horizon=horizon).numpy()
    stat = obs["static"]
    H, W = stat.shape
    ag0 = obs["agent_pos"]
    gl = obs["goal_pos"]

    mean = np.zeros((horizon, 2), dtype=np.float32)
    # Warm-start mean toward goal
    d0 = gl - ag0
    d0 = d0 / max(float(np.linalg.norm(d0)), 1e-6)
    mean[:] = d0[None] * 0.8
    std = np.ones((horizon, 2), dtype=np.float32) * 0.7

    for _ in range(n_iters):
        acts = rng.normal(mean[None], std[None], size=(n_samples, horizon, 2)).astype(np.float32)
        norms = np.linalg.norm(acts, axis=-1, keepdims=True)
        acts = np.where(norms > 1.0, acts / np.maximum(norms, 1e-6), acts)

        pos = np.repeat(ag0[None], n_samples, axis=0)
        costs = np.zeros(n_samples, dtype=np.float32)
        for t in range(horizon):
            pos = np.clip(pos + acts[:, t] * 0.5, 0.5, H - 1.5)
            ry = np.clip(np.round(pos[:, 0]).astype(np.int64), 0, H - 1)
            rx = np.clip(np.round(pos[:, 1]).astype(np.int64), 0, W - 1)
            costs += 45.0 * haz_seq[t, ry, rx] + 80.0 * stat[ry, rx]
        costs += 2.5 * np.linalg.norm(pos - gl[None], axis=1)
        elite = np.argsort(costs)[: max(8, n_samples // 8)]
        mean = acts[elite].mean(axis=0)
        std = acts[elite].std(axis=0) + 0.15

    return mean[0]


def _control_reactive_potential(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """Classical local Artificial Potential Field controller."""
    H, W = obs["curr_haz"].shape
    ag = obs["agent_pos"]
    gl = obs["goal_pos"]
    d = gl - ag
    f_att = d / max(float(np.linalg.norm(d)), 1e-6)

    # Repulsive gradient from local hazard + static occupancy
    occ = obs["curr_haz"] + 1.5 * obs["static"]
    ay = int(np.clip(round(float(ag[0])), 1, H - 2))
    ax = int(np.clip(round(float(ag[1])), 1, W - 2))
    gy = 0.5 * (occ[ay + 1, ax] - occ[ay - 1, ax])
    gx = 0.5 * (occ[ay, ax + 1] - occ[ay, ax - 1])
    v = f_att - 3.5 * np.array([gy, gx], dtype=np.float32)
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-6)


def run_pillar4_dynamic_control() -> Dict:
    print("\n" + "=" * 78)
    print("PILLAR 4: Unified 0-Param ZeroBulk-Advect + ZeroBulk-HJ Dynamic Control")
    print("=" * 78)

    regimes = [
        ("id_16x16_4haz", dict(grid_size=16, n_hazards=4, n_pillars=2, max_steps=65, n_eps=25)),
        ("ood_24x24_9haz", dict(grid_size=24, n_hazards=9, n_pillars=4, max_steps=100, n_eps=25)),
    ]
    controllers = ["zerobulk_advect_hj", "static_eikonal", "mpc_cem_bfecc", "reactive_potential"]
    out: Dict[str, Dict] = {}

    for reg_name, cfg in regimes:
        out[reg_name] = {}
        for ctrl in controllers:
            clean_success = 0
            reach_any = 0
            coll_eps = 0
            steps_list = []
            lat_ms = []
            cem_rng = np.random.default_rng(777)

            for ep in range(cfg["n_eps"]):
                arena = DynamicHazardArena(
                    grid_size=cfg["grid_size"],
                    n_hazards=cfg["n_hazards"],
                    n_pillars=cfg["n_pillars"],
                    seed=1000 + ep,
                )
                obs = arena.get_obs()
                had_coll = False
                reached = False
                st_used = cfg["max_steps"]
                for step in range(cfg["max_steps"]):
                    t0 = time.perf_counter()
                    if ctrl == "zerobulk_advect_hj":
                        act = _control_zerobulk_advect_hj(obs, horizon=15)
                    elif ctrl == "static_eikonal":
                        act = _control_static_eikonal(obs)
                    elif ctrl == "mpc_cem_bfecc":
                        act = _control_mpc_cem(obs, cem_rng, horizon=8, n_samples=64, n_iters=3)
                    else:
                        act = _control_reactive_potential(obs)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)

                    obs, r_flag, c_flag = arena.step(act)
                    if c_flag:
                        had_coll = True
                    if r_flag:
                        reached = True
                        st_used = step + 1
                        break

                if reached:
                    reach_any += 1
                    steps_list.append(st_used)
                if had_coll:
                    coll_eps += 1
                if reached and not had_coll:
                    clean_success += 1

            res = {
                "clean_success_pct": 100.0 * clean_success / cfg["n_eps"],
                "reach_pct": 100.0 * reach_any / cfg["n_eps"],
                "collision_pct": 100.0 * coll_eps / cfg["n_eps"],
                "mean_steps": float(np.mean(steps_list)) if steps_list else float(cfg["max_steps"]),
                "ms_per_step": float(np.median(lat_ms)),
            }
            out[reg_name][ctrl] = res
            print(
                f"[P4-{reg_name}] {ctrl:20s} | CleanSuccess={res['clean_success_pct']:5.1f}% | "
                f"Collision={res['collision_pct']:5.1f}% | Reach={res['reach_pct']:5.1f}% | "
                f"Latency={res['ms_per_step']:.2f} ms/step"
            )
    return out


# =============================================================================
# Pillar 5A: Symbolic Collapse Audit on Trained VIN 3x3 Transition Kernels
# =============================================================================

def _project_d4_isotropic(k3x3: torch.Tensor) -> torch.Tensor:
    """Project (..., 3, 3) filters onto exact 3-DoF D_4 symmetric isotropic stencil."""
    out = torch.zeros_like(k3x3)
    center = k3x3[..., 1, 1]
    card = 0.25 * (k3x3[..., 0, 1] + k3x3[..., 2, 1] + k3x3[..., 1, 0] + k3x3[..., 1, 2])
    diag = 0.25 * (k3x3[..., 0, 0] + k3x3[..., 0, 2] + k3x3[..., 2, 0] + k3x3[..., 2, 2])
    out[..., 1, 1] = center
    out[..., 0, 1] = out[..., 2, 1] = out[..., 1, 0] = out[..., 1, 2] = card
    out[..., 0, 0] = out[..., 0, 2] = out[..., 2, 0] = out[..., 2, 2] = diag
    return out


def run_pillar5a_vin_audit(
    saved_vins: List[VINPlanner],
    test_16: List[PlanningSample],
    test_64: List[PlanningSample],
) -> Dict:
    print("\n" + "=" * 78)
    print("PILLAR 5A: Symbolic Collapse Audit on Trained VIN 3x3 Transition Kernels")
    print("=" * 78)

    r2_d4_list = []
    base_16_list, proj_16_list = [], []
    base_64_list, proj_64_list = [], []

    for vin in saved_vins:
        w = vin.transition_conv.weight.detach()  # (q_ch, 2, 3, 3)
        w_d4 = _project_d4_isotropic(w)
        r2 = float(1.0 - ((w - w_d4) ** 2).sum().item() / max((w ** 2).sum().item(), 1e-8))
        r2_d4_list.append(r2)

        base_16_list.append(evaluate_planner(vin, test_16))
        base_64_list.append(evaluate_planner(vin, test_64, batch_size=4))

        vin_d4 = copy.deepcopy(vin)
        with torch.no_grad():
            vin_d4.transition_conv.weight.copy_(w_d4)
        proj_16_list.append(evaluate_planner(vin_d4, test_16))
        proj_64_list.append(evaluate_planner(vin_d4, test_64, batch_size=4))

    res = {
        "d4_energy_r2": float(np.mean(r2_d4_list)),
        "base_16": aggregate_seed_dicts(base_16_list),
        "d4_16": aggregate_seed_dicts(proj_16_list),
        "base_64": aggregate_seed_dicts(base_64_list),
        "d4_64": aggregate_seed_dicts(proj_64_list),
    }
    print(
        f"[P5A-VIN Audit] D4 Energy R^2={res['d4_energy_r2']:.4f} | "
        f"16x16 Reach: {res['base_16']['reach_pct']:.1f}% -> {res['d4_16']['reach_pct']:.1f}% | "
        f"64x64 OOD Reach: {res['base_64']['reach_pct']:.1f}% -> {res['d4_64']['reach_pct']:.1f}%"
    )
    return res


# =============================================================================
# Pillar 5B: Honest Failure Mode & 2-Sheet Fiber-Bundle Lift (Key-Door)
# =============================================================================

def _eval_keydoor_single_sheet(model: nn.Module, ds: List[KeyDoorSample]) -> Dict[str, float]:
    """Evaluate single-sheet planner on Key-Door: MUST touch key before passing door to goal!"""
    model.eval()
    strict_ok = 0
    door_crash = 0
    for s in ds:
        obs = torch.from_numpy(s.obs[None])
        g = torch.tensor([[s.goal_rc[0], s.goal_rc[1]]], dtype=torch.long)
        with torch.no_grad():
            logits = model(obs, g)["action_logits"][0].cpu().numpy()
        H, W = s.obs.shape[1], s.obs.shape[2]
        r, c = s.start_rc
        has_key = False
        visited = {(r, c)}
        max_steps = 4 * (H + W)
        ok = False
        for _ in range(max_steps):
            if (r, c) == s.key_rc:
                has_key = True
            if (r, c) == s.goal_rc and has_key:
                ok = True
                break
            scores = logits[:, r, c]
            order = scores.argsort()[::-1]
            nxt = None
            fb = None
            for a in order:
                oy, ox = OFFSETS_8[int(a)]
                nr, nc = r + oy, c + ox
                if 0 <= nr < H and 0 <= nc < W:
                    if fb is None:
                        fb = (nr, nc)
                    if (nr, nc) not in visited:
                        nxt = (nr, nc)
                        break
            nxt = nxt if nxt is not None else fb
            if nxt is None:
                break
            # Enforce locked door physics: cannot enter door without key!
            if nxt == s.door_rc and not has_key:
                door_crash += 1
                break
            # Enforce wall physics
            if s.obs[0, nxt[0], nxt[1]] > 0.5:
                break
            r, c = nxt
            visited.add((r, c))
            if (r, c) == s.key_rc:
                has_key = True
            if (r, c) == s.goal_rc and has_key:
                ok = True
                break
        if ok:
            strict_ok += 1
    return {
        "strict_success_pct": 100.0 * strict_ok / max(len(ds), 1),
        "locked_door_crash_pct": 100.0 * door_crash / max(len(ds), 1),
    }


def _eval_keydoor_two_sheet(model: ZeroBulkTwoSheetHJPlanner, ds: List[KeyDoorSample]) -> Dict[str, float]:
    """Evaluate 2-sheet fiber-bundle HJ planner: uses sheet-0 logits until key, sheet-1 after!"""
    model.eval()
    strict_ok = 0
    door_crash = 0
    for s in ds:
        obs = torch.from_numpy(s.obs[None])
        g = torch.tensor([[s.goal_rc[0], s.goal_rc[1]]], dtype=torch.long)
        with torch.no_grad():
            out = model(obs, g)
        l0 = out["logits0"][0].cpu().numpy()
        l1 = out["logits1"][0].cpu().numpy()
        H, W = s.obs.shape[1], s.obs.shape[2]
        r, c = s.start_rc
        has_key = False
        visited0 = {(r, c)}
        visited1 = set()
        max_steps = 4 * (H + W)
        ok = False
        for _ in range(max_steps):
            if (r, c) == s.key_rc:
                has_key = True
                visited1.add((r, c))
            if (r, c) == s.goal_rc and has_key:
                ok = True
                break
            logits = l1 if has_key else l0
            vis = visited1 if has_key else visited0
            scores = logits[:, r, c]
            order = scores.argsort()[::-1]
            nxt = None
            fb = None
            for a in order:
                oy, ox = OFFSETS_8[int(a)]
                nr, nc = r + oy, c + ox
                if 0 <= nr < H and 0 <= nc < W:
                    if fb is None:
                        fb = (nr, nc)
                    if (nr, nc) not in vis:
                        nxt = (nr, nc)
                        break
            nxt = nxt if nxt is not None else fb
            if nxt is None:
                break
            if nxt == s.door_rc and not has_key:
                door_crash += 1
                break
            if s.obs[0, nxt[0], nxt[1]] > 0.5:
                break
            r, c = nxt
            vis.add((r, c))
            if (r, c) == s.key_rc:
                has_key = True
                visited1.add((r, c))
            if (r, c) == s.goal_rc and has_key:
                ok = True
                break
        if ok:
            strict_ok += 1
    return {
        "strict_success_pct": 100.0 * strict_ok / max(len(ds), 1),
        "locked_door_crash_pct": 100.0 * door_crash / max(len(ds), 1),
    }


def run_pillar5b_keydoor(seeds: Tuple[int, ...] = (0, 1)) -> Dict:
    print("\n" + "=" * 78)
    print("PILLAR 5B: Non-Markov Key-Door Honest Failure Mode -> 2-Sheet Fiber-Bundle Lift")
    print("=" * 78)

    train_kd = generate_keydoor_dataset(60, grid_size=16, seed=501)
    test_16 = generate_keydoor_dataset(30, grid_size=16, seed=502)
    test_32 = generate_keydoor_dataset(20, grid_size=32, seed=503)
    test_64 = generate_keydoor_dataset(12, grid_size=64, seed=504)

    # Convert train_kd into combined trajectories for single-sheet baselines
    train_single = [
        PlanningSample(
            obs=s.obs,
            start_rc=s.start_rc,
            goal_rc=s.goal_rc,
            expert_path=s.path_sheet0 + s.path_sheet1[1:],
            expert_actions=s.actions_sheet0 + s.actions_sheet1,
            true_slowness=np.ones_like(s.obs[0]),
            true_beta=None,
            opt_cost=1.0,
        )
        for s in train_kd
    ]

    results: Dict[str, Dict] = {}

    # 1. Single-sheet baselines (honest failure mode!)
    for name in ("zerobulk_single_sheet", "neural_astar_single", "gppn_single"):
        s16, s32, s64 = [], [], []
        p_info = None
        for sd in seeds:
            if name == "zerobulk_single_sheet":
                m = ZeroBulkHJPlanner(4, hidden_dim=24, anisotropic=False, scales=(1.0,))
            elif name == "neural_astar_single":
                m = NeuralAStarPlanner(4, base_ch=28, n_blocks=3)
            else:
                m = GPPNPlanner(4, hidden_ch=24, k_train=16)
            p_info = count_parameters(m)
            train_planner(m, train_single, epochs=24, batch_size=12, lr=3e-3, ioc_weight=0.0, seed=sd)
            s16.append(_eval_keydoor_single_sheet(m, test_16))
            s32.append(_eval_keydoor_single_sheet(m, test_32))
            s64.append(_eval_keydoor_single_sheet(m, test_64))
        results[name] = {
            "params": p_info,
            "id_16": aggregate_seed_dicts(s16),
            "ood_32": aggregate_seed_dicts(s32),
            "ood_64": aggregate_seed_dicts(s64),
        }
        print(
            f"[P5B-KeyDoor] {name:22s} | params={p_info['total']:5d} (sp={p_info['spatial']:5d}) | "
            f"16x16={results[name]['id_16']['strict_success_pct']:5.1f}% | "
            f"32x32={results[name]['ood_32']['strict_success_pct']:5.1f}% | "
            f"64x64={results[name]['ood_64']['strict_success_pct']:5.1f}%"
        )

    # 2. 0-spatial-param 2-Sheet Fiber-Bundle HJ Lift!
    s16, s32, s64 = [], [], []
    p_info = None
    for sd in seeds:
        set_seed(sd)
        m2 = ZeroBulkTwoSheetHJPlanner(in_channels=4, hidden_dim=24, scales=(0.65,))
        p_info = count_parameters(m2)
        opt = torch.optim.AdamW(m2.parameters(), lr=6e-3, weight_decay=1e-4)
        rng = np.random.default_rng(sd + 900)
        m2.train()
        for ep in range(36):
            perm = rng.permutation(len(train_kd))
            for i in range(0, len(train_kd), 12):
                batch = [train_kd[int(j)] for j in perm[i : i + 12]]
                obs = torch.from_numpy(np.stack([s.obs for s in batch]))
                goals = torch.tensor([s.goal_rc for s in batch], dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                out = m2(obs, goals)
                losses = []
                for b, s in enumerate(batch):
                    # Sheet-0 expert actions (start -> key)
                    if len(s.actions_sheet0) > 0:
                        r0 = torch.tensor([p[0] for p in s.path_sheet0[:-1]], dtype=torch.long)
                        c0 = torch.tensor([p[1] for p in s.path_sheet0[:-1]], dtype=torch.long)
                        a0 = torch.tensor(s.actions_sheet0, dtype=torch.long)
                        losses.append(F.cross_entropy(out["logits0"][b, :, r0, c0].T, a0))
                    # Sheet-1 expert actions (key -> door -> goal)
                    if len(s.actions_sheet1) > 0:
                        r1 = torch.tensor([p[0] for p in s.path_sheet1[:-1]], dtype=torch.long)
                        c1 = torch.tensor([p[1] for p in s.path_sheet1[:-1]], dtype=torch.long)
                        a1 = torch.tensor(s.actions_sheet1, dtype=torch.long)
                        losses.append(F.cross_entropy(out["logits1"][b, :, r1, c1].T, a1))
                # Encourage sparse fiber-bundle transitions (only true key cells should have low jump cost!)
                sparse_jump_reg = 0.01 * F.relu(8.0 - torch.log(out["key_jump"]).mean())
                loss = torch.stack(losses).mean() + sparse_jump_reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m2.parameters(), 2.0)
                opt.step()

        s16.append(_eval_keydoor_two_sheet(m2, test_16))
        s32.append(_eval_keydoor_two_sheet(m2, test_32))
        s64.append(_eval_keydoor_two_sheet(m2, test_64))

    results["zerobulk_2sheet_hj"] = {
        "params": p_info,
        "id_16": aggregate_seed_dicts(s16),
        "ood_32": aggregate_seed_dicts(s32),
        "ood_64": aggregate_seed_dicts(s64),
    }
    print(
        f"[P5B-KeyDoor] {'zerobulk_2sheet_hj':22s} | params={p_info['total']:5d} (sp={p_info['spatial']:5d}) | "
        f"16x16={results['zerobulk_2sheet_hj']['id_16']['strict_success_pct']:5.1f}% | "
        f"32x32={results['zerobulk_2sheet_hj']['ood_32']['strict_success_pct']:5.1f}% | "
        f"64x64={results['zerobulk_2sheet_hj']['ood_64']['strict_success_pct']:5.1f}%"
    )
    return results


# =============================================================================
# Plotting Summary Figure (4-Panel Publication Figure)
# =============================================================================

def make_summary_plot(all_res: Dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=160)
    fig.suptitle(
        "ZeroBulk-HJ: 0-Spatial-Bulk Randers–Finsler Hamilton–Jacobi Planning vs. SOTA",
        fontsize=14, fontweight="bold", y=0.98,
    )

    # Panel A: Pillar 1 Zero-Shot OOD Scaling (16x16 -> 32x32 -> 64x64 -> 96x96)
    ax = axes[0, 0]
    p1 = all_res["pillar1_std"]
    grids = ["id_16", "ood_32", "ood_64", "ood_96"]
    x_lbl = ["16×16\n(ID)", "32×32\n(4× OOD)", "64×64\n(16× OOD)", "96×96\n(36× OOD)"]
    nastar_sp_k = p1["neural_astar"]["params"]["spatial"] / 1000.0
    zbhj_tot_k = p1["zerobulk_hj"]["params"]["total"] / 1000.0
    plot_models = [
        ("zerobulk_hj", f"ZeroBulk-HJ (0 sp, {zbhj_tot_k:.1f}K)", "#0072B2", "-o", 2.6),
        ("zerobulk_eikonal_iso", "ZeroBulk-Eikonal (0 sp)", "#56B4E9", "--s", 2.0),
        ("neural_astar", f"Neural-A* ({nastar_sp_k:.0f}K sp)", "#E69F00", "-^", 2.2),
        ("zerobulk_pixel_only", "ZB-PixelOnly (no inv)", "#999999", ":x", 1.8),
        ("highway_vin", "Highway-VIN", "#009E73", "-d", 1.9),
        ("gppn", "GPPN", "#CC79A7", "-v", 1.8),
        ("vin", "VIN", "#D55E00", "--P", 1.7),
        ("vit_planner", "ViT-Planner", "#663399", ":*", 1.6),
    ]
    xs = np.arange(len(grids))
    for key, lbl, col, sty, lw in plot_models:
        if key not in p1:
            continue
        ys = [p1[key][g]["opt5_pct"] for g in grids]
        ax.plot(xs, ys, sty, color=col, linewidth=lw, markersize=6, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_lbl)
    ax.set_ylim(-3, 105)
    ax.set_ylabel("Strict Near-Optimal Path Rate (≤5% Cost, %)")
    ax.set_title("A. Pillar 1: Anti-Shortcut Textured Terrain (Zero-Shot OOD Scaling)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2)

    # Panel B: Pillar 2 Anisotropic Randers-Finsler Worlds (16x16 & 64x64 OOD)
    ax = axes[0, 1]
    p2 = all_res["pillar2_anisotropic"]
    p2_keys = ["zerobulk_hj", "zerobulk_eikonal_iso", "neural_astar", "highway_vin", "gppn", "vin", "vit_planner"]
    p2_lbls = ["ZB-HJ\n(0 sp)", "ZB-Iso\n(0 sp)", f"Neural-A*\n({nastar_sp_k:.0f}K sp)", "Hwy-VIN", "GPPN", "VIN", "ViT"]
    x2 = np.arange(len(p2_keys))
    w = 0.36
    y16 = [p2[k]["id_16"]["opt5_pct"] for k in p2_keys]
    y64 = [p2[k]["ood_64"]["opt5_pct"] for k in p2_keys]
    ax.bar(x2 - w / 2, y16, width=w, label="16×16 ID", color="#0072B2", alpha=0.88)
    ax.bar(x2 + w / 2, y64, width=w, label="64×64 Zero-Shot OOD", color="#E69F00", alpha=0.88)
    for i in range(len(x2)):
        ax.text(x2[i] - w / 2, y16[i] + 1.5, f"{y16[i]:.0f}%", ha="center", fontsize=7.5)
        ax.text(x2[i] + w / 2, y64[i] + 1.5, f"{y64[i]:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(p2_lbls, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Strict Near-Optimal Path Rate (≤5% Cost, %)")
    ax.set_title("B. Pillar 2: Anisotropic Elevation + Wind Worlds (d(A,B) ≠ d(B,A))")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel C: Pillar 3 8-Shot Biome Shift (32x32 OOD) + Pillar 1B Low-Data (24 maps)
    ax = axes[1, 0]
    p3 = all_res["pillar3_shift8"]
    p1l = all_res["pillar1_low24"]
    k3 = ["zerobulk_hj", "zerobulk_eikonal_iso", "neural_astar", "highway_vin", "gppn", "vin"]
    l3 = ["ZB-HJ\n(0 sp)", "ZB-Iso\n(0 sp)", f"Neural-A*\n({nastar_sp_k:.0f}K sp)", "Hwy-VIN", "GPPN", "VIN"]
    x3 = np.arange(len(k3))
    y_low64 = [p1l[k]["ood_64"]["opt5_pct"] for k in k3]
    y_cal32 = [p3[k]["cal8_32"]["opt5_pct"] for k in k3]
    ax.bar(x3 - w / 2, y_low64, width=w, label="Low-Data (20 maps) → 64×64 OOD", color="#009E73", alpha=0.88)
    ax.bar(x3 + w / 2, y_cal32, width=w, label="8-Shot Winter+12%Dead → 32×32 OOD", color="#CC79A7", alpha=0.88)
    for i in range(len(x3)):
        ax.text(x3[i] - w / 2, y_low64[i] + 1.5, f"{y_low64[i]:.0f}%", ha="center", fontsize=7.5)
        ax.text(x3[i] + w / 2, y_cal32[i] + 1.5, f"{y_cal32[i]:.0f}%", ha="center", fontsize=7.5)
    ax.set_xticks(x3)
    ax.set_xticklabels(l3, fontsize=8.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Strict Near-Optimal Path Rate (≤5% Cost, %)")
    ax.set_title("C. Low-Data Sample Efficiency (20 maps) & 8-Shot Sensor-Shift Calibration")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel D: Pillar 4 Dynamic Moving Obstacles + Pillar 5B Key-Door 2-Sheet Lift
    ax = axes[1, 1]
    p4 = all_res["pillar4_dynamic"]
    p5b = all_res["pillar5b_keydoor"]
    bars_lbl = [
        "Advect+HJ\n(ID 16×16)", "Static-Eik\n(ID 16×16)", "MPC-CEM\n(ID 16×16)",
        "Advect+HJ\n(OOD 24×24)", "Static-Eik\n(OOD 24×24)", "MPC-CEM\n(OOD 24×24)",
        "KD 1-Sheet\n(64×64)", "KD 2-Sheet\n(64×64)",
    ]
    bars_val = [
        p4["id_16x16_4haz"]["zerobulk_advect_hj"]["clean_success_pct"],
        p4["id_16x16_4haz"]["static_eikonal"]["clean_success_pct"],
        p4["id_16x16_4haz"]["mpc_cem_bfecc"]["clean_success_pct"],
        p4["ood_24x24_9haz"]["zerobulk_advect_hj"]["clean_success_pct"],
        p4["ood_24x24_9haz"]["static_eikonal"]["clean_success_pct"],
        p4["ood_24x24_9haz"]["mpc_cem_bfecc"]["clean_success_pct"],
        p5b["zerobulk_single_sheet"]["ood_64"]["strict_success_pct"],
        p5b["zerobulk_2sheet_hj"]["ood_64"]["strict_success_pct"],
    ]
    bars_col = ["#0072B2", "#999999", "#E69F00", "#0072B2", "#999999", "#E69F00", "#D55E00", "#009E73"]
    x4 = np.arange(len(bars_lbl))
    ax.bar(x4, bars_val, color=bars_col, alpha=0.88)
    for i, v in enumerate(bars_val):
        ax.text(x4[i], v + 1.5, f"{v:.0f}%", ha="center", fontsize=7.5)
    ax.axvline(5.5, color="black", linestyle="--", alpha=0.4)
    ax.set_xticks(x4)
    ax.set_xticklabels(bars_lbl, fontsize=7.2)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Strict Task Success (%)")
    ax.set_title("D. Pillar 4 (Dynamic Hazards) & Pillar 5B (Key-Door 2-Sheet Lift 64×64)")
    ax.grid(True, axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = RESULTS_DIR / "hj_zerobulk_summary.png"
    plt.savefig(out_png)
    plt.close(fig)
    print(f"\nSaved summary figure -> {out_png}")


def main() -> None:
    torch.set_num_threads(4)
    t_start = time.perf_counter()
    seeds = (0, 1)

    p1_std, p1_low, p3_shift, p5a_audit = run_pillar1_and_3(seeds=seeds)
    p2_aniso = run_pillar2_anisotropic(seeds=seeds)
    p4_dyn = run_pillar4_dynamic_control()
    p5b_kd = run_pillar5b_keydoor(seeds=seeds)

    all_res = {
        "pillar1_std": p1_std,
        "pillar1_low24": p1_low,
        "pillar2_anisotropic": p2_aniso,
        "pillar3_shift8": p3_shift,
        "pillar4_dynamic": p4_dyn,
        "pillar5a_vin_audit": p5a_audit,
        "pillar5b_keydoor": p5b_kd,
        "total_runtime_s": float(time.perf_counter() - t_start),
    }

    out_json = RESULTS_DIR / "study_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved full JSON results -> {out_json} (total runtime: {all_res['total_runtime_s']:.1f}s)")

    make_summary_plot(all_res)


if __name__ == "__main__":
    main()
