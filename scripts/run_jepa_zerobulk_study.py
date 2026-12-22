"""Controlled JEPA / World Model A/B Study (jepa_zerobulk).

Compares 5 spatial JEPA world-model predictors under IDENTICAL conditions
(same encoder, EMA target, VICReg anti-collapse, K=4 rollout loss, data, steps):
  1. vit_jepa                 (V-JEPA / I-JEPA spatial patch Transformer)
  2. conv_resnet_jepa         (Dreamer / MuZero 2D Residual ConvNet + FiLM)
  3. lehami_jepa              (2026 SOTA Symplectic Port-Hamiltonian Leapfrog)
  4. learned_clifford_jepa    (Learned Clifford-Dirac PDE bulk + 1x1 boundary)
  5. zerobulk_symplectic_jepa (0 SPATIAL BULK PARAMS + tiny 1x1 local boundary)

Tests:
  1. Long-horizon open-loop rollout (H = 1, 5, 10, 20, 40 steps — 10x training K!)
     measured by BOTH target latent cosine/MSE AND frozen linear physical position R^2/MSE
  2. Latent rollout collapse audit (Participation Ratio H = 1 -> 40)
  3. Low-data sample efficiency (40 episodes vs 300 episodes)
  4. Zero-shot OOD generalization:
     - 4A: 3 pucks + 4 obstacles (trained on 1 puck + 2 obstacles)
     - 4B: 24x24 grid resolution (trained strictly on 16x16!)
  5. Downstream receding-horizon MPC planning (steering agent to goal) & CPU rollout latency
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge

from zerobulk.domains.world_model_physics import ContinuousPhysicsWorld, generate_physics_episodes
from zerobulk.models.jepa_baselines import UnifiedJEPAWorldModel

RESULTS_DIR = ROOT / "results" / "jepa"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALL_ARCHS = [
    "vit_jepa",
    "conv_resnet_jepa",
    "lehami_jepa",
    "learned_clifford_jepa",
    "zerobulk_symplectic_jepa",
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# Frozen Linear Kinematic Probe (Verifies Real Physical Grounding of Latents)
# =============================================================================

def _latent_to_spatial_probe_features(z: torch.Tensor) -> np.ndarray:
    """Resolution-invariant spatial coordinate summary from latent z: (N, C, H, W).

    Computes per-channel softmax-weighted (y, x) center of mass in [-1, 1] plus
    channel mean & std -> (N, 4*C) features. Works identically at 16x16 AND 24x24!
    """
    N, C, H, W = z.shape
    yy = torch.linspace(-1.0, 1.0, H, device=z.device, dtype=z.dtype).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=z.device, dtype=z.dtype).view(1, 1, 1, W)
    # Soft spatial attention weights over (H, W) per channel
    w = F.softmax(z.reshape(N, C, H * W) * 2.0, dim=-1).view(N, C, H, W)
    cy = (w * yy).sum(dim=(2, 3))
    cx = (w * xx).sum(dim=(2, 3))
    mu = z.mean(dim=(2, 3))
    sd = z.std(dim=(2, 3))
    return torch.cat([cy, cx, mu, sd], dim=1).detach().cpu().numpy()


@torch.no_grad()
def fit_frozen_kinematic_probe(
    model: UnifiedJEPAWorldModel, data: Dict[str, np.ndarray], max_frames: int = 1200
) -> Tuple[Ridge, float]:
    """Fit a frozen Ridge linear probe from target_encoder(frame) -> true agent (y, x)."""
    model.eval()
    frames = data["frames"]  # (E, T, 4, H, W)
    kin = data["kin"]        # (E, T, 4) -> [y, x, vy, vx]
    E, T = frames.shape[:2]
    rng = np.random.default_rng(0)
    e_idx = rng.integers(0, E, size=max_frames)
    t_idx = rng.integers(0, T, size=max_frames)
    x_sel = torch.from_numpy(frames[e_idx, t_idx])
    y_pos = kin[e_idx, t_idx, :2]  # true normalized (y, x) in [-1, 1]

    feats = []
    for i in range(0, max_frames, 128):
        z = model.target_encoder(x_sel[i : i + 128])
        feats.append(_latent_to_spatial_probe_features(z))
    X_feat = np.concatenate(feats, axis=0)
    probe = Ridge(alpha=1.0).fit(X_feat, y_pos)
    r2 = float(probe.score(X_feat, y_pos))
    return probe, r2


def participation_ratio(z: torch.Tensor) -> float:
    """Effective rank / Participation Ratio of channel covariance across batch & space."""
    # z: (N, C, H, W) -> (N*H*W, C)
    flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]).detach().cpu().numpy().astype(np.float64)
    flat = flat - flat.mean(axis=0, keepdims=True)
    cov = (flat.T @ flat) / max(1, len(flat) - 1)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    s1 = eigvals.sum()
    s2 = (eigvals ** 2).sum()
    return float((s1 * s1) / (s2 + 1e-12))


# =============================================================================
# Training & Long-Horizon Rollout Evaluation
# =============================================================================

def train_jepa_model(
    arch: str,
    train_data: Dict[str, np.ndarray],
    steps: int = 400,
    batch_size: int = 32,
    rollout_k: int = 4,
    lr: float = 2.5e-3,
    seed: int = 0,
) -> Tuple[UnifiedJEPAWorldModel, float]:
    set_seed(seed)
    rng = np.random.default_rng(seed * 997 + 13)
    m = UnifiedJEPAWorldModel(arch=arch, latent_ch=16, action_dim=2, train_grid=16)
    opt = torch.optim.AdamW(
        list(m.encoder.parameters()) + list(m.predictor.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    frames = train_data["frames"]   # (E, T, 4, H, W)
    actions = train_data["actions"] # (E, T-1, 2)
    E, T = frames.shape[:2]
    max_t0 = T - (rollout_k + 2)

    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        e_idx = rng.integers(0, E, size=batch_size)
        t_idx = rng.integers(0, max_t0, size=batch_size)
        fb = torch.from_numpy(np.stack([frames[e, t : t + rollout_k + 2] for e, t in zip(e_idx, t_idx)]))
        ab = torch.from_numpy(np.stack([actions[e, t + 1 : t + 1 + rollout_k] for e, t in zip(e_idx, t_idx)]))

        opt.zero_grad()
        loss, _ = m.jepa_loss(fb, ab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
        m.update_ema(momentum=0.99)
        sched.step()

    return m, time.perf_counter() - t0


@torch.no_grad()
def evaluate_rollouts(
    model: UnifiedJEPAWorldModel,
    probe: Ridge,
    eval_data: Dict[str, np.ndarray],
    horizons: List[int] = [1, 5, 10, 20, 40],
) -> Dict[str, object]:
    """Evaluate open-loop imagined rollouts from t=1 up to max(horizons) steps."""
    model.eval()
    frames = torch.from_numpy(eval_data["frames"])   # (N, T, 4, H, W)
    actions = torch.from_numpy(eval_data["actions"]) # (N, T-1, 2)
    kin = eval_data["kin"]                           # (N, T, 4)
    max_h = max(horizons)

    z_prev = model.encoder(frames[:, 0])
    z_cur = model.encoder(frames[:, 1])
    preds = model.rollout(z_prev, z_cur, actions[:, 1 : 1 + max_h])  # (N, max_h, C, H, W)

    # Also compute true target encoder latents at each horizon
    by_h: Dict[str, Dict[str, float]] = {}
    for h in horizons:
        z_hat = preds[:, h - 1]
        z_true = model.target_encoder(frames[:, 1 + h])

        # Normalized MSE & Cosine similarity in latent space
        mse = float(F.mse_loss(z_hat, z_true).item())
        cos = float(
            F.cosine_similarity(z_hat.flatten(1), z_true.flatten(1), dim=1).mean().item()
        )
        # Participation Ratio (collapse check!)
        pr_hat = participation_ratio(z_hat)
        pr_true = participation_ratio(z_true)

        # Frozen physical position probe decoded from IMAGINED latent z_hat!
        feat_hat = _latent_to_spatial_probe_features(z_hat)
        pos_pred = probe.predict(feat_hat)
        pos_true = kin[:, 1 + h, :2]
        pos_mse = float(np.mean((pos_pred - pos_true) ** 2))
        ss_tot = float(np.mean((pos_true - pos_true.mean(axis=0, keepdims=True)) ** 2)) + 1e-8
        pos_r2 = float(1.0 - pos_mse / ss_tot)

        by_h[str(h)] = {
            "latent_mse": round(mse, 4),
            "latent_cos": round(cos, 4),
            "pos_mse": round(pos_mse, 4),
            "pos_r2": round(pos_r2, 4),
            "pr_hat": round(pr_hat, 2),
            "pr_true": round(pr_true, 2),
        }
    return by_h


# =============================================================================
# Downstream Receding-Horizon Imagined-Rollout MPC Planning Benchmark
# =============================================================================

@torch.no_grad()
def evaluate_mpc_planning(
    model: UnifiedJEPAWorldModel,
    probe: Ridge,
    n_episodes: int = 12,
    plan_steps: int = 18,
    horizon: int = 8,
    n_candidates: int = 24,
) -> Dict[str, float]:
    """Steer the controlled agent to random target positions using ONLY imagined JEPA rollouts!"""
    model.eval()
    rng = np.random.default_rng(2026)
    final_dists = []
    plan_ms_list = []

    for ep in range(n_episodes):
        env = ContinuousPhysicsWorld(grid_size=16, n_pucks=1, n_obstacles=2, seed=5000 + ep)
        f0, k0 = env.reset(seed=5000 + ep)
        # Take 1 warmup zero-action step so we have (f_prev, f_cur)
        f1, k1 = env.step(np.zeros(2, dtype=np.float32))
        # Target goal position in normalized [-0.65, 0.65]^2 coordinates
        goal_norm = rng.uniform(-0.65, 0.65, size=2).astype(np.float32)

        f_prev, f_cur = f0, f1
        for _ in range(plan_steps):
            t0 = time.perf_counter()
            z_p = model.encoder(torch.from_numpy(f_prev).unsqueeze(0)).expand(n_candidates, -1, -1, -1)
            z_c = model.encoder(torch.from_numpy(f_cur).unsqueeze(0)).expand(n_candidates, -1, -1, -1)

            # Sample smooth candidate action trajectories: constant-force + slight jitter
            base_a = rng.uniform(-1.0, 1.0, size=(n_candidates, 1, 2)).astype(np.float32)
            noise = rng.normal(0.0, 0.25, size=(n_candidates, horizon, 2)).astype(np.float32)
            cand_a = np.clip(base_a + noise, -1.0, 1.0)
            roll = model.rollout(z_p, z_c, torch.from_numpy(cand_a))  # (C, H, D, 16, 16)

            # Score terminal imagined latent using frozen kinematic probe
            term_feats = _latent_to_spatial_probe_features(roll[:, -1])
            pred_pos = probe.predict(term_feats)  # (C, 2)
            dists = np.linalg.norm(pred_pos - goal_norm[None, :], axis=1)
            best_idx = int(np.argmin(dists))
            best_act = cand_a[best_idx, 0]
            plan_ms_list.append((time.perf_counter() - t0) * 1000.0)

            f_prev = f_cur
            f_cur, k_cur = env.step(best_act)

        final_dists.append(float(np.linalg.norm(k_cur[:2] - goal_norm)))

    return {
        "mean_final_dist": round(float(np.mean(final_dists)), 4),
        "plan_ms_per_step": round(float(np.mean(plan_ms_list)), 2),
    }


def evaluate_random_mpc_baseline(n_episodes: int = 12, plan_steps: int = 18) -> float:
    rng = np.random.default_rng(2026)
    dists = []
    for ep in range(n_episodes):
        env = ContinuousPhysicsWorld(grid_size=16, n_pucks=1, n_obstacles=2, seed=5000 + ep)
        env.reset(seed=5000 + ep)
        env.step(np.zeros(2, dtype=np.float32))
        goal_norm = rng.uniform(-0.65, 0.65, size=2).astype(np.float32)
        for _ in range(plan_steps):
            _, k_cur = env.step(rng.uniform(-1.0, 1.0, size=2).astype(np.float32))
        dists.append(float(np.linalg.norm(k_cur[:2] - goal_norm)))
    return round(float(np.mean(dists)), 4)


@torch.no_grad()
def benchmark_cpu_rollout_us(model: UnifiedJEPAWorldModel, grid_size: int = 16) -> float:
    model.eval()
    z0 = torch.randn(1, 16, grid_size, grid_size)
    z1 = torch.randn(1, 16, grid_size, grid_size)
    a1 = torch.randn(1, 2)
    st = model.predictor.init_state(z1, z0)
    for _ in range(25):
        _, st = model.predictor.step(st, a1)
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        _, st = model.predictor.step(st, a1)
    return round((time.perf_counter() - t0) * 1e6 / iters, 1)


# =============================================================================
# Summary Figure
# =============================================================================

def generate_summary_plots(results: Dict[str, object]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#3b4252")

    palette = {
        "vit_jepa": "#88c0d0",
        "conv_resnet_jepa": "#d08770",
        "lehami_jepa": "#b48ead",
        "learned_clifford_jepa": "#ebcb8b",
        "zerobulk_symplectic_jepa": "#a3be8c",
    }

    # Panel 1: Open-Loop Rollout Physical Position R^2 (H = 1, 5, 10, 20, 40)
    ax = axes[0, 0]
    std = results["standard_data_300ep"]
    hs = [1, 5, 10, 20, 40]
    for arch in ALL_ARCHS:
        vals = [std[arch]["id_rollout"][str(h)]["pos_r2"] for h in hs]
        ax.plot(hs, vals, "o-", linewidth=2.2, color=palette[arch], label=arch)
    ax.axvline(4.0, color="#d8dee9", linestyle=":", alpha=0.6, label="Training Horizon (K=4)")
    ax.axhline(0.0, color="#bf616a", linestyle="--", alpha=0.5)
    ax.set_xlabel("Open-Loop Imagined Rollout Horizon H (steps)", color="#e5e9f0")
    ax.set_ylabel("Frozen Probe Physical Position R^2 (higher = better)", color="#e5e9f0")
    ax.set_title("Test 1: Long-Horizon Rollout Physical Grounding (H=1->40)", color="#eceff4", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.2, 1.05)
    ax.grid(True, alpha=0.2, color="#d8dee9")
    ax.legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 2: Standard vs Low-Data (40 ep) vs OOD 24x24 & 3-Puck (H=10 Cos Sim)
    ax = axes[0, 1]
    low = results["low_data_40ep"]
    x2 = np.arange(len(ALL_ARCHS))
    id_c = [std[a]["id_rollout"]["10"]["latent_cos"] for a in ALL_ARCHS]
    low_c = [low[a]["id_rollout"]["10"]["latent_cos"] for a in ALL_ARCHS]
    ood_c = [std[a]["ood_3puck_rollout"]["10"]["latent_cos"] for a in ALL_ARCHS]
    g24_c = [std[a]["ood_24x24_rollout"]["10"]["latent_cos"] for a in ALL_ARCHS]
    w = 0.20
    ax.bar(x2 - 1.5 * w, id_c, w, label="ID 16x16 (300 ep)", color="#88c0d0")
    ax.bar(x2 - 0.5 * w, low_c, w, label="Low-Data (40 ep)", color="#a3be8c")
    ax.bar(x2 + 0.5 * w, ood_c, w, label="OOD 3-Puck+4-Obs", color="#ebcb8b")
    ax.bar(x2 + 1.5 * w, g24_c, w, label="OOD Zero-Shot 24x24", color="#b48ead")
    ax.set_xticks(x2)
    ax.set_xticklabels([a.replace("_jepa", "").replace("_", "\n") for a in ALL_ARCHS], fontsize=8, color="#e5e9f0")
    ax.set_ylabel("10-Step Rollout Target Cosine Sim", color="#e5e9f0")
    ax.set_title("Tests 3 & 4: Low-Data & Zero-Shot OOD Generalization (H=10)", color="#eceff4", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 3: Latent Collapse Audit (Participation Ratio H=1 -> 40)
    ax = axes[1, 0]
    for arch in ALL_ARCHS:
        prs = [std[arch]["id_rollout"][str(h)]["pr_hat"] for h in hs]
        ax.plot(hs, prs, "s-", linewidth=2, color=palette[arch], label=arch)
    ax.set_xlabel("Open-Loop Rollout Horizon H (steps)", color="#e5e9f0")
    ax.set_ylabel("Latent Effective Rank / Participation Ratio", color="#e5e9f0")
    ax.set_title("Test 2: Latent Collapse Audit (Phase-Space Volume)", color="#eceff4", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2, color="#d8dee9")
    ax.legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 4: Downstream MPC Planning Error vs Single-Step CPU Latency
    ax = axes[1, 1]
    rand_d = results["random_mpc_dist"]
    for arch in ALL_ARCHS:
        lat = std[arch]["rollout_step_us"]
        dist = std[arch]["mpc"]["mean_final_dist"]
        p_k = std[arch]["params"]["predictor_params"] / 1000.0
        ax.scatter(lat, dist, s=110 + p_k * 1.5, color=palette[arch], edgecolors="#eceff4", linewidth=1.2, zorder=5)
        ax.annotate(f"{arch.replace('_jepa','')}\n({p_k:.1f}K, {lat:.0f}us)", (lat, dist), textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#eceff4")
    ax.axhline(rand_d, color="#bf616a", linestyle="--", linewidth=1.2, label=f"Random Actions ({rand_d:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("Single-Step CPU Rollout Latency (us, Log Scale)", color="#e5e9f0")
    ax.set_ylabel("MPC Final Distance to Goal (lower = better)", color="#e5e9f0")
    ax.set_title("Test 5: Downstream Imagined MPC Control vs CPU Speed", color="#eceff4", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2, color="#d8dee9")
    ax.legend(fontsize=8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    plt.tight_layout()
    out_png = RESULTS_DIR / "jepa_zerobulk_ab_summary.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved JEPA summary figure -> {out_png}", flush=True)


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()

    print("Generating continuous 2D physics datasets (Train 300ep, Low-Data 40ep, Val ID, OOD 3-puck, OOD 24x24)...", flush=True)
    tr_full = generate_physics_episodes(300, ep_len=44, grid_size=16, n_pucks=1, n_obstacles=2, seed=101)
    tr_low = {k: v[:40].copy() for k, v in tr_full.items()}
    val_id = generate_physics_episodes(64, ep_len=44, grid_size=16, n_pucks=1, n_obstacles=2, seed=202)
    val_ood_3p = generate_physics_episodes(64, ep_len=44, grid_size=16, n_pucks=3, n_obstacles=4, seed=303)
    val_ood_24 = generate_physics_episodes(48, ep_len=44, grid_size=24, n_pucks=1, n_obstacles=2, seed=404)

    rand_dist = evaluate_random_mpc_baseline()
    print(f"Random-Action MPC Goal Distance Baseline: {rand_dist:.4f}\n", flush=True)

    # --- REGIME A: Standard Data (300 episodes, 2 seeds averaged) ---
    print("=" * 80, flush=True)
    print("REGIME A: STANDARD DATA (300 episodes, 360 steps, K=4 rollout, 2 seeds)", flush=True)
    print("=" * 80, flush=True)
    std_results: Dict[str, Dict[str, object]] = {}

    for arch in ALL_ARCHS:
        seed_id, seed_3p, seed_24, seed_mpc, seed_probe_r2, seed_t = [], [], [], [], [], []
        bd = None
        lat_us = 0.0
        for sd in [0, 1]:
            m, tr_s = train_jepa_model(arch, tr_full, steps=360, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd)
            bd = m.count_params_breakdown()
            probe, pr2 = fit_frozen_kinematic_probe(m, tr_full)
            r_id = evaluate_rollouts(m, probe, val_id)
            r_3p = evaluate_rollouts(m, probe, val_ood_3p, horizons=[1, 5, 10, 20])
            r_24 = evaluate_rollouts(m, probe, val_ood_24, horizons=[1, 5, 10, 20])
            mpc = evaluate_mpc_planning(m, probe)
            if sd == 0:
                lat_us = benchmark_cpu_rollout_us(m, grid_size=16)
            seed_id.append(r_id)
            seed_3p.append(r_3p)
            seed_24.append(r_24)
            seed_mpc.append(mpc)
            seed_probe_r2.append(pr2)
            seed_t.append(tr_s)

        def avg_rollout(list_of_dicts: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
            out = {}
            for h in list_of_dicts[0].keys():
                out[h] = {
                    k: round(float(np.mean([d[h][k] for d in list_of_dicts])), 4)
                    for k in list_of_dicts[0][h].keys()
                }
            return out

        avg_id = avg_rollout(seed_id)
        avg_3p = avg_rollout(seed_3p)
        avg_24 = avg_rollout(seed_24)
        avg_mpc = {
            "mean_final_dist": round(float(np.mean([d["mean_final_dist"] for d in seed_mpc])), 4),
            "plan_ms_per_step": round(float(np.mean([d["plan_ms_per_step"] for d in seed_mpc])), 2),
        }

        std_results[arch] = {
            "params": bd,
            "train_sec": round(float(np.mean(seed_t)), 1),
            "encoder_probe_r2": round(float(np.mean(seed_probe_r2)), 4),
            "rollout_step_us": lat_us,
            "id_rollout": avg_id,
            "ood_3puck_rollout": avg_3p,
            "ood_24x24_rollout": avg_24,
            "mpc": avg_mpc,
        }
        print(
            f"  [{arch:24s}] pred={bd['predictor_params']:6d} (sp_bulk={bd['predictor_spatial_bulk_params']:6d}) | "
            f"PosR2@1/10/40={avg_id['1']['pos_r2']:.2f}/{avg_id['10']['pos_r2']:.2f}/{avg_id['40']['pos_r2']:.2f} | "
            f"Cos@10 ID={avg_id['10']['latent_cos']:.3f} 3P={avg_3p['10']['latent_cos']:.3f} 24x24={avg_24['10']['latent_cos']:.3f} | "
            f"MPC={avg_mpc['mean_final_dist']:.3f} | {lat_us:6.1f}us | {np.mean(seed_t):.1f}s",
            flush=True,
        )

    # --- REGIME B: Low-Data Sample Efficiency (40 episodes, 280 steps) ---
    print("\n" + "=" * 80, flush=True)
    print("REGIME B: LOW-DATA SAMPLE EFFICIENCY (ONLY 40 EPISODES, 280 steps, 2 seeds)", flush=True)
    print("=" * 80, flush=True)
    low_results: Dict[str, Dict[str, object]] = {}

    for arch in ALL_ARCHS:
        seed_id = []
        for sd in [0, 1]:
            m, _ = train_jepa_model(arch, tr_low, steps=280, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd)
            probe, _ = fit_frozen_kinematic_probe(m, tr_low, max_frames=800)
            seed_id.append(evaluate_rollouts(m, probe, val_id, horizons=[1, 5, 10, 20]))

        avg_low = {}
        for h in seed_id[0].keys():
            avg_low[h] = {k: round(float(np.mean([d[h][k] for d in seed_id])), 4) for k in seed_id[0][h].keys()}

        low_results[arch] = {"id_rollout": avg_low}
        print(
            f"  [{arch:24s}] Low-Data (40ep) | "
            f"PosR2@1/10/20={avg_low['1']['pos_r2']:.2f}/{avg_low['10']['pos_r2']:.2f}/{avg_low['20']['pos_r2']:.2f} | "
            f"Cos@10={avg_low['10']['latent_cos']:.3f}",
            flush=True,
        )

    all_res = {
        "random_mpc_dist": rand_dist,
        "standard_data_300ep": std_results,
        "low_data_40ep": low_results,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
    }

    out_json = RESULTS_DIR / "study_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved JEPA JSON metrics -> {out_json}", flush=True)

    generate_summary_plots(all_res)
    print(f"\n=== JEPA WORLD MODEL STUDY COMPLETE in {all_res['total_runtime_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
