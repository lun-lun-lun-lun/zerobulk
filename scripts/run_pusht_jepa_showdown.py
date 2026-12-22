"""Canonical PushT (gym-pusht / pymunk) Real-Pixel JEPA World Model Showdown.

Follows the exact DINO-WM frozen-backbone world-model evaluation protocol on REAL
64x64 RGB pixels from `gym-pusht` (`pymunk` non-convex T-block + circular pusher
with stick-slip friction & rotational torque):
  1. zerobulk_advect_jepa         (4,769 pred params, 0 spatial bulk, unmodified!)
  2. zerobulk_advect_damped_jepa  (4,814 pred params, 0 spatial bulk + 1x1 friction gate)
  3. zerobulk_advect_contact_jepa (5,662 pred params, +144 dw-3x3 contact + friction gate)
  4. conv_resnet_jepa             (105,176 pred params, Dreamer/MuZero FiLM ResNet)
  5. lehami_jepa                  (19,232 pred params, 2026 Symplectic Port-Hamiltonian)
  6. vit_jepa                     (83,728 pred params, V-JEPA Spatial Patch Transformer)

All 6 predictors share ONE frozen PushTSpatialAutoencoder (64x64x3 -> 16x16x16)
trained strictly on the training split ONLY (separate AE for Regime B 35ep -> zero leakage!).
Evaluates:
  - Verified H=0 visual encoder probe R^2 (Agent Pos, T-Block Pos, T-Block Rotation)
  - Regime A (200 Episodes, 2 Seeds): Open-loop R^2 @ H=1,5,10,15,25 + H=25 MSE
  - Live gym-pusht Closed-Loop Visual CEM-MPC (pure pixel-to-latent goal matching!)
  - Regime B (35 Episodes, 2 Seeds): 5.7x scarcer robot demos sample efficiency
  - Decoded 64x64 RGB visual rollout strip comparing Ground Truth vs all models!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium as gym
import gym_pusht  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from zerobulk.domains.pusht_env import (
    ACTION_STEP_SCALE,
    ARENA_SIZE,
    PushTJEPAWorldModel,
    PushTSpatialAutoencoder,
    encode_pusht_dataset,
    generate_pusht_episodes,
    render_pusht_goal_image,
    resize_rgb_to_chw_uint8,
    train_shared_pusht_autoencoder,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "pusht"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    "zerobulk_advect_jepa",
    "zerobulk_advect_damped_jepa",
    "zerobulk_advect_contact_jepa",
    "conv_resnet_jepa",
    "lehami_jepa",
    "vit_jepa",
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_float_frames(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(u8).float().div_(255.0)


class SpatialSoftmaxKinematicProbe(nn.Module):
    """Frozen robotics-standard Spatial-Softmax + Orientation Probe (Levine/Finn/DINO-WM style).

    Reads sub-pixel (x, y) keypoints via 1x1 + 3x3 Spatial Softmax AND translation-invariant
    T-block orientation (cos theta, sin theta) via global pooling of local 3x3 edge filters.
    Trained strictly on frozen training latents, then frozen for all world-model evaluations!
    """

    def __init__(self, latent_ch: int = 16, n_kp: int = 24):
        super().__init__()
        self.kp_1x1 = nn.Conv2d(latent_ch, n_kp // 2, kernel_size=1)
        self.kp_3x3 = nn.Sequential(
            nn.Conv2d(latent_ch, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, n_kp // 2, kernel_size=1),
        )
        self.ori_conv = nn.Sequential(
            nn.Conv2d(latent_ch, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, kernel_size=3, padding=1),
            nn.GELU(),
        )
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 16), torch.linspace(0, 1, 16), indexing="ij")
        self.register_buffer("gx", xx.reshape(1, 1, 256))
        self.register_buffer("gy", yy.reshape(1, 1, 256))
        self.head = nn.Sequential(nn.Linear(n_kp * 2 + 48, 64), nn.GELU(), nn.Linear(64, 6))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        logits = torch.cat([self.kp_1x1(z), self.kp_3x3(z)], dim=1).reshape(B, -1, 256)
        w = F.softmax(logits * 3.0, dim=-1)
        ex = (w * self.gx).sum(dim=-1)
        ey = (w * self.gy).sum(dim=-1)
        ori = self.ori_conv(z)
        ori_feat = torch.cat([ori.mean(dim=(2, 3)), ori.amax(dim=(2, 3))], dim=-1)
        return self.head(torch.cat([ex, ey, ori_feat], dim=-1))


def fit_frozen_probe_from_latents(
    z_train: np.ndarray,
    states_train: np.ndarray,
    steps: int = 480,
    batch_size: int = 64,
    seed: int = 777,
) -> Tuple[SpatialSoftmaxKinematicProbe, float]:
    """Fit ONE frozen SpatialSoftmaxKinematicProbe strictly on training latents."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    z_flat = torch.from_numpy(z_train[:, ::2].reshape(-1, z_train.shape[2], 16, 16))
    y_flat = torch.from_numpy(states_train[:, ::2].reshape(-1, 6))
    N = z_flat.shape[0]

    probe = SpatialSoftmaxKinematicProbe(latent_ch=z_train.shape[2])
    opt = torch.optim.AdamW(probe.parameters(), lr=5.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    probe.train()
    for _ in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        loss = F.mse_loss(probe(z_flat[idx]), y_flat[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    probe.eval()
    for p in probe.parameters():
        p.requires_grad = False
    with torch.no_grad():
        yp = probe(z_flat[: min(512, N)]).numpy()
        tr_r2 = float(r2_score(y_flat[: min(512, N)].numpy(), yp, multioutput="uniform_average"))
    return probe, tr_r2


@torch.no_grad()
def evaluate_pusht_rollouts(
    model: PushTJEPAWorldModel,
    probe: SpatialSoftmaxKinematicProbe,
    z_val: np.ndarray,
    val_data: Dict[str, np.ndarray],
    horizons: List[int] = [1, 5, 10, 15, 25],
    t0: int = 6,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    actions = val_data["actions"]
    states = val_data["states"]
    max_h = max(horizons)

    z_prev = torch.from_numpy(z_val[:, t0 - 1])
    z_cur = torch.from_numpy(z_val[:, t0])

    y0_true = states[:, t0]
    y0_pred = probe(z_cur).cpu().numpy()
    out: Dict[str, Dict[str, float]] = {
        "0": {
            "agent_r2": round(float(r2_score(y0_true[:, :2], y0_pred[:, :2], multioutput="uniform_average")), 4),
            "block_pos_r2": round(float(r2_score(y0_true[:, 2:4], y0_pred[:, 2:4], multioutput="uniform_average")), 4),
            "block_rot_r2": round(float(r2_score(y0_true[:, 4:6], y0_pred[:, 4:6], multioutput="uniform_average")), 4),
            "state_r2": round(float(r2_score(y0_true, y0_pred, multioutput="uniform_average")), 4),
            "latent_mse": 0.0,
        }
    }

    act_seq = torch.from_numpy(actions[:, t0 : t0 + max_h])
    z_preds = model.rollout(z_prev, z_cur, act_seq)

    for h in horizons:
        zp = z_preds[:, h - 1]
        zt = torch.from_numpy(z_val[:, t0 + h])
        lmse = float(F.mse_loss(zp, zt).item())

        y_true = states[:, t0 + h]
        y_pred = probe(zp).cpu().numpy()
        out[str(h)] = {
            "agent_r2": round(float(r2_score(y_true[:, :2], y_pred[:, :2], multioutput="uniform_average")), 4),
            "block_pos_r2": round(float(r2_score(y_true[:, 2:4], y_pred[:, 2:4], multioutput="uniform_average")), 4),
            "block_rot_r2": round(float(r2_score(y_true[:, 4:6], y_pred[:, 4:6], multioutput="uniform_average")), 4),
            "state_r2": round(float(r2_score(y_true, y_pred, multioutput="uniform_average")), 4),
            "latent_mse": round(lmse, 4),
        }
    return out


def _make_mpc_start_states(n_episodes: int = 10, seed: int = 909) -> List[List[float]]:
    rng = np.random.default_rng(seed)
    gx, gy, gth = 256.0, 256.0, float(np.pi / 4.0)
    starts = []
    for _ in range(n_episodes):
        ang = rng.uniform(0.0, 2.0 * np.pi)
        dist = rng.uniform(55.0, 105.0)
        bx = float(np.clip(gx + dist * np.cos(ang), 120.0, 392.0))
        by = float(np.clip(gy + dist * np.sin(ang), 120.0, 392.0))
        bth = float(gth + rng.uniform(-0.75, 0.75))
        away_x = (bx - gx) / (dist + 1e-6)
        away_y = (by - gy) / (dist + 1e-6)
        ax = float(np.clip(bx + 68.0 * away_x + rng.uniform(-18.0, 18.0), 40.0, 472.0))
        ay = float(np.clip(by + 68.0 * away_y + rng.uniform(-18.0, 18.0), 40.0, 472.0))
        starts.append([ax, ay, bx, by, bth])
    return starts


@torch.no_grad()
def evaluate_pusht_live_mpc(
    model: PushTJEPAWorldModel | None,
    goal_img_chw: np.ndarray,
    n_episodes: int = 8,
    ctrl_steps: int = 20,
    n_candidates: int = 24,
    cem_iters: int = 2,
    n_elites: int = 6,
    macro_steps: int = 3,
    macro_repeat: int = 2,
    seed: int = 909,
) -> Dict[str, float]:
    """Live gym-pusht Closed-Loop Visual JEPA CEM-MPC (pure pixel-to-latent goal matching!)."""
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    env.reset(seed=0)
    u = env.unwrapped
    gx, gy = float(u.goal_pose[0]), float(u.goal_pose[1])
    starts = _make_mpc_start_states(n_episodes=n_episodes, seed=seed)
    rng = np.random.default_rng(seed + 17)

    if model is not None:
        model.eval()
        z_goal = model.ae.encode(_to_float_frames(goal_img_chw[None]))
    else:
        z_goal = None

    init_covs, final_covs, max_covs = [], [], []
    init_errs, final_errs = [], []
    step_ms_list = []

    for st in starts:
        env.reset(seed=0)
        u._set_state(st)
        obs = u.get_obs()
        info = u._get_info()

        c0 = float(u._get_coverage())
        b0 = np.asarray(info["block_pose"][:2], dtype=np.float64)
        e0 = float(np.linalg.norm(b0 - np.array([gx, gy])))
        init_covs.append(c0)
        init_errs.append(e0)
        best_c = c0

        f_cur = resize_rgb_to_chw_uint8(obs["pixels"])
        f_prev = f_cur.copy()

        for _ in range(ctrl_steps):
            t_start = time.perf_counter()
            if model is None:
                best_a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                z_p = model.ae.encode(_to_float_frames(f_prev[None]))
                z_c = model.ae.encode(_to_float_frames(f_cur[None]))
                zp_b = z_p.expand(n_candidates, -1, -1, -1)
                zc_b = z_c.expand(n_candidates, -1, -1, -1)

                mu = np.zeros((macro_steps, 2), dtype=np.float32)
                sigma = np.ones((macro_steps, 2), dtype=np.float32) * 0.75
                best_a = np.zeros(2, dtype=np.float32)
                best_cost = float("inf")

                for _it in range(cem_iters):
                    cand_macro = np.clip(
                        mu[None] + sigma[None] * rng.normal(0.0, 1.0, size=(n_candidates, macro_steps, 2)),
                        -1.0,
                        1.0,
                    ).astype(np.float32)
                    cand_full = np.repeat(cand_macro, macro_repeat, axis=1)
                    z_roll = model.rollout(zp_b, zc_b, torch.from_numpy(cand_full))
                    diff_end = (z_roll[:, -1] - z_goal).pow(2).mean(dim=(1, 2, 3))
                    diff_mid = (z_roll - z_goal.unsqueeze(1)).pow(2).mean(dim=(1, 2, 3, 4))
                    costs = (diff_end + 0.35 * diff_mid).cpu().numpy()

                    idx_min = int(np.argmin(costs))
                    if float(costs[idx_min]) < best_cost:
                        best_cost = float(costs[idx_min])
                        best_a = cand_macro[idx_min, 0].copy()

                    elite_idx = np.argsort(costs)[:n_elites]
                    elites = cand_macro[elite_idx]
                    mu = elites.mean(axis=0)
                    sigma = np.maximum(elites.std(axis=0), 0.15)

            step_ms_list.append((time.perf_counter() - t_start) * 1000.0)
            apos = np.asarray(obs["agent_pos"], dtype=np.float64)
            target_xy = np.clip(apos + ACTION_STEP_SCALE * best_a, 12.0, ARENA_SIZE - 12.0).astype(np.float32)
            obs, _, _, _, info = env.step(target_xy)
            f_prev = f_cur
            f_cur = resize_rgb_to_chw_uint8(obs["pixels"])
            cov_now = float(info.get("coverage", u._get_coverage()))
            if cov_now > best_c:
                best_c = cov_now

        final_covs.append(float(info.get("coverage", u._get_coverage())))
        max_covs.append(best_c)
        bf = np.asarray(info["block_pose"][:2], dtype=np.float64)
        final_errs.append(float(np.linalg.norm(bf - np.array([gx, gy]))))

    env.close()
    return {
        "init_coverage": round(float(np.mean(init_covs)), 4),
        "final_coverage": round(float(np.mean(final_covs)), 4),
        "max_coverage": round(float(np.mean(max_covs)), 4),
        "delta_coverage": round(float(np.mean(final_covs) - np.mean(init_covs)), 4),
        "init_block_err_px": round(float(np.mean(init_errs)), 2),
        "final_block_err_px": round(float(np.mean(final_errs)), 2),
        "block_err_reduction_px": round(float(np.mean(init_errs) - np.mean(final_errs)), 2),
        "ms_per_decision": round(float(np.mean(step_ms_list)), 1),
    }


def train_pusht_predictor(
    arch: str,
    shared_ae: PushTSpatialAutoencoder,
    z_train: np.ndarray,
    actions_train: np.ndarray,
    steps: int = 420,
    batch_size: int = 32,
    rollout_k: int = 4,
    lr: float = 2.5e-3,
    seed: int = 0,
) -> Tuple[PushTJEPAWorldModel, float]:
    """Train ONLY the world-model predictor in the shared frozen 16x16x16 latent space."""
    set_seed(seed)
    rng = np.random.default_rng(seed * 997 + 19)
    m = PushTJEPAWorldModel(arch, shared_ae=shared_ae, latent_ch=16, action_dim=2)
    opt = torch.optim.AdamW(m.predictor.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    E, T = z_train.shape[:2]
    max_t0 = T - (rollout_k + 2)

    t0 = time.perf_counter()
    m.train()
    for _ in range(steps):
        e_idx = rng.integers(0, E, size=batch_size)
        t_idx = rng.integers(0, max_t0, size=batch_size)
        zb = torch.from_numpy(np.stack([z_train[e, t : t + rollout_k + 2] for e, t in zip(e_idx, t_idx)]))
        ab = torch.from_numpy(np.stack([actions_train[e, t + 1 : t + 1 + rollout_k] for e, t in zip(e_idx, t_idx)]))

        opt.zero_grad()
        loss = m.latent_rollout_loss(zb, ab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.predictor.parameters(), 2.0)
        opt.step()
        sched.step()

    return m, time.perf_counter() - t0


@torch.no_grad()
def save_decoded_rollout_strip(
    models_dict: Dict[str, PushTJEPAWorldModel],
    shared_ae: PushTSpatialAutoencoder,
    z_val: np.ndarray,
    val_data: Dict[str, np.ndarray],
    t0: int = 6,
) -> None:
    """Save side-by-side decoded 64x64 RGB open-loop rollouts on an active T-block push!"""
    # Pick validation episode with the largest T-block displacement between t0 and t0+15
    disp = np.linalg.norm(
        (val_data["states"][:, t0 + 15, 2:4] - val_data["states"][:, t0, 2:4]) * ARENA_SIZE, axis=-1
    )
    ep = int(np.argmax(disp))
    hs = [0, 2, 5, 10, 15]
    row_names = ["Ground Truth", "ZeroBulk\nAdvect (0sp)", "ZeroBulk\n+Damp (0sp)", "ConvResNet\n(105K)", "LeHami\n(19.2K)", "ViT\n(83.7K)"]
    arch_keys = [None, "zerobulk_advect_jepa", "zerobulk_advect_damped_jepa", "conv_resnet_jepa", "lehami_jepa", "vit_jepa"]

    z_prev = torch.from_numpy(z_val[ep : ep + 1, t0 - 1])
    z_cur = torch.from_numpy(z_val[ep : ep + 1, t0])
    act_seq = torch.from_numpy(val_data["actions"][ep : ep + 1, t0 : t0 + 15])

    fig, axes = plt.subplots(len(row_names), len(hs), figsize=(11.5, 12.2), dpi=135)
    fig.patch.set_facecolor("#0f1117")
    for r_idx, (rname, akey) in enumerate(zip(row_names, arch_keys)):
        if akey is not None:
            m = models_dict[akey]
            m.eval()
            z_roll = m.rollout(z_prev, z_cur, act_seq)
        for c_idx, h in enumerate(hs):
            ax = axes[r_idx, c_idx]
            if akey is None:
                img = np.transpose(val_data["frames"][ep, t0 + h], (1, 2, 0)) / 255.0
            else:
                z_h = z_cur if h == 0 else z_roll[:, h - 1]
                img = shared_ae.decode(z_h)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#3b4252")
            if r_idx == 0:
                ax.set_title(f"t + {h}", color="#eceff4", fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(rname, color="#eceff4", fontsize=9, fontweight="bold", rotation=0, labelpad=46, va="center")

    fig.suptitle(
        f"PushT Real-Pixel Decoded Open-Loop Rollouts (Val Ep #{ep}, T-Block Push = {disp[ep]:.0f} px)",
        color="#eceff4", fontsize=12, fontweight="bold", y=0.995,
    )
    plt.tight_layout()
    out_png = RESULTS_DIR / "pusht_rollout_visuals.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved decoded visual rollout strip -> {out_png}", flush=True)


def plot_pusht_showdown(res: Dict[str, object]) -> None:
    label_map = {
        "zerobulk_advect_jepa": "ZeroBulk\n(0sp, 4.8K)",
        "zerobulk_advect_damped_jepa": "ZeroBulk\n+Damp\n(0sp, 4.8K)",
        "zerobulk_advect_contact_jepa": "ZeroBulk\n+144dw\n(5.7K)",
        "conv_resnet_jepa": "ConvResNet\n(105K)",
        "lehami_jepa": "LeHami\n(19.2K)",
        "vit_jepa": "ViT\n(83.7K)",
    }
    colors = {
        "zerobulk_advect_jepa": "#a3be8c",
        "zerobulk_advect_damped_jepa": "#8fbcbb",
        "zerobulk_advect_contact_jepa": "#88c0d0",
        "conv_resnet_jepa": "#d08770",
        "lehami_jepa": "#b48ead",
        "vit_jepa": "#ebcb8b",
    }

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), dpi=150)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#3b4252")

    x = np.arange(len(MODELS))
    short = [label_map[m] for m in MODELS]
    reg_a = res["regime_a_full"]
    reg_b = res["regime_b_low35"]

    # Panel 1: Open-Loop Rollout 6D Physical State R^2 (H=0, 1, 5, 10, 15, 25)
    hs = [0, 1, 5, 10, 15, 25]
    for m in MODELS:
        ys = [max(-0.5, reg_a[m]["rollout"][str(h)]["state_r2"]) for h in hs]
        axes[0].plot(
            hs, ys, marker="o", linewidth=2.2, color=colors[m],
            label=label_map[m].replace("\n", " "),
        )
    axes[0].axhline(0.0, color="#4c566a", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("Open-Loop Horizon (steps)", color="#e5e9f0")
    axes[0].set_ylabel("6D Physical State R^2 (Agent + T-Block Pos & Rot)", color="#e5e9f0")
    axes[0].set_title("PushT Real Pixels: Open-Loop Rollout Accuracy", color="#eceff4", fontsize=11, fontweight="bold")
    axes[0].set_ylim(-0.55, 1.05)
    axes[0].legend(fontsize=7.3, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="lower left")

    # Panel 2: T-Block Pos, T-Block Rotation & Low-Data (35ep) @ H=10
    bpos = [max(-0.2, reg_a[m]["rollout"]["10"]["block_pos_r2"]) for m in MODELS]
    brot = [max(-0.2, reg_a[m]["rollout"]["10"]["block_rot_r2"]) for m in MODELS]
    lo10 = [max(-0.2, reg_b[m]["rollout"]["10"]["state_r2"]) for m in MODELS]
    axes[1].bar(x - 0.25, bpos, 0.24, color="#88c0d0", label="T-Block Pos R^2 (200ep)")
    axes[1].bar(x,        brot, 0.24, color="#ebcb8b", label="T-Block Rot R^2 (200ep)")
    axes[1].bar(x + 0.25, lo10, 0.24, color="#a3be8c", label="Low-Data 35ep 6D R^2")
    axes[1].axhline(0.0, color="#4c566a", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, fontsize=7.6, color="#e5e9f0")
    axes[1].set_ylabel("Frozen Probe Physical R^2 @ H=10", color="#e5e9f0")
    axes[1].set_ylim(-0.25, 1.12)
    axes[1].set_title("PushT Contact Pushing, Rotation & 35ep Low-Data", color="#eceff4", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="upper right")

    # Panel 3: Live gym-pusht Visual CEM-MPC Block Error Reduction (px) & Final Coverage
    red_px = [reg_a[m]["mpc"]["block_err_reduction_px"] for m in MODELS]
    rand_red = res["random_mpc"]["block_err_reduction_px"]
    axes[2].bar(x, red_px, 0.55, color=[colors[m] for m in MODELS])
    axes[2].axhline(rand_red, color="#bf616a", linestyle=":", linewidth=1.4, label=f"Random ({rand_red:+.1f} px)")
    axes[2].axhline(0.0, color="#4c566a", linestyle="--", linewidth=1.0)
    for i, m in enumerate(MODELS):
        fc = reg_a[m]["mpc"]["final_coverage"]
        ms = reg_a[m]["mpc"]["ms_per_decision"]
        y_txt = max(red_px[i], 0.0) + 1.2
        axes[2].text(i, y_txt, f"IoU {fc:.2f}\n{ms:.0f}ms", ha="center", va="bottom", color="#eceff4", fontsize=7.2)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, fontsize=7.6, color="#e5e9f0")
    axes[2].set_ylabel("T-Block Goal Error Reduction (px, higher = better)", color="#e5e9f0")
    axes[2].set_title("Live gym-pusht Closed-Loop Visual CEM-MPC", color="#eceff4", fontsize=11, fontweight="bold")
    y_hi = max(max(red_px) + 14.0, 22.0)
    y_lo = min(min(red_px) - 6.0, -8.0)
    axes[2].set_ylim(y_lo, y_hi)
    axes[2].legend(fontsize=7.6, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="upper right")

    plt.tight_layout()
    out_png = RESULTS_DIR / "pusht_jepa_showdown.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved PushT showdown figure -> {out_png}", flush=True)


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()

    print("=" * 90, flush=True)
    print("CANONICAL PUSHT (GYM-PUSHT / PYMUNK) FROZEN-BACKBONE VISUAL JEPA SHOWDOWN", flush=True)
    print("=" * 90, flush=True)

    print("1) Loading cached real gym-pusht episodes (200 train + 48 val, 64x64 RGB)...", flush=True)
    tr_full = generate_pusht_episodes(200, ep_len=40, seed=101, cache_path=DATA_DIR / "pusht_train_200.npz")
    val_id = generate_pusht_episodes(48, ep_len=40, seed=202, cache_path=DATA_DIR / "pusht_val_48.npz")
    tr_low = {k: v[:35].copy() for k, v in tr_full.items()}
    goal_img = render_pusht_goal_image()

    print("2) Pretraining shared frozen Chroma-PatchAE (Regime A, train-only)...", flush=True)
    ae_full, ae_s = train_shared_pusht_autoencoder(tr_full["frames"], steps=320, batch_size=64, lr=8e-3, seed=42)
    z_tr_full = encode_pusht_dataset(ae_full, tr_full["frames"])
    z_val_full = encode_pusht_dataset(ae_full, val_id["frames"])
    with torch.no_grad():
        xv0 = _to_float_frames(val_id["frames"][:, 6])
        psnr_val = -10.0 * float(np.log10((ae_full.decode(torch.from_numpy(z_val_full[:, 6])) - xv0).pow(2).mean().item() + 1e-8))
    probe_full, _ = fit_frozen_probe_from_latents(z_tr_full, tr_full["states"], steps=480)
    # Verify H=0 val probe accuracy BEFORE any world model trains!
    y0_val = val_id["states"][:, 6]
    with torch.no_grad():
        y0_hat = probe_full(torch.from_numpy(z_val_full[:, 6])).cpu().numpy()
    print(
        f"   AE trained in {ae_s:.1f}s (Val PSNR={psnr_val:.2f} dB) | Verified H=0 Val Probe -> "
        f"6D:{r2_score(y0_val, y0_hat):.3f} | Agent:{r2_score(y0_val[:, :2], y0_hat[:, :2]):.3f} | "
        f"BlockPos:{r2_score(y0_val[:, 2:4], y0_hat[:, 2:4]):.3f} | BlockRot:{r2_score(y0_val[:, 4:6], y0_hat[:, 4:6]):.3f}",
        flush=True,
    )

    print("3) Running Random-Action live gym-pusht control floor...", flush=True)
    rand_mpc = evaluate_pusht_live_mpc(None, goal_img)
    print(
        f"   [Random Actions] Cov: {rand_mpc['init_coverage']:.3f} -> {rand_mpc['final_coverage']:.3f} "
        f"(dCov={rand_mpc['delta_coverage']:+.3f}) | Block Err Reduction: {rand_mpc['block_err_reduction_px']:+.1f} px",
        flush=True,
    )

    reg_a: Dict[str, Dict[str, object]] = {}
    seed0_models: Dict[str, PushTJEPAWorldModel] = {}

    print("\n4) Regime A: Full 200 Episodes (2 Seeds) — Open-Loop Rollouts + Live Visual CEM-MPC", flush=True)
    for arch in MODELS:
        roll_seeds, mpc_seeds, train_secs = [], [], []
        param_bd = None
        for sd in [0, 1]:
            m, tr_s = train_pusht_predictor(
                arch, ae_full, z_tr_full, tr_full["actions"],
                steps=300, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd,
            )
            if sd == 0:
                seed0_models[arch] = m
            if param_bd is None:
                param_bd = m.count_params_breakdown()
            r_val = evaluate_pusht_rollouts(m, probe_full, z_val_full, val_id, horizons=[1, 5, 10, 15, 25])
            mpc_val = evaluate_pusht_live_mpc(m, goal_img, seed=909 + sd * 100)
            roll_seeds.append(r_val)
            mpc_seeds.append(mpc_val)
            train_secs.append(tr_s)

        roll_avg = {
            hk: {mk: round(float(np.mean([rs[hk][mk] for rs in roll_seeds])), 4) for mk in roll_seeds[0][hk]}
            for hk in roll_seeds[0]
        }
        mpc_avg = {mk: round(float(np.mean([ms[mk] for ms in mpc_seeds])), 4) for mk in mpc_seeds[0]}
        reg_a[arch] = {
            "params": param_bd,
            "rollout": roll_avg,
            "mpc": mpc_avg,
            "train_sec": round(float(np.mean(train_secs)), 1),
        }
        r10 = roll_avg["10"]
        r25 = roll_avg["25"]
        print(
            f"   [{arch:28s}] P={param_bd['predictor_params']:6d} (sp={param_bd['predictor_spatial_bulk_params']:6d}) | "
            f"H10 6D:{r10['state_r2']:+.3f} (Ag:{r10['agent_r2']:+.3f} Blk:{r10['block_pos_r2']:+.3f} Rot:{r10['block_rot_r2']:+.3f}) | "
            f"H25 MSE:{r25['latent_mse']:.3f} | MPC dErr:{mpc_avg['block_err_reduction_px']:+.1f}px "
            f"IoU:{mpc_avg['final_coverage']:.3f} ({mpc_avg['ms_per_decision']:.0f}ms) | {np.mean(train_secs):.0f}s",
            flush=True,
        )

    save_decoded_rollout_strip(seed0_models, ae_full, z_val_full, val_id, t0=6)

    print("\n5) Regime B: Low-Data 35 Episodes (2 Seeds, separate 35ep AE -> zero leakage!)", flush=True)
    ae_low, _ = train_shared_pusht_autoencoder(tr_low["frames"], steps=280, batch_size=64, lr=8e-3, seed=42)
    z_tr_low = encode_pusht_dataset(ae_low, tr_low["frames"])
    z_val_low = encode_pusht_dataset(ae_low, val_id["frames"])
    probe_low, _ = fit_frozen_probe_from_latents(z_tr_low, tr_low["states"], steps=400)

    reg_b: Dict[str, Dict[str, object]] = {}
    for arch in MODELS:
        roll_seeds = []
        for sd in [0, 1]:
            m_lo, _ = train_pusht_predictor(
                arch, ae_low, z_tr_low, tr_low["actions"],
                steps=240, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd,
            )
            r_lo = evaluate_pusht_rollouts(m_lo, probe_low, z_val_low, val_id, horizons=[1, 5, 10, 15, 25])
            roll_seeds.append(r_lo)
        roll_avg = {
            hk: {mk: round(float(np.mean([rs[hk][mk] for rs in roll_seeds])), 4) for mk in roll_seeds[0][hk]}
            for hk in roll_seeds[0]
        }
        reg_b[arch] = {"rollout": roll_avg}
        r10 = roll_avg["10"]
        print(
            f"   [{arch:28s}] Low35 H10 6D:{r10['state_r2']:+.3f} "
            f"(Ag:{r10['agent_r2']:+.3f} Blk:{r10['block_pos_r2']:+.3f} Rot:{r10['block_rot_r2']:+.3f}) | "
            f"H15:{roll_avg['15']['state_r2']:+.3f}",
            flush=True,
        )

    full_out = {
        "random_mpc": rand_mpc,
        "regime_a_full": reg_a,
        "regime_b_low35": reg_b,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
    }
    out_json = RESULTS_DIR / "pusht_results.json"
    out_json.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nSaved PushT JSON -> {out_json}", flush=True)
    plot_pusht_showdown(full_out)
    print(f"=== PUSHT JEPA SHOWDOWN COMPLETE in {full_out['total_runtime_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
