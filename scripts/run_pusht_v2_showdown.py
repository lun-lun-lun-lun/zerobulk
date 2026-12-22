"""PushT V2 Showdown: ZeroBulkRigidSE2_JEPA (0-Param BG Split + SE(2) Torque + BFECC)
vs. ConvResNet_JEPA (105K), ViT_JEPA (83.7K), and ZeroBulk V1 (`zerobulk_advect_damped_jepa`).

100% Apples-to-Apples Controlled A/B on Official `gym-pusht` (`pymunk`) 64x64 RGB Pixels:
  - Identical frozen Chroma-PatchAE visual encoder (`~30+ dB` PSNR, trained strictly on train split)
  - Identical foreground + motion-weighted K=4 rollout loss (prevents static-copy shortcuts!)
  - Identical frozen SpatialSoftmaxKinematicProbe (verified H=0 > 0.87 across Agent, BlockPos, Rot)
  - Identical live `gym-pusht` Closed-Loop Visual CEM-MPC (horizon H=8, clean interior foreground
    goal matching with agent parked out of goal center — zero privileged state at test time!)
  - Regime A (Full 200 demos, 2 seeds) + Regime B (Low-Data 35 demos, 2 seeds, separate 35ep AE)
  - Saves side-by-side decoded 64x64 RGB visual rollouts (`pusht_v2_rollout_visuals.png`)!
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
import torch.nn.functional as F

from scripts.run_pusht_jepa_showdown import (
    _make_mpc_start_states,
    _to_float_frames,
    evaluate_pusht_rollouts,
    fit_frozen_probe_from_latents,
    set_seed,
)
from zerobulk.domains.pusht_env import (
    ACTION_STEP_SCALE,
    ARENA_SIZE,
    PushTJEPAWorldModel,
    PushTSpatialAutoencoder,
    compute_median_background_frame,
    encode_pusht_dataset,
    generate_pusht_episodes,
    render_pusht_goal_image,
    resize_rgb_to_chw_uint8,
    train_shared_pusht_autoencoder,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" / "pusht"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

V2_MODELS = [
    "zerobulk_rigid_se2_jepa",
    "zerobulk_rigid_se2_contact_jepa",
    "zerobulk_advect_damped_jepa",
    "conv_resnet_jepa",
    "vit_jepa",
]


def train_v2_predictor(
    arch: str,
    shared_ae: PushTSpatialAutoencoder,
    z_bg: torch.Tensor,
    z_train: np.ndarray,
    actions_train: np.ndarray,
    steps: int = 340,
    batch_size: int = 32,
    rollout_k: int = 4,
    lr: float = 2.5e-3,
    seed: int = 0,
) -> Tuple[PushTJEPAWorldModel, float]:
    set_seed(seed)
    rng = np.random.default_rng(seed * 997 + 23)
    kw = {"z_bg": z_bg} if "rigid_se2" in arch else {}
    m = PushTJEPAWorldModel(arch, shared_ae=shared_ae, latent_ch=16, action_dim=2, **kw)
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
        loss = m.latent_rollout_loss(zb, ab, z_bg=z_bg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.predictor.parameters(), 2.0)
        opt.step()
        sched.step()

    return m, time.perf_counter() - t0


@torch.no_grad()
def evaluate_pusht_v2_live_mpc(
    model: PushTJEPAWorldModel | None,
    goal_img_chw: np.ndarray,
    z_bg: torch.Tensor | None,
    n_episodes: int = 10,
    ctrl_steps: int = 24,
    n_candidates: int = 28,
    cem_iters: int = 2,
    n_elites: int = 6,
    macro_steps: int = 4,
    macro_repeat: int = 2,
    seed: int = 909,
) -> Dict[str, float]:
    """Upgraded Live gym-pusht Visual CEM-MPC (horizon H=8, pure interior T-block goal matching!).

    Goal image has the circular pusher parked in the far corner (18, 18), and cost is evaluated
    on the interior [2:14, 2:14] foreground latent so MPC maximizes true T-block alignment
    with ZERO privileged state at test time (identical across ALL models!).
    """
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    env.reset(seed=0)
    u = env.unwrapped
    gx, gy = float(u.goal_pose[0]), float(u.goal_pose[1])
    starts = _make_mpc_start_states(n_episodes=n_episodes, seed=seed)
    rng = np.random.default_rng(seed + 17)

    if model is not None:
        model.eval()
        z_goal = model.ae.encode(_to_float_frames(goal_img_chw[None]))
        z_goal_int = (z_goal - z_bg)[:, :, 2:14, 2:14] if z_bg is not None else z_goal[:, :, 2:14, 2:14]
        z_bg_int = z_bg[:, :, 2:14, 2:14] if z_bg is not None else None
    else:
        z_goal_int = None
        z_bg_int = None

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
                sigma = np.ones((macro_steps, 2), dtype=np.float32) * 0.78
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
                    z_roll_int = z_roll[:, :, :, 2:14, 2:14]
                    if z_bg_int is not None:
                        z_roll_int = z_roll_int - z_bg_int.unsqueeze(1)
                    diff_end = (z_roll_int[:, -1] - z_goal_int).pow(2).mean(dim=(1, 2, 3))
                    diff_mid = (z_roll_int - z_goal_int.unsqueeze(1)).pow(2).mean(dim=(1, 2, 3, 4))
                    costs = (diff_end + 0.30 * diff_mid).cpu().numpy()

                    idx_min = int(np.argmin(costs))
                    if float(costs[idx_min]) < best_cost:
                        best_cost = float(costs[idx_min])
                        best_a = cand_macro[idx_min, 0].copy()

                    elite_idx = np.argsort(costs)[:n_elites]
                    elites = cand_macro[elite_idx]
                    mu = elites.mean(axis=0)
                    sigma = np.maximum(elites.std(axis=0), 0.14)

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


@torch.no_grad()
def save_v2_decoded_rollout_strip(
    models_dict: Dict[str, PushTJEPAWorldModel],
    shared_ae: PushTSpatialAutoencoder,
    z_val: np.ndarray,
    val_data: Dict[str, np.ndarray],
    t0: int = 6,
) -> None:
    disp = np.linalg.norm(
        (val_data["states"][:, t0 + 15, 2:4] - val_data["states"][:, t0, 2:4]) * ARENA_SIZE, axis=-1
    )
    ep = int(np.argmax(disp))
    hs = [0, 2, 5, 10, 15]
    row_names = [
        "Ground Truth",
        "ZeroBulk\nRigidSE2\n(0sp, 5.1K)",
        "ZeroBulk\nRigidSE2+dw\n(144sp, 5.9K)",
        "ZeroBulk V1\n+Damp (0sp)",
        "ConvResNet\n(105K)",
        "ViT\n(83.7K)",
    ]
    arch_keys = [None] + V2_MODELS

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
                ax.set_ylabel(rname, color="#eceff4", fontsize=8.5, fontweight="bold", rotation=0, labelpad=50, va="center")

    fig.suptitle(
        f"PushT V2 Decoded Open-Loop Rollouts (Val Ep #{ep}, T-Block Push = {disp[ep]:.0f} px)",
        color="#eceff4", fontsize=12, fontweight="bold", y=0.995,
    )
    plt.tight_layout()
    out_png = RESULTS_DIR / "pusht_v2_rollout_visuals.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved V2 visual rollout strip -> {out_png}", flush=True)


def plot_v2_showdown(res: Dict[str, object]) -> None:
    label_map = {
        "zerobulk_rigid_se2_jepa": "RigidSE2\n(0sp, 5.1K)",
        "zerobulk_rigid_se2_contact_jepa": "RigidSE2\n+144dw\n(5.9K)",
        "zerobulk_advect_damped_jepa": "ZB-V1\n+Damp\n(0sp, 4.8K)",
        "conv_resnet_jepa": "ConvResNet\n(105K)",
        "vit_jepa": "ViT\n(83.7K)",
    }
    colors = {
        "zerobulk_rigid_se2_jepa": "#a3be8c",
        "zerobulk_rigid_se2_contact_jepa": "#88c0d0",
        "zerobulk_advect_damped_jepa": "#8fbcbb",
        "conv_resnet_jepa": "#d08770",
        "vit_jepa": "#ebcb8b",
    }

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), dpi=150)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#3b4252")

    x = np.arange(len(V2_MODELS))
    short = [label_map[m] for m in V2_MODELS]
    reg_a = res["regime_a_full"]
    reg_b = res["regime_b_low35"]

    # Panel 1: 6D Physical State R^2 (H = 0, 1, 5, 10, 15, 25)
    hs = [0, 1, 5, 10, 15, 25]
    for m in V2_MODELS:
        ys = [max(-0.4, reg_a[m]["rollout"][str(h)]["state_r2"]) for h in hs]
        axes[0].plot(hs, ys, marker="o", linewidth=2.3, color=colors[m], label=label_map[m].replace("\n", " "))
    axes[0].axhline(0.0, color="#4c566a", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("Open-Loop Horizon (steps)", color="#e5e9f0")
    axes[0].set_ylabel("6D Physical State R^2 (Agent + T-Block Pos & Rot)", color="#e5e9f0")
    axes[0].set_title("PushT V2: Open-Loop 6D State Accuracy", color="#eceff4", fontsize=11, fontweight="bold")
    axes[0].set_ylim(-0.35, 1.02)
    axes[0].legend(fontsize=7.6, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="lower left")

    # Panel 2: H=10 Breakdown (Agent Pos, T-Block Pos, T-Block Rotation, Low-Data 35ep 6D)
    ag10 = [max(-0.2, reg_a[m]["rollout"]["10"]["agent_r2"]) for m in V2_MODELS]
    bk10 = [max(-0.2, reg_a[m]["rollout"]["10"]["block_pos_r2"]) for m in V2_MODELS]
    rt10 = [max(-0.2, reg_a[m]["rollout"]["10"]["block_rot_r2"]) for m in V2_MODELS]
    lo10 = [max(-0.2, reg_b[m]["rollout"]["10"]["state_r2"]) for m in V2_MODELS]
    axes[1].bar(x - 0.30, ag10, 0.19, color="#a3be8c", label="Agent Pos (200ep)")
    axes[1].bar(x - 0.10, bk10, 0.19, color="#88c0d0", label="T-Block Pos (200ep)")
    axes[1].bar(x + 0.10, rt10, 0.19, color="#ebcb8b", label="T-Block Rot (200ep)")
    axes[1].bar(x + 0.30, lo10, 0.19, color="#b48ead", label="Low35 6D R^2")
    axes[1].axhline(0.0, color="#4c566a", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, fontsize=8.0, color="#e5e9f0")
    axes[1].set_ylabel("Frozen Probe Physical R^2 @ H=10", color="#e5e9f0")
    axes[1].set_ylim(-0.22, 1.15)
    axes[1].set_title("PushT V2 @ H=10: Agent, Block, Rotation & Low35", color="#eceff4", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=7.3, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="upper right", ncol=2)

    # Panel 3: Live gym-pusht Visual CEM-MPC (H=8, pure foreground goal matching)
    red_px = [reg_a[m]["mpc"]["block_err_reduction_px"] for m in V2_MODELS]
    rand_red = res["random_mpc"]["block_err_reduction_px"]
    axes[2].bar(x, red_px, 0.55, color=[colors[m] for m in V2_MODELS])
    axes[2].axhline(rand_red, color="#bf616a", linestyle=":", linewidth=1.4, label=f"Random ({rand_red:+.1f} px)")
    axes[2].axhline(0.0, color="#4c566a", linestyle="--", linewidth=1.0)
    for i, m in enumerate(V2_MODELS):
        fc = reg_a[m]["mpc"]["final_coverage"]
        ms = reg_a[m]["mpc"]["ms_per_decision"]
        y_txt = max(red_px[i], 0.0) + 1.2
        axes[2].text(i, y_txt, f"IoU {fc:.2f}\n{ms:.0f}ms", ha="center", va="bottom", color="#eceff4", fontsize=7.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, fontsize=8.0, color="#e5e9f0")
    axes[2].set_ylabel("T-Block Goal Error Reduction (px, higher = better)", color="#e5e9f0")
    axes[2].set_title("Live gym-pusht Visual CEM-MPC (H=8)", color="#eceff4", fontsize=11, fontweight="bold")
    y_hi = max(max(red_px) + 16.0, 26.0)
    y_lo = min(min(red_px) - 6.0, -8.0)
    axes[2].set_ylim(y_lo, y_hi)
    axes[2].legend(fontsize=7.8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="upper right")

    plt.tight_layout()
    out_png = RESULTS_DIR / "pusht_v2_jepa_showdown.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved PushT V2 showdown figure -> {out_png}", flush=True)


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()

    print("=" * 92, flush=True)
    print("PUSHT V2 SHOWDOWN: ZERO-BULK RIGID SE(2) + BG-SPLIT vs CONVRESNET (105K) & VIT (83.7K)", flush=True)
    print("=" * 92, flush=True)

    tr_full = generate_pusht_episodes(200, ep_len=40, seed=101, cache_path=DATA_DIR / "pusht_train_200.npz")
    val_id = generate_pusht_episodes(48, ep_len=40, seed=202, cache_path=DATA_DIR / "pusht_val_48.npz")
    tr_low = {k: v[:35].copy() for k, v in tr_full.items()}
    goal_img_clean = render_pusht_goal_image(hide_agent=True)

    print("1) Pretraining shared frozen Chroma-PatchAE + 0-param Median Background (train-only)...", flush=True)
    ae_full, ae_s = train_shared_pusht_autoencoder(tr_full["frames"], steps=320, batch_size=64, lr=8e-3, seed=42)
    z_tr_full = encode_pusht_dataset(ae_full, tr_full["frames"])
    z_val_full = encode_pusht_dataset(ae_full, val_id["frames"])
    bg_u8_full = compute_median_background_frame(tr_full["frames"])
    with torch.no_grad():
        z_bg_full = ae_full.encode(_to_float_frames(bg_u8_full[None]))
        xv0 = _to_float_frames(val_id["frames"][:, 6])
        psnr_val = -10.0 * float(np.log10((ae_full.decode(torch.from_numpy(z_val_full[:, 6])) - xv0).pow(2).mean().item() + 1e-8))
    probe_full, _ = fit_frozen_probe_from_latents(z_tr_full, tr_full["states"], steps=480)
    y0_val = val_id["states"][:, 6]
    with torch.no_grad():
        y0_hat = probe_full(torch.from_numpy(z_val_full[:, 6])).cpu().numpy()
    print(
        f"   AE {ae_s:.1f}s (PSNR={psnr_val:.2f} dB) | Verified H=0 Probe -> "
        f"6D:{r2_score(y0_val, y0_hat):.3f} | Ag:{r2_score(y0_val[:, :2], y0_hat[:, :2]):.3f} | "
        f"Blk:{r2_score(y0_val[:, 2:4], y0_hat[:, 2:4]):.3f} | Rot:{r2_score(y0_val[:, 4:6], y0_hat[:, 4:6]):.3f}",
        flush=True,
    )

    print("2) Running Random-Action live gym-pusht control floor...", flush=True)
    rand_mpc = evaluate_pusht_v2_live_mpc(None, goal_img_clean, z_bg_full)
    print(
        f"   [Random Actions] Cov: {rand_mpc['init_coverage']:.3f} -> {rand_mpc['final_coverage']:.3f} "
        f"(dCov={rand_mpc['delta_coverage']:+.3f}) | Block Err Reduction: {rand_mpc['block_err_reduction_px']:+.1f} px",
        flush=True,
    )

    reg_a: Dict[str, Dict[str, object]] = {}
    seed0_models: Dict[str, PushTJEPAWorldModel] = {}

    print("\n3) Regime A: Full 200 Episodes (2 Seeds, Fair Motion-Weighted Loss + H=8 Visual CEM-MPC)", flush=True)
    for arch in V2_MODELS:
        roll_seeds, mpc_seeds, train_secs = [], [], []
        param_bd = None
        for sd in [0, 1]:
            m, tr_s = train_v2_predictor(
                arch, ae_full, z_bg_full, z_tr_full, tr_full["actions"],
                steps=340, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd,
            )
            if sd == 0:
                seed0_models[arch] = m
            if param_bd is None:
                param_bd = m.count_params_breakdown()
            r_val = evaluate_pusht_rollouts(m, probe_full, z_val_full, val_id, horizons=[1, 5, 10, 15, 25])
            mpc_val = evaluate_pusht_v2_live_mpc(m, goal_img_clean, z_bg_full, seed=909 + sd * 100)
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
        r10, r15, r25 = roll_avg["10"], roll_avg["15"], roll_avg["25"]
        print(
            f"   [{arch:31s}] P={param_bd['predictor_params']:6d} (sp={param_bd['predictor_spatial_bulk_params']:6d}) | "
            f"H10 6D:{r10['state_r2']:+.3f} (Ag:{r10['agent_r2']:+.3f} Blk:{r10['block_pos_r2']:+.3f} Rot:{r10['block_rot_r2']:+.3f}) | "
            f"H15:{r15['state_r2']:+.3f} H25:{r25['state_r2']:+.3f} (MSE:{r25['latent_mse']:.3f}) | "
            f"MPC dErr:{mpc_avg['block_err_reduction_px']:+.1f}px IoU:{mpc_avg['final_coverage']:.3f} ({mpc_avg['ms_per_decision']:.0f}ms) | {np.mean(train_secs):.0f}s",
            flush=True,
        )

    save_v2_decoded_rollout_strip(seed0_models, ae_full, z_val_full, val_id, t0=6)

    print("\n4) Regime B: Low-Data 35 Episodes (2 Seeds, separate 35ep AE + 35ep Median BG)", flush=True)
    ae_low, _ = train_shared_pusht_autoencoder(tr_low["frames"], steps=280, batch_size=64, lr=8e-3, seed=42)
    z_tr_low = encode_pusht_dataset(ae_low, tr_low["frames"])
    z_val_low = encode_pusht_dataset(ae_low, val_id["frames"])
    bg_u8_low = compute_median_background_frame(tr_low["frames"])
    with torch.no_grad():
        z_bg_low = ae_low.encode(_to_float_frames(bg_u8_low[None]))
    probe_low, _ = fit_frozen_probe_from_latents(z_tr_low, tr_low["states"], steps=400)

    reg_b: Dict[str, Dict[str, object]] = {}
    for arch in V2_MODELS:
        roll_seeds = []
        for sd in [0, 1]:
            m_lo, _ = train_v2_predictor(
                arch, ae_low, z_bg_low, z_tr_low, tr_low["actions"],
                steps=260, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd,
            )
            r_lo = evaluate_pusht_rollouts(m_lo, probe_low, z_val_low, val_id, horizons=[1, 5, 10, 15, 25])
            roll_seeds.append(r_lo)
        roll_avg = {
            hk: {mk: round(float(np.mean([rs[hk][mk] for rs in roll_seeds])), 4) for mk in roll_seeds[0][hk]}
            for hk in roll_seeds[0]
        }
        reg_b[arch] = {"rollout": roll_avg}
        r10, r15, r25 = roll_avg["10"], roll_avg["15"], roll_avg["25"]
        print(
            f"   [{arch:31s}] Low35 H10 6D:{r10['state_r2']:+.3f} "
            f"(Ag:{r10['agent_r2']:+.3f} Blk:{r10['block_pos_r2']:+.3f} Rot:{r10['block_rot_r2']:+.3f}) | "
            f"H15:{r15['state_r2']:+.3f} H25:{r25['state_r2']:+.3f}",
            flush=True,
        )

    full_out = {
        "random_mpc": rand_mpc,
        "regime_a_full": reg_a,
        "regime_b_low35": reg_b,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
    }
    out_json = RESULTS_DIR / "pusht_v2_results.json"
    out_json.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nSaved PushT V2 JSON -> {out_json}", flush=True)
    plot_v2_showdown(full_out)
    print(f"=== PUSHT V2 SHOWDOWN COMPLETE in {full_out['total_runtime_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
