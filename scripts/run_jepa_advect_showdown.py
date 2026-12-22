"""Apples-to-Apples JEPA Showdown: Semi-Lagrangian Zero-Bulk Advection vs Saved SOTA Baselines.

Runs zerobulk_advect_jepa (0 spatial bulk params) and zerobulk_advect_contact_jepa
(144-param micro contact sensor) on the EXACT SAME physics datasets, seeds (101/202/303/404),
training budgets (360 steps on 300ep, 280 steps on 40ep), K=4 rollout loss, frozen probe,
and MPC evaluation as results/jepa_zerobulk/study_results.json!

Merges the new results into study_results.json and regenerates the full comparison figure.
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

from zerobulk.core.advection_2d import AdvectJEPAWorldModel
from zerobulk.domains.world_model_physics import generate_physics_episodes
from scripts.run_jepa_zerobulk_study import (
    benchmark_cpu_rollout_us,
    evaluate_mpc_planning,
    evaluate_rollouts,
    fit_frozen_kinematic_probe,
    set_seed,
)

RESULTS_DIR = ROOT / "results" / "jepa"


def train_advect_jepa(
    arch: str,
    train_data: Dict[str, np.ndarray],
    steps: int = 360,
    batch_size: int = 32,
    rollout_k: int = 4,
    lr: float = 2.5e-3,
    seed: int = 0,
) -> Tuple[AdvectJEPAWorldModel, float]:
    set_seed(seed)
    rng = np.random.default_rng(seed * 997 + 13)
    m = AdvectJEPAWorldModel(arch=arch, latent_ch=16, action_dim=2)
    opt = torch.optim.AdamW(
        list(m.encoder.parameters()) + list(m.predictor.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    frames = train_data["frames"]
    actions = train_data["actions"]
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


def avg_rollout(list_of_dicts: List[Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for h in list_of_dicts[0].keys():
        out[h] = {
            k: round(float(np.mean([d[h][k] for d in list_of_dicts])), 4)
            for k in list_of_dicts[0][h].keys()
        }
    return out


def plot_showdown(all_res: Dict[str, object]) -> None:
    show_archs = [
        "vit_jepa",
        "conv_resnet_jepa",
        "lehami_jepa",
        "zerobulk_symplectic_jepa",
        "zerobulk_advect_jepa",
        "zerobulk_advect_contact_jepa",
    ]
    labels = {
        "vit_jepa": "ViT-JEPA (84K)",
        "conv_resnet_jepa": "ConvResNet (105K)",
        "lehami_jepa": "LeHami (19.2K)",
        "zerobulk_symplectic_jepa": "ZB-Wave V1 (4.7K)",
        "zerobulk_advect_jepa": "ZB-Advect (0-sp)",
        "zerobulk_advect_contact_jepa": "ZB-Advect+144dw",
    }
    palette = {
        "vit_jepa": "#88c0d0",
        "conv_resnet_jepa": "#d08770",
        "lehami_jepa": "#b48ead",
        "zerobulk_symplectic_jepa": "#bf616a",
        "zerobulk_advect_jepa": "#a3be8c",
        "zerobulk_advect_contact_jepa": "#ebcb8b",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#3b4252")

    std = all_res["standard_data_300ep"]
    low = all_res["low_data_40ep"]
    hs = [1, 5, 10, 20, 40]

    # Panel 1: Physical Position R^2 (H = 1 -> 40)
    ax = axes[0, 0]
    for a in show_archs:
        lw = 2.8 if "advect" in a else 1.9
        ls = "-" if "advect" in a else "--"
        vals = [std[a]["id_rollout"][str(h)]["pos_r2"] for h in hs]
        ax.plot(hs, vals, "o" + ls, linewidth=lw, color=palette[a], label=labels[a])
    ax.axvline(4.0, color="#d8dee9", linestyle=":", alpha=0.6)
    ax.axhline(0.0, color="#bf616a", linestyle="--", alpha=0.45)
    ax.set_xlabel("Open-Loop Imagined Horizon H (Trained K=4)", color="#e5e9f0")
    ax.set_ylabel("Frozen Probe Physical Position R^2", color="#e5e9f0")
    ax.set_title("Test 1: Long-Horizon Physical Tracking (H=1->40)", color="#eceff4", fontsize=11, fontweight="bold")
    ax.set_ylim(-1.1, 1.05)
    ax.grid(True, alpha=0.2, color="#d8dee9")
    ax.legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 2: Low-Data (40ep) & OOD Generalization (H=10 Pos R^2 / Cosine)
    ax = axes[0, 1]
    x2 = np.arange(len(show_archs))
    w = 0.25
    id_r2 = [max(-0.2, std[a]["id_rollout"]["10"]["pos_r2"]) for a in show_archs]
    lo_r2 = [max(-0.2, low[a]["id_rollout"]["10"]["pos_r2"]) for a in show_archs]
    p3_r2 = [max(-0.2, std[a]["ood_3puck_rollout"]["10"]["pos_r2"]) for a in show_archs]
    ax.bar(x2 - w, id_r2, w, label="ID 300ep (H=10)", color="#88c0d0")
    ax.bar(x2, lo_r2, w, label="Low-Data 40ep (H=10)", color="#a3be8c")
    ax.bar(x2 + w, p3_r2, w, label="OOD 3-Puck+4-Obs (H=10)", color="#ebcb8b")
    ax.axhline(0.0, color="#d8dee9", linewidth=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels([labels[a].replace(" (", "\n(") for a in show_archs], fontsize=7.5, color="#e5e9f0")
    ax.set_ylabel("Frozen Probe Pos R^2 @ H=10 (clipped at -0.2)", color="#e5e9f0")
    ax.set_title("Tests 3 & 4: Low-Data & OOD Multi-Body Tracking", color="#eceff4", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.25, 0.95)
    ax.legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 3: Latent Stability (H=1 -> 40 Latent MSE, Log Scale — shows zero blow-up!)
    ax = axes[1, 0]
    for a in show_archs:
        lw = 2.8 if "advect" in a else 1.8
        mses = [std[a]["id_rollout"][str(h)]["latent_mse"] for h in hs]
        ax.plot(hs, mses, "s-", linewidth=lw, color=palette[a], label=labels[a])
    ax.set_yscale("log")
    ax.set_xlabel("Open-Loop Horizon H (steps)", color="#e5e9f0")
    ax.set_ylabel("Target Latent MSE (Log Scale, lower = better)", color="#e5e9f0")
    ax.set_title("Test 2: Long-Horizon Rollout Stability (Zero Blow-Up)", color="#eceff4", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2, color="#d8dee9")
    ax.legend(fontsize=7.5, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    # Panel 4: Downstream MPC Goal Distance vs Single-Step CPU Latency
    ax = axes[1, 1]
    rand_d = all_res["random_mpc_dist"]
    for a in show_archs:
        lat = std[a]["rollout_step_us"]
        dist = std[a]["mpc"]["mean_final_dist"]
        pk = std[a]["params"]["predictor_params"] / 1000.0
        ax.scatter(lat, dist, s=110 + pk * 1.4, color=palette[a], edgecolors="#eceff4", linewidth=1.3, zorder=5)
        ax.annotate(f"{labels[a]}\n({lat:.0f}us, d={dist:.3f})", (lat, dist), textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#eceff4")
    ax.axhline(rand_d, color="#bf616a", linestyle="--", linewidth=1.2, label=f"Random Actions ({rand_d:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("Single-Step CPU Rollout Latency (us, Log Scale)", color="#e5e9f0")
    ax.set_ylabel("MPC Final Distance to Goal (lower = better)", color="#e5e9f0")
    ax.set_title("Test 5: Pareto Frontier — MPC Control vs CPU Speed", color="#eceff4", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.2, color="#d8dee9")
    ax.legend(fontsize=8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0")

    plt.tight_layout()
    out_png = RESULTS_DIR / "jepa_advect_showdown.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved showdown plot -> {out_png}", flush=True)


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()

    # Regenerate EXACT same datasets with identical seeds (101/202/303/404)!
    tr_full = generate_physics_episodes(300, ep_len=44, grid_size=16, n_pucks=1, n_obstacles=2, seed=101)
    tr_low = {k: v[:40].copy() for k, v in tr_full.items()}
    val_id = generate_physics_episodes(64, ep_len=44, grid_size=16, n_pucks=1, n_obstacles=2, seed=202)
    val_ood_3p = generate_physics_episodes(64, ep_len=44, grid_size=16, n_pucks=3, n_obstacles=4, seed=303)
    val_ood_24 = generate_physics_episodes(48, ep_len=44, grid_size=24, n_pucks=1, n_obstacles=2, seed=404)

    res_path = RESULTS_DIR / "study_results.json"
    all_res = json.loads(res_path.read_text(encoding="utf-8"))

    new_archs = ["zerobulk_advect_jepa", "zerobulk_advect_contact_jepa"]

    print("=" * 80, flush=True)
    print("JEPA SHOWDOWN: SEMI-LAGRANGIAN BFECC ZERO-BULK vs SAVED SOTA BASELINES", flush=True)
    print("=" * 80, flush=True)

    for arch in new_archs:
        # --- Regime A: Standard 300 episodes, 360 steps, 2 seeds ---
        seed_id, seed_3p, seed_24, seed_mpc, seed_pr2, seed_t = [], [], [], [], [], []
        bd = None
        lat_us = 0.0
        for sd in [0, 1]:
            m, tr_s = train_advect_jepa(arch, tr_full, steps=360, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd)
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
            seed_pr2.append(pr2)
            seed_t.append(tr_s)

        avg_id = avg_rollout(seed_id)
        avg_3p = avg_rollout(seed_3p)
        avg_24 = avg_rollout(seed_24)
        avg_mpc = {
            "mean_final_dist": round(float(np.mean([d["mean_final_dist"] for d in seed_mpc])), 4),
            "plan_ms_per_step": round(float(np.mean([d["plan_ms_per_step"] for d in seed_mpc])), 2),
        }

        all_res["standard_data_300ep"][arch] = {
            "params": bd,
            "train_sec": round(float(np.mean(seed_t)), 1),
            "encoder_probe_r2": round(float(np.mean(seed_pr2)), 4),
            "rollout_step_us": lat_us,
            "id_rollout": avg_id,
            "ood_3puck_rollout": avg_3p,
            "ood_24x24_rollout": avg_24,
            "mpc": avg_mpc,
        }
        print(
            f"  [REGIME A | {arch:28s}] pred={bd['predictor_params']:5d} (sp={bd['predictor_spatial_bulk_params']:3d}) | "
            f"PosR2@1/5/10/20/40={avg_id['1']['pos_r2']:.2f}/{avg_id['5']['pos_r2']:.2f}/{avg_id['10']['pos_r2']:.2f}/{avg_id['20']['pos_r2']:.2f}/{avg_id['40']['pos_r2']:.2f} | "
            f"Cos@10 ID={avg_id['10']['latent_cos']:.3f} 3P={avg_3p['10']['latent_cos']:.3f} 24x24={avg_24['10']['latent_cos']:.3f} | "
            f"MPC={avg_mpc['mean_final_dist']:.3f} ({avg_mpc['plan_ms_per_step']:.0f}ms) | {lat_us:.0f}us | {np.mean(seed_t):.1f}s",
            flush=True,
        )

        # --- Regime B: Low-Data 40 episodes, 280 steps, 2 seeds ---
        low_seeds = []
        for sd in [0, 1]:
            m_lo, _ = train_advect_jepa(arch, tr_low, steps=280, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd)
            probe_lo, _ = fit_frozen_kinematic_probe(m_lo, tr_low, max_frames=800)
            low_seeds.append(evaluate_rollouts(m_lo, probe_lo, val_id, horizons=[1, 5, 10, 20]))
        avg_lo = avg_rollout(low_seeds)
        all_res["low_data_40ep"][arch] = {"id_rollout": avg_lo}
        print(
            f"  [REGIME B | {arch:28s}] Low-Data (40ep) | "
            f"PosR2@1/5/10/20={avg_lo['1']['pos_r2']:.2f}/{avg_lo['5']['pos_r2']:.2f}/{avg_lo['10']['pos_r2']:.2f}/{avg_lo['20']['pos_r2']:.2f} | "
            f"Cos@10={avg_lo['10']['latent_cos']:.3f}",
            flush=True,
        )

    res_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nMerged results -> {res_path}", flush=True)
    plot_showdown(all_res)
    print(f"=== SHOWDOWN COMPLETE in {round(time.perf_counter() - t_all, 1)}s ===", flush=True)


if __name__ == "__main__":
    main()
