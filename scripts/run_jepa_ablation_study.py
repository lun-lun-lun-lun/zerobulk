"""Paper-A Surgical Leave-One-Out Ablation Study for ZeroBulkAdvectJEPA (3 Seeds).

Quantifies the exact causal contribution of each 0-parameter physical mechanism
in ZeroBulkAdvectJEPAPredictor (all strictly 0 learned spatial bulk params):
  1. Full_ZeroBulkAdvect  (BFECC + Lucas-Kanade + Ray-Lookahead + Agent-Gate + Multi-Field Split)
  2. No_BFECC_Clamp       (1st-order bilinear grid_sample instead of 2nd-order BFECC + clamp)
  3. No_LucasKanade       (zero initial flow instead of 0-param closed-form LK optical flow)
  4. No_RayLookahead      (no forward ray sampling x+v or surface normals into 1x1 boundary)
  5. No_AgentGate         (no agent-masked velocity kick before advection)
  6. No_MultiFieldSplit   (advect all 16 channels together instead of matter/static/wave split)

Evaluates 3 seeds (mean +/- std) on:
  - ID Open-Loop Rollouts (H = 1, 5, 10, 20, 40)
  - OOD 3-Puck + 4-Obstacle (H = 10, 20)
  - OOD Zero-Shot 24x24 Grid (H = 10, 20)
  - Low-Data 40-Episode Sample Efficiency (H = 10, 2 seeds)
  - Downstream Receding-Horizon MPC Goal Steering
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

from scripts.run_jepa_zerobulk_study import (
    evaluate_mpc_planning,
    evaluate_rollouts,
    fit_frozen_kinematic_probe,
    set_seed,
)
from zerobulk.core.advection_2d import AdvectJEPAWorldModel
from zerobulk.domains.world_model_physics import generate_physics_episodes

RESULTS_DIR = ROOT / "results" / "jepa"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ABLATION_CONFIGS: List[Tuple[str, Dict[str, bool]]] = [
    ("Full_ZeroBulkAdvect",  dict(use_bfecc=True,  use_lucas_kanade=True,  use_ray_lookahead=True,  use_agent_gate=True,  use_multifield_split=True)),
    ("No_BFECC_Clamp",       dict(use_bfecc=False, use_lucas_kanade=True,  use_ray_lookahead=True,  use_agent_gate=True,  use_multifield_split=True)),
    ("No_LucasKanade",       dict(use_bfecc=True,  use_lucas_kanade=False, use_ray_lookahead=True,  use_agent_gate=True,  use_multifield_split=True)),
    ("No_RayLookahead",      dict(use_bfecc=True,  use_lucas_kanade=True,  use_ray_lookahead=False, use_agent_gate=True,  use_multifield_split=True)),
    ("No_AgentGate",         dict(use_bfecc=True,  use_lucas_kanade=True,  use_ray_lookahead=True,  use_agent_gate=False, use_multifield_split=True)),
    ("No_MultiFieldSplit",   dict(use_bfecc=True,  use_lucas_kanade=True,  use_ray_lookahead=True,  use_agent_gate=True,  use_multifield_split=False)),
]


def train_variant(
    pred_kwargs: Dict[str, bool],
    train_data: Dict[str, np.ndarray],
    steps: int = 360,
    batch_size: int = 32,
    rollout_k: int = 4,
    lr: float = 2.5e-3,
    seed: int = 0,
) -> Tuple[AdvectJEPAWorldModel, float]:
    set_seed(seed)
    rng = np.random.default_rng(seed * 997 + 13)
    m = AdvectJEPAWorldModel("zerobulk_advect_jepa", latent_ch=16, action_dim=2, **pred_kwargs)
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


def _mean_std(vals: List[float]) -> Dict[str, float]:
    return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}


def plot_ablation(res: Dict[str, object]) -> None:
    names = [n for n, _ in ABLATION_CONFIGS]
    label_map = {
        "Full_ZeroBulkAdvect": "Full\n(All 5 On)",
        "No_BFECC_Clamp": "No BFECC\n(Bilinear)",
        "No_LucasKanade": "No Lucas-\nKanade",
        "No_RayLookahead": "No Ray\nLookahead",
        "No_AgentGate": "No Agent\nGate",
        "No_MultiFieldSplit": "No Split\n(Pure 16ch)",
    }
    short = [label_map.get(n, n) for n in names]
    ab = res["ablations"]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.8), dpi=150)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#171b24")
        ax.tick_params(colors="#d8dee9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#3b4252")

    x = np.arange(len(names))

    # Panel 1: ID H=10 & Low-Data 40ep H=10 Pos R^2 (mean +/- std)
    id10_m = [ab[n]["id_h10_r2"]["mean"] for n in names]
    id10_s = [ab[n]["id_h10_r2"]["std"] for n in names]
    lo10_m = [ab[n]["low40_h10_r2"]["mean"] for n in names]
    lo10_s = [ab[n]["low40_h10_r2"]["std"] for n in names]
    axes[0].bar(x - 0.19, id10_m, 0.36, yerr=id10_s, capsize=3, color="#88c0d0", label="ID 300ep (H=10)")
    axes[0].bar(x + 0.19, lo10_m, 0.36, yerr=lo10_s, capsize=3, color="#a3be8c", label="Low-Data 40ep (H=10)")
    axes[0].axhline(0.627, color="#d08770", linestyle="--", linewidth=1.3, label="ConvResNet 105K (300ep)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, fontsize=8.5, color="#e5e9f0")
    axes[0].set_ylabel("Frozen Probe Physical Position R^2", color="#e5e9f0")
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_title("Ablation: ID & Low-Data Rollout (H=10)", color="#eceff4", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=7.8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="upper left")

    # Panel 2: Zero-Shot OOD 3-Puck & 24x24 Pos R^2 @ H=10
    p3_m = [ab[n]["ood_3puck_h10_r2"]["mean"] for n in names]
    p3_s = [ab[n]["ood_3puck_h10_r2"]["std"] for n in names]
    g24_m = [ab[n]["ood_24x24_h10_r2"]["mean"] for n in names]
    g24_s = [ab[n]["ood_24x24_h10_r2"]["std"] for n in names]
    axes[1].bar(x - 0.19, p3_m, 0.36, yerr=p3_s, capsize=3, color="#ebcb8b", label="OOD 3-Puck+4-Obs (H=10)")
    axes[1].bar(x + 0.19, g24_m, 0.36, yerr=g24_s, capsize=3, color="#b48ead", label="OOD 24x24 Grid (H=10)")
    axes[1].axhline(0.156, color="#d08770", linestyle="--", linewidth=1.3, label="ConvResNet 105K (3-Puck)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, fontsize=8.5, color="#e5e9f0")
    axes[1].set_ylabel("Zero-Shot OOD Pos R^2 @ H=10", color="#e5e9f0")
    axes[1].set_ylim(0.0, 1.18)
    axes[1].set_title("Ablation: Zero-Shot OOD Generalization", color="#eceff4", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=7.8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="upper left")

    # Panel 3: Downstream MPC Goal Distance (lower = better!)
    mpc_m = [ab[n]["mpc_dist"]["mean"] for n in names]
    mpc_s = [ab[n]["mpc_dist"]["std"] for n in names]
    colors = [
        "#a3be8c" if v < 0.454 else "#bf616a"
        for v in mpc_m
    ]
    axes[2].bar(x, mpc_m, 0.55, yerr=mpc_s, capsize=3, color=colors)
    axes[2].axhline(0.454, color="#b48ead", linestyle="--", linewidth=1.3, label="LeHami / ConvResNet (~0.455)")
    axes[2].axhline(0.716, color="#bf616a", linestyle=":", linewidth=1.3, label="Random Actions (0.716)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short, fontsize=8.5, color="#e5e9f0")
    axes[2].set_ylabel("MPC Final Distance to Goal (lower = better)", color="#e5e9f0")
    axes[2].set_title("Ablation: Downstream MPC Control", color="#eceff4", fontsize=11, fontweight="bold")
    axes[2].set_ylim(0.0, 1.12)
    axes[2].legend(fontsize=7.8, facecolor="#1e222d", edgecolor="#3b4252", labelcolor="#e5e9f0", loc="upper right")

    plt.tight_layout()
    out_png = RESULTS_DIR / "jepa_ablation_summary.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved ablation figure -> {out_png}", flush=True)


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()

    tr_full = generate_physics_episodes(300, ep_len=44, grid_size=16, n_pucks=1, n_obstacles=2, seed=101)
    tr_low = {k: v[:40].copy() for k, v in tr_full.items()}
    val_id = generate_physics_episodes(64, ep_len=44, grid_size=16, n_pucks=1, n_obstacles=2, seed=202)
    val_ood_3p = generate_physics_episodes(64, ep_len=44, grid_size=16, n_pucks=3, n_obstacles=4, seed=303)
    val_ood_24 = generate_physics_episodes(48, ep_len=44, grid_size=24, n_pucks=1, n_obstacles=2, seed=404)

    print("=" * 84, flush=True)
    print("PAPER-A SURGICAL LEAVE-ONE-OUT ABLATION STUDY (3 SEEDS REGIME A, 2 SEEDS LOW-DATA)", flush=True)
    print("=" * 84, flush=True)

    ab_results: Dict[str, Dict[str, object]] = {}

    for name, flags in ABLATION_CONFIGS:
        id_h1, id_h5, id_h10, id_h20, id_h40 = [], [], [], [], []
        id_mse40, p3_h10, p3_h20, g24_h10, g24_h20, mpc_d = [], [], [], [], [], []
        t_secs = []

        for sd in [0, 1, 2]:
            m, tr_s = train_variant(flags, tr_full, steps=360, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd)
            probe, _ = fit_frozen_kinematic_probe(m, tr_full)
            r_id = evaluate_rollouts(m, probe, val_id, horizons=[1, 5, 10, 20, 40])
            r_3p = evaluate_rollouts(m, probe, val_ood_3p, horizons=[10, 20])
            r_24 = evaluate_rollouts(m, probe, val_ood_24, horizons=[10, 20])
            mpc = evaluate_mpc_planning(m, probe)

            id_h1.append(r_id["1"]["pos_r2"])
            id_h5.append(r_id["5"]["pos_r2"])
            id_h10.append(r_id["10"]["pos_r2"])
            id_h20.append(r_id["20"]["pos_r2"])
            id_h40.append(r_id["40"]["pos_r2"])
            id_mse40.append(r_id["40"]["latent_mse"])
            p3_h10.append(r_3p["10"]["pos_r2"])
            p3_h20.append(r_3p["20"]["pos_r2"])
            g24_h10.append(r_24["10"]["pos_r2"])
            g24_h20.append(r_24["20"]["pos_r2"])
            mpc_d.append(mpc["mean_final_dist"])
            t_secs.append(tr_s)

        # Low-Data 40ep (2 seeds)
        lo_h10, lo_h20 = [], []
        for sd in [0, 1]:
            m_lo, _ = train_variant(flags, tr_low, steps=280, batch_size=32, rollout_k=4, lr=2.5e-3, seed=sd)
            probe_lo, _ = fit_frozen_kinematic_probe(m_lo, tr_low, max_frames=800)
            r_lo = evaluate_rollouts(m_lo, probe_lo, val_id, horizons=[10, 20])
            lo_h10.append(r_lo["10"]["pos_r2"])
            lo_h20.append(r_lo["20"]["pos_r2"])

        ab_results[name] = {
            "flags": flags,
            "id_h1_r2": _mean_std(id_h1),
            "id_h5_r2": _mean_std(id_h5),
            "id_h10_r2": _mean_std(id_h10),
            "id_h20_r2": _mean_std(id_h20),
            "id_h40_r2": _mean_std(id_h40),
            "id_h40_latent_mse": _mean_std(id_mse40),
            "ood_3puck_h10_r2": _mean_std(p3_h10),
            "ood_3puck_h20_r2": _mean_std(p3_h20),
            "ood_24x24_h10_r2": _mean_std(g24_h10),
            "ood_24x24_h20_r2": _mean_std(g24_h20),
            "low40_h10_r2": _mean_std(lo_h10),
            "low40_h20_r2": _mean_std(lo_h20),
            "mpc_dist": _mean_std(mpc_d),
            "train_sec": round(float(np.mean(t_secs)), 1),
        }

        print(
            f"  [{name:20s}] ID H=10:{np.mean(id_h10):+.3f}+/-{np.std(id_h10):.3f} | "
            f"H=40:{np.mean(id_h40):+.2f} (MSE={np.mean(id_mse40):.2f}) | "
            f"Low40:{np.mean(lo_h10):+.3f} | 3P:{np.mean(p3_h10):+.3f} | 24x24:{np.mean(g24_h10):+.3f} | "
            f"MPC:{np.mean(mpc_d):.3f}+/-{np.std(mpc_d):.3f} | {np.mean(t_secs):.0f}s",
            flush=True,
        )

    full_out = {
        "ablations": ab_results,
        "total_runtime_sec": round(time.perf_counter() - t_all, 1),
    }
    out_json = RESULTS_DIR / "ablation_results.json"
    out_json.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nSaved ablation JSON -> {out_json}", flush=True)
    plot_ablation(full_out)
    print(f"=== PAPER-A ABLATION STUDY COMPLETE in {full_out['total_runtime_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
