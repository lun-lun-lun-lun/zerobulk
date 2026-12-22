"""Targeted V2 Diagnostic & Fix for MEA 2A (75% ceiling & 6-hr dead-electrode drift).

V1 Diagnostic:
  1. ZeroBulkClifford hit a hard ~75% ceiling on 4-class MEA (CW spiral, CCW spiral,
     Outward radial, Inward radial) even when scaling boundary params 10x (1K -> 11K).
     Hypothesis: global spatial mean of Poynting flux <s*v> vanishes by symmetry for
     BOTH outward and inward radial waves, collapsing Class 2 vs Class 3 to 50/50
     ((100+100+50+50)/4 = 75%).
     0-Param Clifford Fix: add the exact scalar divergence of Poynting flux
     div(s*v) = (D (s*v))_s (positive for outward sources, negative for inward sinks!).
  2. Under 6-hr drift (12% dead zero electrodes), finite differences next to dead holes
     create artificial gradient spikes.
     0-Param Hardware Fix: detect dead channels (temporal std < 0.05) and fill with
     4-neighbor live average before wave propagation.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from zerobulk.data.mea_biocomputing import simulate_fhn_mea_batch
from zerobulk.models.clifford_pde import (
    AnalyticalCliffordDiracBulk,
    clifford_dirac_spatial_odd_to_even,
    count_params,
)


def inpaint_dead_electrodes_0param(x_seq: torch.Tensor, std_thresh: float = 0.08) -> torch.Tensor:
    """0-parameter dead-electrode detector + 4-neighbor spatial interpolation."""
    # x_seq: (N, T, H, W)
    el_std = x_seq.std(dim=1, keepdim=True)  # (N, 1, H, W)
    alive = (el_std > std_thresh).float()
    if float(alive.min()) > 0.5:
        return x_seq
    # 4-neighbor sum of live electrodes
    xp = F.pad(x_seq * alive, (1, 1, 1, 1), mode="replicate")
    ap = F.pad(alive, (1, 1, 1, 1), mode="replicate")
    neigh_sum = xp[..., :-2, 1:-1] + xp[..., 2:, 1:-1] + xp[..., 1:-1, :-2] + xp[..., 1:-1, 2:]
    neigh_cnt = (ap[..., :-2, 1:-1] + ap[..., 2:, 1:-1] + ap[..., 1:-1, :-2] + ap[..., 1:-1, 2:]).clamp(min=1.0)
    filled = neigh_sum / neigh_cnt
    return x_seq * alive + filled * (1.0 - alive)


class ZeroBulkCliffordV2MEA(nn.Module):
    """V2 0-Bulk-Param Clifford-Dirac Classifier with exact Poynting Divergence div(s*v)
    and 0-param dead-electrode neighbor inpainting."""

    def __init__(self, n_bands: int = 6, boundary_rank: int = 12, use_poynting_div: bool = True, use_inpaint: bool = True):
        super().__init__()
        self.use_poynting_div = use_poynting_div
        self.use_inpaint = use_inpaint
        self.bulk = AnalyticalCliffordDiracBulk(
            n_bands=n_bands,
            sfreq=10.0,
            freq_range=(0.15, 2.0),
            speed_range=(0.12, 0.52),
            damping_range=(0.06, 0.25),
        )
        n_inv_groups = 7 if use_poynting_div else 6
        feat_dim = n_inv_groups * n_bands * 3
        self.boundary = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.15),
            nn.Linear(feat_dim, boundary_rank),
            nn.GELU(),
            nn.Linear(boundary_rank, 4),
        )

    @torch.no_grad()
    def extract_features(self, x_seq: torch.Tensor) -> torch.Tensor:
        if self.use_inpaint:
            x_seq = inpaint_dead_electrodes_0param(x_seq)
        out = self.bulk.forward_trajectory(x_seq)
        inv = out["invariants"]  # (N, 6*B, H, W): [e_even, e_odd, chir, fx, fy, sb]
        B = self.bulk.n_bands
        if self.use_poynting_div:
            fx = inv[:, 3 * B : 4 * B]
            fy = inv[:, 4 * B : 5 * B]
            # Exact 0-param scalar grade of D(Poynting flux) = div(s*v)!
            poynting_div, _ = clifford_dirac_spatial_odd_to_even(fx, fy, pad_mode="replicate")
            inv = torch.cat([inv, torch.asinh(poynting_div)], dim=1)
        return torch.cat([inv.mean((2, 3)), inv.std((2, 3)), inv.abs().mean((2, 3))], dim=1)

    def forward_head(self, feat: torch.Tensor) -> torch.Tensor:
        return self.boundary(feat)


def run_ablation() -> None:
    torch.set_num_threads(2)
    tr = simulate_fhn_mea_batch(800, seed=1001, drift_mode=False)
    te = simulate_fhn_mea_batch(320, seed=2002, drift_mode=False)
    dr_cal = simulate_fhn_mea_batch(32, seed=3003, drift_mode=True)
    dr_te = simulate_fhn_mea_batch(320, seed=4004, drift_mode=True)

    configs = [
        ("V1 (No div(sv), No Inpaint)", False, False),
        ("V2a (+Poynting div(sv) only)", True, False),
        ("V2b (+Poynting div(sv) + 0-Param Inpaint)", True, True),
    ]

    out_results = {}
    for label, use_div, use_inp in configs:
        clean_accs, dr_zs_accs, dr_fs_accs, class_accs = [], [], [], []
        n_p = 0
        for sd in [0, 1, 2]:
            torch.manual_seed(sd)
            np.random.seed(sd)
            m = ZeroBulkCliffordV2MEA(n_bands=6, boundary_rank=12, use_poynting_div=use_div, use_inpaint=use_inp)
            n_p = count_params(m)
            f_tr = m.extract_features(torch.from_numpy(tr["X_cls"]))
            f_te = m.extract_features(torch.from_numpy(te["X_cls"]))
            f_dcal = m.extract_features(torch.from_numpy(dr_cal["X_cls"]))
            f_dte = m.extract_features(torch.from_numpy(dr_te["X_cls"]))

            opt = torch.optim.AdamW(m.boundary.parameters(), lr=6e-3, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
            dl = DataLoader(TensorDataset(f_tr, torch.from_numpy(tr["y_class"])), batch_size=32, shuffle=True)
            m.train()
            for _ in range(80):
                for fb, yb in dl:
                    opt.zero_grad()
                    F.cross_entropy(m.forward_head(fb), yb).backward()
                    opt.step()
                sched.step()

            m.eval()
            with torch.no_grad():
                p_te = m.forward_head(f_te).argmax(1).numpy()
                p_dz = m.forward_head(f_dte).argmax(1).numpy()
            clean_accs.append(float((p_te == te["y_class"]).mean()))
            dr_zs_accs.append(float((p_dz == dr_te["y_class"]).mean()))
            # Per-class accuracy on clean
            per_c = [float((p_te[te["y_class"] == c] == c).mean()) for c in range(4)]
            class_accs.append(per_c)

            # 32-shot calibration on drifted culture
            opt2 = torch.optim.AdamW(m.boundary.parameters(), lr=5e-3, weight_decay=5e-3)
            yb_cal = torch.from_numpy(dr_cal["y_class"])
            m.train()
            for _ in range(50):
                opt2.zero_grad()
                F.cross_entropy(m.forward_head(f_dcal), yb_cal).backward()
                opt2.step()
            m.eval()
            with torch.no_grad():
                p_df = m.forward_head(f_dte).argmax(1).numpy()
            dr_fs_accs.append(float((p_df == dr_te["y_class"]).mean()))

        mean_per_c = np.mean(class_accs, axis=0).tolist()
        out_results[label] = {
            "params": n_p,
            "bulk_params": 0,
            "clean_acc": float(np.mean(clean_accs)),
            "drift_zs_acc": float(np.mean(dr_zs_accs)),
            "drift_32shot_acc": float(np.mean(dr_fs_accs)),
            "per_class_clean": [round(x * 100, 1) for x in mean_per_c],
        }
        print(
            f"[{label:42s}] params={n_p:4d} (0 bulk) | "
            f"Clean={np.mean(clean_accs)*100:5.2f}% (CW/CCW/Out/In={out_results[label]['per_class_clean']}) | "
            f"Drift ZS={np.mean(dr_zs_accs)*100:5.2f}% -> 32-Shot={np.mean(dr_fs_accs)*100:5.2f}%"
        )

    out_path = ROOT / "results" / "mea_v2_ablation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_results, f, indent=2)
    print(f"Saved V2 ablation -> {out_path}")


if __name__ == "__main__":
    run_ablation()
