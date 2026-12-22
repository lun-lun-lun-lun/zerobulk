"""Full-Dataset PhysioNet EEGMMIDB (All 109 Subjects) Controlled A/B Benchmark.

Scales Paper 1's real 64-channel human motor-imagery EEG evaluation from 20
subjects (900 trials) to the ENTIRE PhysioNet EEGMMIDB corpus (S001-S109,
pure imagined left- vs. right-fist runs R04, R08, R12).

Includes:
  - Transparent inclusion/exclusion audit (exact 160 Hz, 64-channel, 3-run filter)
  - Exp 1A: Strict Temporal Split (Train R04+R08 -> Test R12) + Hardware Stress
    Test (1-cell Cap Shift + 12% Dead Electrodes), 3 seeds, with paired McNemar
    and bootstrap 95% CI tests across all baselines including CSP+LDA.
  - Exp 1B: Strictly Unseen Human Subjects Zero-Shot -> 15-Shot Daily Calibration
    (80/20 subject split: ~84 training humans -> ~21 strictly unseen humans, 3 seeds),
    including both Full-FT and Head-Only Frozen EEGNet controls + paired Wilcoxon
    and t-tests across unseen human subjects.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from zerobulk.data.edf_reader import (
    EEGMIDatasetBundle,
    bandpass_filter,
    download_eegmmidb,
    map_eeg_to_cortical_grid,
    read_edf_plus,
)
from zerobulk.models.clifford_pde import (
    EEGNetBaseline,
    SpatioTemporalCNNBaseline,
    SpatioTemporalTransformerBaseline,
    ZeroBulkCliffordClassifier,
    count_params,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = RESULTS_DIR / "physionet_109_results.json"
OUT_PNG = RESULTS_DIR / "physionet_109_summary.png"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# 1. Full 109-Subject Loader with Transparent Inclusion/Exclusion Audit
# =============================================================================

def load_all_109_physionet(
    data_dir: Path,
    runs: List[int] = [4, 8, 12],
    tmin: float = 0.5,
    tmax: float = 3.5,
    downsample: int = 2,
    low_hz: float = 4.0,
    high_hz: float = 38.0,
) -> Tuple[EEGMIDatasetBundle, Dict[str, object]]:
    subjects = list(range(1, 110))
    t0 = time.perf_counter()
    print(f"[Download] Ensuring PhysioNet EEGMMIDB S001-S109 runs {runs} ({len(subjects)*len(runs)} EDF files)...", flush=True)
    paths = download_eegmmidb(data_dir, subjects, runs, max_workers=8)
    dl_sec = time.perf_counter() - t0
    print(f"[Download] All {len(paths)} EDF files ready in {dl_sec:.1f}s.", flush=True)

    target_sfreq = 160.0
    all_grids: List[np.ndarray] = []
    all_chans: List[np.ndarray] = []
    all_y: List[int] = []
    all_subj: List[int] = []
    all_run: List[int] = []
    ref_ch_names: Optional[List[str]] = None
    ref_mask: Optional[np.ndarray] = None

    included_subjects: List[int] = []
    excluded_subjects: Dict[str, str] = {}

    for s in subjects:
        subj_grids: List[np.ndarray] = []
        subj_chans: List[np.ndarray] = []
        subj_y: List[int] = []
        subj_runs: List[int] = []
        skip_reason: Optional[str] = None

        for r in runs:
            try:
                rec = read_edf_plus(paths[(s, r)])
            except Exception as exc:
                skip_reason = f"parse_error_R{r:02d}: {exc}"
                break

            if abs(rec.sfreq - target_sfreq) > 1.0:
                skip_reason = f"sfreq={rec.sfreq:.1f}Hz (expected 160Hz)"
                break
            if rec.signals.shape[0] != 64:
                skip_reason = f"n_channels={rec.signals.shape[0]} (expected 64)"
                break

            if ref_ch_names is None:
                ref_ch_names = rec.ch_names

            sig = rec.signals - rec.signals.mean(axis=-1, keepdims=True)
            sig = bandpass_filter(sig, rec.sfreq, low_hz=low_hz, high_hz=high_hz)
            sig = sig - sig.mean(axis=0, keepdims=True)
            std = sig.std(axis=-1, keepdims=True) + 1e-6
            sig = np.clip(sig / std, -8.0, 8.0)

            n_total = sig.shape[1]
            start_off = int(round(tmin * rec.sfreq))
            end_off = int(round(tmax * rec.sfreq))
            epoch_len = end_off - start_off

            run_count = 0
            for onset, _dur, label in rec.events:
                if label not in ("T1", "T2"):
                    continue
                i0 = int(round(onset * rec.sfreq)) + start_off
                i1 = i0 + epoch_len
                if i0 < 0 or i1 > n_total:
                    continue
                ep = sig[:, i0:i1:downsample]
                if ep.shape != (64, epoch_len // downsample):
                    continue
                grid, mask = map_eeg_to_cortical_grid(ep, rec.ch_names)
                if ref_mask is None:
                    ref_mask = mask
                subj_chans.append(ep.astype(np.float32))
                subj_grids.append(grid.astype(np.float32))
                subj_y.append(0 if label == "T1" else 1)
                subj_runs.append(r)
                run_count += 1

            if run_count < 6:
                skip_reason = f"too_few_trials_R{r:02d} ({run_count})"
                break

        if skip_reason is not None:
            excluded_subjects[f"S{s:03d}"] = skip_reason
            continue

        included_subjects.append(s)
        all_grids.extend(subj_grids)
        all_chans.extend(subj_chans)
        all_y.extend(subj_y)
        all_subj.extend([s] * len(subj_y))
        all_run.extend(subj_runs)

    assert ref_ch_names is not None and ref_mask is not None
    bundle = EEGMIDatasetBundle(
        X_grid=np.stack(all_grids, axis=0),
        X_chan=np.stack(all_chans, axis=0),
        y=np.array(all_y, dtype=np.int64),
        subject_ids=np.array(all_subj, dtype=np.int64),
        run_ids=np.array(all_run, dtype=np.int64),
        scalp_mask=ref_mask,
        ch_names=ref_ch_names,
        sfreq=target_sfreq / downsample,
    )
    audit = {
        "total_physionet_subjects": 109,
        "included_subjects_count": len(included_subjects),
        "excluded_subjects_count": len(excluded_subjects),
        "excluded_subjects": excluded_subjects,
        "included_subject_ids": included_subjects,
        "total_trials": int(len(bundle.y)),
        "class_balance": {"left_T1": int((bundle.y == 0).sum()), "right_T2": int((bundle.y == 1).sum())},
        "sfreq_hz": float(bundle.sfreq),
    }
    print(
        f"[Dataset] Loaded {audit['total_trials']} trials across {audit['included_subjects_count']}/109 subjects "
        f"(excluded {audit['excluded_subjects_count']}: {excluded_subjects})",
        flush=True,
    )
    return bundle, audit


# =============================================================================
# 2. Classic BCI Baseline: Common Spatial Patterns (CSP) + Shrinkage LDA
# =============================================================================

class CSPLDAClassifier:
    """Standard 6-component regularized Common Spatial Patterns + Shrinkage LDA."""

    def __init__(self, n_components: int = 6, reg: float = 1e-4):
        self.n_components = n_components
        self.reg = reg
        self.filters_: Optional[np.ndarray] = None
        self.lda_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    @staticmethod
    def _cov(X: np.ndarray) -> np.ndarray:
        # X: (N, C, T) -> average normalized covariance (C, C)
        covs = np.einsum("nct,ndt->ncd", X, X)
        traces = np.trace(covs, axis1=1, axis2=2)[:, None, None] + 1e-12
        return (covs / traces).mean(axis=0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CSPLDAClassifier":
        c0 = self._cov(X[y == 0])
        c1 = self._cov(X[y == 1])
        c_dim = c0.shape[0]
        eye = np.eye(c_dim, dtype=np.float64)
        c0 = c0.astype(np.float64) + self.reg * eye
        c1 = c1.astype(np.float64) + self.reg * eye
        evals, evecs = scipy.linalg.eigh(c0, c0 + c1)
        order = np.argsort(evals)[::-1]
        evecs = evecs[:, order]
        half = self.n_components // 2
        self.filters_ = np.concatenate([evecs[:, :half], evecs[:, -half:]], axis=1).T.astype(np.float32)
        feats = self._transform(X)
        self.lda_.fit(feats, y)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        assert self.filters_ is not None
        proj = np.einsum("kc,nct->nkt", self.filters_, X)
        var = np.var(proj, axis=-1) + 1e-10
        var /= var.sum(axis=-1, keepdims=True)
        return np.log(var)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.lda_.predict(self._transform(X))

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == y).mean())

    @property
    def n_params(self) -> int:
        # 64 x 6 spatial filters + 6 LDA weights + 1 intercept
        return 64 * self.n_components + self.n_components + 1


# =============================================================================
# 3. Statistical Helpers (Exact McNemar + Paired Bootstrap 95% CI)
# =============================================================================

def paired_stats_binary(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    """Compare model A vs model B on identical paired binary correctness vectors."""
    a = correct_a.astype(np.int64)
    b = correct_b.astype(np.int64)
    diff = float(a.mean() - b.mean())
    wins_a = int(((a == 1) & (b == 0)).sum())
    wins_b = int(((a == 0) & (b == 1)).sum())
    n_disc = wins_a + wins_b
    p_mcnemar = float(binomtest(wins_a, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    rng = np.random.default_rng(seed)
    n = len(a)
    d_vec = (a - b).astype(np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = d_vec[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    return {
        "diff": diff,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "p_mcnemar": p_mcnemar,
    }


# =============================================================================
# 4. Fast Exact Bulk Extraction & Training Helpers
# =============================================================================

@torch.no_grad()
def extract_zerobulk_invariants(model: ZeroBulkCliffordClassifier, X_grid: np.ndarray, chunk: int = 128) -> torch.Tensor:
    model.eval()
    outs = []
    for i in range(0, len(X_grid), chunk):
        outs.append(model.bulk.forward_trajectory(torch.from_numpy(X_grid[i : i + chunk]))["invariants"])
    return torch.cat(outs, dim=0)


def zerobulk_head_forward(model: ZeroBulkCliffordClassifier, inv: torch.Tensor) -> torch.Tensor:
    sp = model.pool(model.ch_proj(inv)).flatten(1)
    gl = model.global_proj(inv.mean((2, 3)))
    return model.head(model.drop(model.boundary_norm(torch.cat([sp, gl], dim=1))))


def train_zerobulk_from_invariants(
    model: ZeroBulkCliffordClassifier,
    inv_tr: torch.Tensor,
    y_tr: np.ndarray,
    inv_te: torch.Tensor,
    y_te: np.ndarray,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 4e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> Tuple[ZeroBulkCliffordClassifier, np.ndarray, float]:
    set_seed(seed)
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(TensorDataset(inv_tr, torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = F.cross_entropy(zerobulk_head_forward(model, xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    train_sec = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        preds = zerobulk_head_forward(model, inv_te).argmax(dim=1).numpy()
    return model, preds, train_sec


def train_neural_baseline(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> Tuple[nn.Module, np.ndarray, float]:
    set_seed(seed)
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    train_sec = time.perf_counter() - t0
    preds = predict_neural(model, X_te)
    return model, preds, train_sec


@torch.no_grad()
def predict_neural(model: nn.Module, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        preds.append(model(torch.from_numpy(X[i : i + batch_size])).argmax(dim=1).numpy())
    return np.concatenate(preds, axis=0)


def adapt_few_shot(
    model: nn.Module,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    inv_cal: Optional[torch.Tensor] = None,
    steps: int = 40,
    lr: float = 5e-3,
    weight_decay: float = 2e-2,
    boundary_only: bool = False,
) -> Tuple[nn.Module, float]:
    m = copy.deepcopy(model)
    t0 = time.perf_counter()

    if isinstance(m, ZeroBulkCliffordClassifier):
        m.eval()
        if inv_cal is None:
            with torch.no_grad():
                inv_cal = m.bulk.forward_trajectory(torch.from_numpy(X_cal))["invariants"]
        yb = torch.from_numpy(y_cal)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
        m.train()
        for _ in range(steps):
            opt.zero_grad()
            loss = F.cross_entropy(zerobulk_head_forward(m, inv_cal), yb)
            loss.backward()
            opt.step()
        return m, time.perf_counter() - t0

    params = list(m.parameters())
    if boundary_only:
        for p in params:
            p.requires_grad = False
        if hasattr(m, "head"):
            for p in m.head.parameters():
                p.requires_grad = True
        elif hasattr(m, "classifier"):
            for p in m.classifier.parameters():
                p.requires_grad = True
        params = [p for p in m.parameters() if p.requires_grad]

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    xb = torch.from_numpy(X_cal)
    yb = torch.from_numpy(y_cal)
    m.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(m(xb), yb)
        loss.backward()
        opt.step()
    return m, time.perf_counter() - t0


# =============================================================================
# 5. Plotting
# =============================================================================

def plot_summary(results: Dict[str, object]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
    plt.rcParams.update({"font.size": 9.5})

    run12 = results["exp1a_run12"]
    order_a = [
        "ZeroBulkClifford (0-Bulk)",
        "EEGNet-8,2 (BCI Std)",
        "CSP+LDA (6-filter)",
        "B0_LogVar_LogReg",
        "CNN-2D (144K)",
        "Transformer (85K)",
    ]
    labels_a = ["ZeroBulk\n(0-Bulk, 1.8KB)", "EEGNet-8,2\n(4.1KB)", "CSP+LDA\n(0.8KB)", "B0 LogVar\n(0.3KB)", "CNN-2D\n(281KB)", "Transformer\n(167KB)"]
    clean_means = [run12[k]["acc_mean"] * 100 for k in order_a]
    clean_stds = [run12[k]["acc_std"] * 100 for k in order_a]
    drift_means = [run12[k]["drift_acc_mean"] * 100 for k in order_a]
    drift_stds = [run12[k]["drift_acc_std"] * 100 for k in order_a]

    x = np.arange(len(order_a))
    w = 0.36
    ax = axes[0]
    ax.bar(x - w / 2, clean_means, w, yerr=clean_stds, capsize=3, color="#1f77b4", label="Held-Out Run 12")
    ax.bar(x + w / 2, drift_means, w, yerr=drift_stds, capsize=3, color="#ff7f0e", label="1-Cell Shift + 12% Dead")
    ax.axhline(50.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8)
    ax.set_ylim(45, max(clean_means) + 8)
    ax.set_ylabel("Accuracy (%)")
    n_sub = results["dataset_audit"]["included_subjects_count"]
    n_tr = results["dataset_audit"]["total_trials"]
    ax.set_title(f"(A) Full PhysioNet ({n_sub} Humans, {n_tr} Trials)\nStrict Temporal Split (R04+R08 -> R12)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Unseen Subjects Zero-Shot -> 15-Shot
    unseen = results["exp1b_unseen_subjects"]
    order_b = [
        "ZeroBulkClifford (0-Bulk)",
        "EEGNet-8,2 (Head-Only)",
        "EEGNet-8,2 (Full FT)",
        "CNN-2D (144K)",
        "Transformer (85K)",
    ]
    labels_b = ["ZeroBulk\n(0-Bulk)", "EEGNet\n(Head-Only)", "EEGNet\n(Full FT)", "CNN-2D\n(144K)", "Transformer\n(85K)"]
    zs_m = [unseen[k]["zero_shot_mean"] * 100 for k in order_b]
    fs_m = [unseen[k]["few_shot_15_mean"] * 100 for k in order_b]
    gains = [unseen[k]["gain_mean"] * 100 for k in order_b]

    ax2 = axes[1]
    x2 = np.arange(len(order_b))
    ax2.bar(x2 - w / 2, zs_m, w, color="#9ecae1", label="Zero-Shot")
    ax2.bar(x2 + w / 2, fs_m, w, color="#2ca02c", label="15-Shot Calibrated")
    for idx_i, g in enumerate(gains):
        col = "#1a7f37" if g > 0 else "#c92a2a"
        ax2.text(idx_i + w / 2, max(zs_m[idx_i], fs_m[idx_i]) + 0.9, f"{g:+.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color=col)
    ax2.axhline(50.0, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=8)
    ax2.set_ylim(45, max(max(zs_m), max(fs_m)) + 8)
    ax2.set_ylabel("Accuracy (%)")
    n_unseen = results["exp1b_meta"]["n_unseen_subjects"]
    ax2.set_title(f"(B) {n_unseen} Strictly Unseen Humans\nZero-Shot -> 15-Shot Daily Calibration")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Per-Subject 15-Shot Gain Distribution (ZeroBulk vs EEGNet Full FT vs Head-Only)
    ax3 = axes[2]
    zb_gains = np.array(unseen["ZeroBulkClifford (0-Bulk)"]["per_subject_gains"]) * 100
    eg_head_gains = np.array(unseen["EEGNet-8,2 (Head-Only)"]["per_subject_gains"]) * 100
    eg_full_gains = np.array(unseen["EEGNet-8,2 (Full FT)"]["per_subject_gains"]) * 100
    bp = ax3.boxplot(
        [zb_gains, eg_head_gains, eg_full_gains],
        tick_labels=["ZeroBulk\n(0-Bulk)", "EEGNet\n(Head-Only)", "EEGNet\n(Full FT)"],
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.6},
    )
    for patch, color in zip(bp["boxes"], ["#2ca02c", "#1f77b4", "#d62728"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax3.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax3.set_ylabel("Per-Human 15-Shot Calibration Gain (%)")
    ax3.set_title(f"(C) Subject-Level 15-Shot Gain\nAcross {n_unseen} Unseen Humans")
    ax3.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved publication figure to {OUT_PNG}", flush=True)


# =============================================================================
# 6. Main Benchmark Runner
# =============================================================================

def save_checkpoint(payload: Dict[str, object]) -> None:
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    t_all = time.perf_counter()
    seeds = [0, 1, 2]
    eeg, audit = load_all_109_physionet(ROOT / "data" / "eegmmidb")

    results: Dict[str, object] = {
        "dataset_audit": audit,
        "seeds": seeds,
        "exp1a_run12": {},
        "exp1a_pairwise_vs_zerobulk": {},
        "exp1b_meta": {},
        "exp1b_unseen_subjects": {},
    }
    save_checkpoint(results)

    # -------------------------------------------------------------------------
    # EXP 1A: Strict Temporal Split (Train: R04+R08 -> Test: R12)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("EXP 1A: FULL PHYSIONET TEMPORAL SPLIT (Train R04+R08 -> Test R12 + Cap-Drift)", flush=True)
    print("=" * 78, flush=True)

    tr_mask = np.isin(eeg.run_ids, [4, 8])
    te_mask = eeg.run_ids == 12
    Xg_tr, Xg_te = eeg.X_grid[tr_mask], eeg.X_grid[te_mask]
    Xc_tr, Xc_te = eeg.X_chan[tr_mask], eeg.X_chan[te_mask]
    y_tr, y_te = eeg.y[tr_mask], eeg.y[te_mask]
    print(f"  Train trials (R04+R08): {len(y_tr)} | Test trials (R12): {len(y_te)}", flush=True)

    # Identical hardware stress test to Paper 1: 1-cell cap shift + 12% dead electrodes
    rng_drift = np.random.default_rng(777)
    Xg_te_drift = np.roll(Xg_te, shift=(0, 1), axis=(2, 3))
    dead_grid = (rng_drift.random((1, 1, 10, 11)) > 0.12).astype(np.float32)
    Xg_te_drift = Xg_te_drift * dead_grid * eeg.scalp_mask[None, None, :, :]
    dead_ch = (rng_drift.random((1, 64, 1)) > 0.12).astype(np.float32)
    Xc_te_drift = np.roll(Xc_te, shift=1, axis=1) * dead_ch

    # Store pooled per-seed binary correctness for McNemar / bootstrap
    clean_correct_by_model: Dict[str, List[np.ndarray]] = {}
    drift_correct_by_model: Dict[str, List[np.ndarray]] = {}

    # 1. B0 LogVar LogReg
    t0 = time.perf_counter()
    bp_tr = np.log1p(np.var(Xc_tr, axis=-1))
    bp_te = np.log1p(np.var(Xc_te, axis=-1))
    bp_dr = np.log1p(np.var(Xc_te_drift, axis=-1))
    b0_clf = LogisticRegression(max_iter=1000, C=0.2).fit(bp_tr, y_tr)
    b0_t = time.perf_counter() - t0
    b0_pred = b0_clf.predict(bp_te)
    b0_dr_pred = b0_clf.predict(bp_dr)
    b0_acc = float((b0_pred == y_te).mean())
    b0_dr_acc = float((b0_dr_pred == y_te).mean())
    clean_correct_by_model["B0_LogVar_LogReg"] = [(b0_pred == y_te) for _ in seeds]
    drift_correct_by_model["B0_LogVar_LogReg"] = [(b0_dr_pred == y_te) for _ in seeds]
    results["exp1a_run12"]["B0_LogVar_LogReg"] = {
        "params": 130, "bulk_params": 0, "boundary_params": 130, "kb_fp16": 0.25,
        "acc_mean": b0_acc, "acc_std": 0.0, "drift_acc_mean": b0_dr_acc, "drift_acc_std": 0.0, "train_sec": b0_t,
    }
    print(f"  [B0_LogVar_LogReg          ] params=   130 (  0.3 KB) | Run-12={b0_acc*100:.2f}% | Cap-Drift={b0_dr_acc*100:.2f}% | train={b0_t:.2f}s", flush=True)

    # 2. Classic CSP + Shrinkage LDA
    t0 = time.perf_counter()
    csp = CSPLDAClassifier(n_components=6).fit(Xc_tr, y_tr)
    csp_t = time.perf_counter() - t0
    csp_pred = csp.predict(Xc_te)
    csp_dr_pred = csp.predict(Xc_te_drift)
    csp_acc = float((csp_pred == y_te).mean())
    csp_dr_acc = float((csp_dr_pred == y_te).mean())
    clean_correct_by_model["CSP+LDA (6-filter)"] = [(csp_pred == y_te) for _ in seeds]
    drift_correct_by_model["CSP+LDA (6-filter)"] = [(csp_dr_pred == y_te) for _ in seeds]
    results["exp1a_run12"]["CSP+LDA (6-filter)"] = {
        "params": csp.n_params, "bulk_params": 0, "boundary_params": csp.n_params, "kb_fp16": round(csp.n_params * 2 / 1024, 2),
        "acc_mean": csp_acc, "acc_std": 0.0, "drift_acc_mean": csp_dr_acc, "drift_acc_std": 0.0, "train_sec": csp_t,
    }
    print(f"  [CSP+LDA (6-filter)        ] params=   {csp.n_params:3d} (  0.8 KB) | Run-12={csp_acc*100:.2f}% | Cap-Drift={csp_dr_acc*100:.2f}% | train={csp_t:.2f}s", flush=True)

    # 3. ZeroBulkClifford (0-Bulk) — extract 0-param bulk ONCE for all trials (deterministic, 0 learned weights!)
    zb_ctor = lambda: ZeroBulkCliffordClassifier(
        2, 10, 11, n_bands=6, sfreq=80.0, freq_range=(6.0, 32.0),
        spatial_pool=(3, 3), boundary_rank=8, scalp_mask=eeg.scalp_mask, dropout=0.25,
    )
    zb_proto = zb_ctor()
    t_bulk0 = time.perf_counter()
    inv_all_clean = extract_zerobulk_invariants(zb_proto, eeg.X_grid, chunk=128)
    t_bulk_all = time.perf_counter() - t_bulk0
    t_bulk_tr = t_bulk_all * (len(y_tr) / len(eeg.y))
    inv_te_drift = extract_zerobulk_invariants(zb_proto, Xg_te_drift, chunk=128)
    print(f"  [ZeroBulk 0-Param Bulk] Extracted invariants for ALL {len(eeg.y)} trials in {t_bulk_all:.1f}s (train share={t_bulk_tr:.1f}s)", flush=True)

    inv_tr = inv_all_clean[tr_mask]
    inv_te = inv_all_clean[te_mask]

    zb_accs, zb_dr_accs, zb_secs = [], [], []
    clean_correct_by_model["ZeroBulkClifford (0-Bulk)"] = []
    drift_correct_by_model["ZeroBulkClifford (0-Bulk)"] = []
    for sd in seeds:
        m = zb_ctor()
        m, preds, head_sec = train_zerobulk_from_invariants(m, inv_tr, y_tr, inv_te, y_te, epochs=45, batch_size=64, lr=4e-3, weight_decay=1e-2, seed=sd)
        m.eval()
        with torch.no_grad():
            dr_preds = zerobulk_head_forward(m, inv_te_drift).argmax(dim=1).numpy()
        zb_accs.append(float((preds == y_te).mean()))
        zb_dr_accs.append(float((dr_preds == y_te).mean()))
        zb_secs.append(t_bulk_tr + head_sec)
        clean_correct_by_model["ZeroBulkClifford (0-Bulk)"].append(preds == y_te)
        drift_correct_by_model["ZeroBulkClifford (0-Bulk)"].append(dr_preds == y_te)

    n_p = count_params(zb_proto)
    bulk_p, bnd_p = zb_proto.count_bulk_and_boundary_params()
    results["exp1a_run12"]["ZeroBulkClifford (0-Bulk)"] = {
        "params": n_p, "bulk_params": bulk_p, "boundary_params": bnd_p, "kb_fp16": round(n_p * 2 / 1024, 2),
        "acc_mean": float(np.mean(zb_accs)), "acc_std": float(np.std(zb_accs)),
        "drift_acc_mean": float(np.mean(zb_dr_accs)), "drift_acc_std": float(np.std(zb_dr_accs)),
        "train_sec": float(np.mean(zb_secs)),
        "head_only_train_sec": float(np.mean(zb_secs) - t_bulk_tr),
        "per_seed_acc": zb_accs, "per_seed_drift": zb_dr_accs,
    }
    print(
        f"  [ZeroBulkClifford (0-Bulk) ] params={n_p:6d} ({n_p*2/1024:5.1f} KB) | "
        f"Run-12={np.mean(zb_accs)*100:.2f}% +/- {np.std(zb_accs)*100:.2f}% | "
        f"Cap-Drift={np.mean(zb_dr_accs)*100:.2f}% | train={np.mean(zb_secs):.1f}s",
        flush=True,
    )
    save_checkpoint(results)

    # 4-6. Deep Learned-Bulk Baselines
    neural_specs = [
        ("EEGNet-8,2 (BCI Std)", lambda: EEGNetBaseline(64, 240, 2, F1=8, D=2, kern_len=32, dropout=0.30), "chan", 35, 2e-3, 1e-2),
        ("CNN-2D (144K)", lambda: SpatioTemporalCNNBaseline(240, 2, base_ch=32), "grid", 25, 1e-3, 1e-2),
        ("Transformer (85K)", lambda: SpatioTemporalTransformerBaseline(240, 10, 11, 2, d_model=48, patch_size=2), "grid", 25, 1e-3, 1e-2),
    ]

    for name, ctor, mode, ep, lr, wd in neural_specs:
        accs, dr_accs, secs = [], [], []
        clean_correct_by_model[name] = []
        drift_correct_by_model[name] = []
        n_p = count_params(ctor())
        Xtr_m = Xc_tr if mode == "chan" else Xg_tr
        Xte_m = Xc_te if mode == "chan" else Xg_te
        Xdr_m = Xc_te_drift if mode == "chan" else Xg_te_drift

        for sd in seeds:
            m, preds, t_sec = train_neural_baseline(ctor(), Xtr_m, y_tr, Xte_m, epochs=ep, batch_size=64, lr=lr, weight_decay=wd, seed=sd)
            dr_preds = predict_neural(m, Xdr_m)
            accs.append(float((preds == y_te).mean()))
            dr_accs.append(float((dr_preds == y_te).mean()))
            secs.append(t_sec)
            clean_correct_by_model[name].append(preds == y_te)
            drift_correct_by_model[name].append(dr_preds == y_te)
            print(f"    -> {name} seed {sd}: Run-12={accs[-1]*100:.2f}%, Cap-Drift={dr_accs[-1]*100:.2f}%, {t_sec:.1f}s", flush=True)

        results["exp1a_run12"][name] = {
            "params": n_p, "bulk_params": n_p, "boundary_params": 0, "kb_fp16": round(n_p * 2 / 1024, 2),
            "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "drift_acc_mean": float(np.mean(dr_accs)), "drift_acc_std": float(np.std(dr_accs)),
            "train_sec": float(np.mean(secs)),
            "per_seed_acc": accs, "per_seed_drift": dr_accs,
        }
        print(
            f"  [{name:26s}] params={n_p:6d} ({n_p*2/1024:5.1f} KB) | "
            f"Run-12={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | "
            f"Cap-Drift={np.mean(dr_accs)*100:.2f}% | train={np.mean(secs):.1f}s",
            flush=True,
        )
        save_checkpoint(results)

    # Pairwise paired statistics vs ZeroBulkClifford (seed 0 exact trial-level & pooled across 3 seeds)
    zb_c_s0 = clean_correct_by_model["ZeroBulkClifford (0-Bulk)"][0]
    zb_d_s0 = drift_correct_by_model["ZeroBulkClifford (0-Bulk)"][0]
    zb_c_all = np.concatenate(clean_correct_by_model["ZeroBulkClifford (0-Bulk)"])
    zb_d_all = np.concatenate(drift_correct_by_model["ZeroBulkClifford (0-Bulk)"])
    for name in clean_correct_by_model:
        if name == "ZeroBulkClifford (0-Bulk)":
            continue
        results["exp1a_pairwise_vs_zerobulk"][name] = {
            "clean_seed0": paired_stats_binary(zb_c_s0, clean_correct_by_model[name][0]),
            "drift_seed0": paired_stats_binary(zb_d_s0, drift_correct_by_model[name][0]),
            "clean_pooled_3seeds": paired_stats_binary(zb_c_all, np.concatenate(clean_correct_by_model[name])),
            "drift_pooled_3seeds": paired_stats_binary(zb_d_all, np.concatenate(drift_correct_by_model[name])),
        }
    save_checkpoint(results)

    # -------------------------------------------------------------------------
    # EXP 1B: Strictly Unseen Human Subjects (80/20 Split) -> 15-Shot Daily Cal
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78, flush=True)
    print("EXP 1B: STRICTLY UNSEEN HUMANS ZERO-SHOT -> 15-SHOT DAILY CALIBRATION", flush=True)
    print("=" * 78, flush=True)

    valid_subjs = audit["included_subject_ids"]
    split_idx = int(round(0.8 * len(valid_subjs)))
    seen_subjs = valid_subjs[:split_idx]
    unseen_subjs = valid_subjs[split_idx:]
    seen_mask = np.isin(eeg.subject_ids, seen_subjs)
    results["exp1b_meta"] = {
        "n_seen_subjects": len(seen_subjs),
        "n_unseen_subjects": len(unseen_subjs),
        "unseen_subject_ids": unseen_subjs,
    }
    print(f"  Seen training humans: {len(seen_subjs)} (S{seen_subjs[0]:03d}-S{seen_subjs[-1]:03d}) | Strictly unseen test humans: {len(unseen_subjs)} (S{unseen_subjs[0]:03d}-S{unseen_subjs[-1]:03d})", flush=True)

    def summarize_unseen(name: str, zs_mat: np.ndarray, fs_mat: np.ndarray, cal_ms_list: List[float]) -> Dict[str, object]:
        # zs_mat, fs_mat: (n_seeds, n_unseen_subjects)
        subj_zs = zs_mat.mean(axis=0)
        subj_fs = fs_mat.mean(axis=0)
        subj_gains = subj_fs - subj_zs
        t_stat, p_t = ttest_rel(subj_fs, subj_zs)
        try:
            _, p_wilc = wilcoxon(subj_gains)
            p_wilc = float(p_wilc)
        except ValueError:
            p_wilc = 1.0
        n_improved = int((subj_gains > 1e-6).sum())
        n_hurt = int((subj_gains < -1e-6).sum())
        out = {
            "zero_shot_mean": float(subj_zs.mean()),
            "few_shot_15_mean": float(subj_fs.mean()),
            "gain_mean": float(subj_gains.mean()),
            "gain_std_across_subjects": float(subj_gains.std()),
            "n_subjects_improved": n_improved,
            "n_subjects_hurt": n_hurt,
            "p_paired_ttest": float(p_t),
            "p_wilcoxon": p_wilc,
            "cal_time_ms": float(np.mean(cal_ms_list)),
            "per_subject_gains": [float(g) for g in subj_gains],
        }
        print(
            f"  [{name:26s}] Zero-Shot={out['zero_shot_mean']*100:.2f}% -> 15-Shot={out['few_shot_15_mean']*100:.2f}% "
            f"({out['gain_mean']*100:+.2f}%, {n_improved}/{len(unseen_subjs)} improved, p_t={p_t:.4g}, p_w={p_wilc:.4g}) | "
            f"cal={out['cal_time_ms']:.1f} ms",
            flush=True,
        )
        return out

    # 1B.1 ZeroBulkClifford (0-Bulk)
    inv_seen = inv_all_clean[seen_mask]
    y_seen = eeg.y[seen_mask]
    zs_mat = np.zeros((len(seeds), len(unseen_subjs)))
    fs_mat = np.zeros((len(seeds), len(unseen_subjs)))
    cal_ms: List[float] = []
    for i_sd, sd in enumerate(seeds):
        base_m, _, _ = train_zerobulk_from_invariants(zb_ctor(), inv_seen, y_seen, inv_seen[:32], y_seen[:32], epochs=45, batch_size=64, lr=4e-3, weight_decay=1e-2, seed=sd)
        for j_u, us in enumerate(unseen_subjs):
            sm = eeg.subject_ids == us
            inv_u = inv_all_clean[sm]
            yu = eeg.y[sm]
            ru = eeg.run_ids[sm]
            cal_m = ru == 4
            tst_m = np.isin(ru, [8, 12])
            base_m.eval()
            with torch.no_grad():
                zs_preds = zerobulk_head_forward(base_m, inv_u[tst_m]).argmax(dim=1).numpy()
            # Measure realistic end-to-end 15-shot cal time (including bulk pass on 15 trials!)
            Xu_cal = eeg.X_grid[sm][cal_m]
            adapted_m, cal_s = adapt_few_shot(base_m, Xu_cal, yu[cal_m], inv_cal=None, steps=40, lr=5e-3, weight_decay=2e-2)
            adapted_m.eval()
            with torch.no_grad():
                fs_preds = zerobulk_head_forward(adapted_m, inv_u[tst_m]).argmax(dim=1).numpy()
            zs_mat[i_sd, j_u] = float((zs_preds == yu[tst_m]).mean())
            fs_mat[i_sd, j_u] = float((fs_preds == yu[tst_m]).mean())
            cal_ms.append(cal_s * 1000.0)
    results["exp1b_unseen_subjects"]["ZeroBulkClifford (0-Bulk)"] = summarize_unseen("ZeroBulkClifford (0-Bulk)", zs_mat, fs_mat, cal_ms)
    save_checkpoint(results)

    # 1B.2 Neural baselines (including BOTH Full-FT and Head-Only Frozen EEGNet!)
    unseen_neural_specs = [
        ("EEGNet-8,2 (Full FT)", lambda: EEGNetBaseline(64, 240, 2, F1=8, D=2, kern_len=32, dropout=0.30), "chan", 35, 2e-3, 1e-2, False),
        ("CNN-2D (144K)", lambda: SpatioTemporalCNNBaseline(240, 2, base_ch=32), "grid", 25, 1e-3, 1e-2, False),
        ("Transformer (85K)", lambda: SpatioTemporalTransformerBaseline(240, 10, 11, 2, d_model=48, patch_size=2), "grid", 25, 1e-3, 1e-2, False),
    ]
    for name, ctor, mode, ep, lr, wd, _ in unseen_neural_specs:
        X_seen = eeg.X_chan[seen_mask] if mode == "chan" else eeg.X_grid[seen_mask]
        zs_mat = np.zeros((len(seeds), len(unseen_subjs)))
        fs_mat = np.zeros((len(seeds), len(unseen_subjs)))
        cal_ms = []

        # If EEGNet, ALSO evaluate Head-Only Frozen on the exact same trained base model!
        do_head_only = "EEGNet" in name
        fs_head_mat = np.zeros((len(seeds), len(unseen_subjs))) if do_head_only else None
        cal_head_ms: List[float] = []

        for i_sd, sd in enumerate(seeds):
            base_m, _, _ = train_neural_baseline(ctor(), X_seen, y_seen, X_seen[:32], epochs=ep, batch_size=64, lr=lr, weight_decay=wd, seed=sd)
            for j_u, us in enumerate(unseen_subjs):
                sm = eeg.subject_ids == us
                Xu = eeg.X_chan[sm] if mode == "chan" else eeg.X_grid[sm]
                yu = eeg.y[sm]
                ru = eeg.run_ids[sm]
                cal_m = ru == 4
                tst_m = np.isin(ru, [8, 12])

                zs_acc = float((predict_neural(base_m, Xu[tst_m]) == yu[tst_m]).mean())
                adapted_m, cal_s = adapt_few_shot(base_m, Xu[cal_m], yu[cal_m], steps=40, lr=5e-3, weight_decay=2e-2, boundary_only=False)
                fs_acc = float((predict_neural(adapted_m, Xu[tst_m]) == yu[tst_m]).mean())
                zs_mat[i_sd, j_u] = zs_acc
                fs_mat[i_sd, j_u] = fs_acc
                cal_ms.append(cal_s * 1000.0)

                if do_head_only and fs_head_mat is not None:
                    head_m, h_cal_s = adapt_few_shot(base_m, Xu[cal_m], yu[cal_m], steps=40, lr=5e-3, weight_decay=2e-2, boundary_only=True)
                    fs_head_mat[i_sd, j_u] = float((predict_neural(head_m, Xu[tst_m]) == yu[tst_m]).mean())
                    cal_head_ms.append(h_cal_s * 1000.0)

        results["exp1b_unseen_subjects"][name] = summarize_unseen(name, zs_mat, fs_mat, cal_ms)
        if do_head_only and fs_head_mat is not None:
            results["exp1b_unseen_subjects"]["EEGNet-8,2 (Head-Only)"] = summarize_unseen("EEGNet-8,2 (Head-Only)", zs_mat, fs_head_mat, cal_head_ms)
        save_checkpoint(results)

    results["total_runtime_sec"] = float(time.perf_counter() - t_all)
    save_checkpoint(results)
    plot_summary(results)
    print(f"\n[DONE] Full 109-Subject PhysioNet Benchmark finished in {results['total_runtime_sec']/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
