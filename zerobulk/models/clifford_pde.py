"""Clifford-Dirac Wave-PDE Zero-Bulk-Param Models and Neurotech Baselines.

Implements the exact progression from unconstrained deep learning -> looped conv
PDE -> learned Clifford-Dirac wave PDE -> 0-Bulk-Param analytical Clifford-Dirac
kernel + tiny learned boundary, plus a zero-overhead pure-NumPy CPU inference kernel.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact 2D Clifford Algebra Cl(2,0) & Dirac Spatial Operator (0 Parameters)
# =============================================================================

def clifford_dirac_spatial_even_to_odd(
    s: torch.Tensor, b: torch.Tensor, pad_mode: str = "replicate"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply D = e1*dx + e2*dy to even multivector grades (s, b) -> odd (vx, vy).

    (D M)_vx = dx(s) - dy(b)
    (D M)_vy = dy(s) + dx(b)
    Zero learned parameters. Exact 2nd-order central differences.
    """
    sp = F.pad(s, (1, 1, 1, 1), mode=pad_mode)
    bp = F.pad(b, (1, 1, 1, 1), mode=pad_mode)
    ds_dx = 0.5 * (sp[..., 1:-1, 2:] - sp[..., 1:-1, :-2])
    ds_dy = 0.5 * (sp[..., 2:, 1:-1] - sp[..., :-2, 1:-1])
    db_dx = 0.5 * (bp[..., 1:-1, 2:] - bp[..., 1:-1, :-2])
    db_dy = 0.5 * (bp[..., 2:, 1:-1] - bp[..., :-2, 1:-1])
    return ds_dx - db_dy, ds_dy + db_dx


def clifford_dirac_spatial_odd_to_even(
    vx: torch.Tensor, vy: torch.Tensor, pad_mode: str = "replicate"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply D = e1*dx + e2*dy to odd multivector grades (vx, vy) -> even (s, b).

    (D M)_s = dx(vx) + dy(vy)   (divergence)
    (D M)_b = dx(vy) - dy(vx)   (signed curl / chirality)
    Zero learned parameters. Exact 2nd-order central differences.
    """
    vxp = F.pad(vx, (1, 1, 1, 1), mode=pad_mode)
    vyp = F.pad(vy, (1, 1, 1, 1), mode=pad_mode)
    dvx_dx = 0.5 * (vxp[..., 1:-1, 2:] - vxp[..., 1:-1, :-2])
    dvx_dy = 0.5 * (vxp[..., 2:, 1:-1] - vxp[..., :-2, 1:-1])
    dvy_dx = 0.5 * (vyp[..., 1:-1, 2:] - vyp[..., 1:-1, :-2])
    dvy_dy = 0.5 * (vyp[..., 2:, 1:-1] - vyp[..., :-2, 1:-1])
    return dvx_dx + dvy_dy, dvy_dx - dvx_dy


class AnalyticalCliffordDiracBulk(nn.Module):
    """ZERO-PARAMETER Analytical 2+1D Clifford-Dirac Multi-Band Wave Propagator.

    Evolves a bank of B physical 2+1D Dirac-wave resonators with fixed
    logarithmically spaced wave speeds c_b, resonance frequencies omega_b,
    and damping rates gamma_b via energy-stable symplectic leapfrog integration:

        Even step: (s, b) <- exp(-gamma*dt) * R(omega*dt) * ((s, b) + c*dt*D_odd(v) + dt*u(t))
        Odd  step: (vx, vy) <- exp(-gamma*dt) * ((vx, vy) + c*dt*D_even(s, b))

    Extracts parameter-free Clifford geometric-product invariants across the
    spatio-temporal cortical/MEA trajectory:
      1. Resonant wave energy:      log1p(mean(s^2 + b^2))
      2. Gradient flux energy:      log1p(mean(vx^2 + vy^2))
      3. Signed phase chirality:    mean(vx_{t-1}*vy_t - vy_{t-1}*vx_t)  [grade-2 wedge!]
      4. Poynting wave flux (x, y): mean(s*vx), mean(s*vy)               [grade-1 vector!]
      5. Curl-potential coupling:   mean(s*b)                            [pseudoscalar!]

    TOTAL LEARNABLE PARAMETERS IN BULK: 0.
    """

    def __init__(
        self,
        n_bands: int = 8,
        sfreq: float = 80.0,
        freq_range: Tuple[float, float] = (5.0, 32.0),
        speed_range: Tuple[float, float] = (0.12, 0.55),
        damping_range: Tuple[float, float] = (0.06, 0.25),
        pad_mode: str = "replicate",
        scalp_mask: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.n_bands = n_bands
        self.pad_mode = pad_mode

        # Fixed physical constants (buffers, NOT nn.Parameters -> 0 learned params)
        freqs = np.geomspace(freq_range[0], freq_range[1], n_bands).astype(np.float32)
        omega_dt = 2.0 * np.pi * freqs / float(sfreq)
        c_dt = np.linspace(speed_range[0], speed_range[1], n_bands).astype(np.float32)
        gamma_dt = np.geomspace(damping_range[0], damping_range[1], n_bands).astype(np.float32)

        decay = np.exp(-gamma_dt).astype(np.float32)
        cos_w = np.cos(omega_dt).astype(np.float32)
        sin_w = np.sin(omega_dt).astype(np.float32)

        self.register_buffer("c_dt", torch.from_numpy(c_dt).view(1, n_bands, 1, 1))
        self.register_buffer("decay", torch.from_numpy(decay).view(1, n_bands, 1, 1))
        self.register_buffer("cos_w", torch.from_numpy(cos_w).view(1, n_bands, 1, 1))
        self.register_buffer("sin_w", torch.from_numpy(sin_w).view(1, n_bands, 1, 1))

        if scalp_mask is not None:
            self.register_buffer(
                "scalp_mask",
                torch.from_numpy(scalp_mask.astype(np.float32)).view(1, 1, *scalp_mask.shape),
            )
        else:
            self.scalp_mask = None

    def forward_trajectory(
        self, x_seq: torch.Tensor, extra_free_steps: int = 0
    ) -> Dict[str, torch.Tensor]:
        """Run the 0-param Clifford-Dirac wave propagator on x_seq: (N, T, H, W).

        Returns dictionary containing invariant spatial summary fields (N, 6*B, H, W)
        and final multivector state (s, vx, vy, b) for forecasting.
        """
        N, T, H, W = x_seq.shape
        B = self.n_bands
        device, dtype = x_seq.device, x_seq.dtype

        s = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        b = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        vx = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        vy = torch.zeros((N, B, H, W), device=device, dtype=dtype)

        # Accumulators for parameter-free Clifford geometric-product invariants
        acc_e_even = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        acc_e_odd = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        acc_chirality = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        acc_flux_x = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        acc_flux_y = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        acc_sb = torch.zeros((N, B, H, W), device=device, dtype=dtype)

        prev_vx = torch.zeros_like(vx)
        prev_vy = torch.zeros_like(vy)
        mask = self.scalp_mask

        total_steps = T + extra_free_steps
        # Ignore first 15% warmup frames in summary invariants if sequence is long
        start_acc = min(2, max(0, T // 8))
        n_acc = 0

        for t in range(total_steps):
            ds_v, db_v = clifford_dirac_spatial_odd_to_even(vx, vy, self.pad_mode)
            if t < T:
                drive = x_seq[:, t : t + 1, :, :]  # broadcast over B bands
            else:
                drive = 0.0

            s_pre = s + self.c_dt * ds_v + drive
            b_pre = b + self.c_dt * db_v

            # Unitary Dirac phase rotation exp(omega * dt * e12) + damping
            s_new = self.decay * (self.cos_w * s_pre - self.sin_w * b_pre)
            b_new = self.decay * (self.sin_w * s_pre + self.cos_w * b_pre)

            if mask is not None:
                s_new = s_new * mask
                b_new = b_new * mask

            dvx_e, dvy_e = clifford_dirac_spatial_even_to_odd(s_new, b_new, self.pad_mode)
            vx_new = self.decay * (vx + self.c_dt * dvx_e)
            vy_new = self.decay * (vy + self.c_dt * dvy_e)

            if mask is not None:
                vx_new = vx_new * mask
                vy_new = vy_new * mask

            if t >= start_acc and t < T:
                acc_e_even = acc_e_even + (s_new * s_new + b_new * b_new)
                acc_e_odd = acc_e_odd + (vx_new * vx_new + vy_new * vy_new)
                # Signed Clifford bivector wedge product: v(t-1) ^ v(t)
                acc_chirality = acc_chirality + (prev_vx * vy_new - prev_vy * vx_new)
                acc_flux_x = acc_flux_x + (s_new * vx_new)
                acc_flux_y = acc_flux_y + (s_new * vy_new)
                acc_sb = acc_sb + (s_new * b_new)
                n_acc += 1

            prev_vx, prev_vy = vx_new, vy_new
            s, b, vx, vy = s_new, b_new, vx_new, vy_new

        inv_n = 1.0 / max(1, n_acc)
        # Stabilize scale with log1p on positive energies and asinh on signed invariants
        f_even = torch.log1p(acc_e_even * inv_n)
        f_odd = torch.log1p(acc_e_odd * inv_n)
        f_chir = torch.asinh(acc_chirality * inv_n)
        f_fx = torch.asinh(acc_flux_x * inv_n)
        f_fy = torch.asinh(acc_flux_y * inv_n)
        f_sb = torch.asinh(acc_sb * inv_n)

        invariants = torch.cat([f_even, f_odd, f_chir, f_fx, f_fy, f_sb], dim=1)  # (N, 6*B, H, W)
        return {
            "invariants": invariants,
            "s": s,
            "vx": vx,
            "vy": vy,
            "b": b,
        }


# =============================================================================
# 2. 0-BULK-PARAM Models (Classification + Closed-Loop Forecasting)
# =============================================================================

class ZeroBulkCliffordClassifier(nn.Module):
    """0-BULK-PARAM Analytical Clifford-Dirac Bulk + Tiny Learned Boundary Head.

    Bulk parameters: 0.
    Boundary parameters: rank-reduced spatial-band readout (typically 300 - 1,900 params!).
    """

    def __init__(
        self,
        n_classes: int,
        grid_h: int,
        grid_w: int,
        n_bands: int = 6,
        sfreq: float = 80.0,
        freq_range: Tuple[float, float] = (6.0, 30.0),
        speed_range: Tuple[float, float] = (0.12, 0.52),
        damping_range: Tuple[float, float] = (0.06, 0.25),
        spatial_pool: Tuple[int, int] = (3, 3),
        boundary_rank: int = 8,
        global_invariant_only: bool = False,
        scalp_mask: Optional[np.ndarray] = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.bulk = AnalyticalCliffordDiracBulk(
            n_bands=n_bands,
            sfreq=sfreq,
            freq_range=freq_range,
            speed_range=speed_range,
            damping_range=damping_range,
            scalp_mask=scalp_mask,
        )
        self.global_invariant_only = global_invariant_only
        self.spatial_pool = spatial_pool
        in_ch = 6 * n_bands

        if global_invariant_only:
            # Translation/rotation invariant global stats (mean + std + abs-mean)
            # Ideal for MEA wave-regime & chirality decoding (~300-600 boundary params!)
            feat_dim = in_ch * 3
            self.boundary = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(dropout),
                nn.Linear(feat_dim, boundary_rank),
                nn.GELU(),
                nn.Linear(boundary_rank, n_classes),
            )
        else:
            # Factorized spatial x channel boundary readout for somatotopic EEG
            # Keeps total boundary params strictly under ~1,900!
            self.ch_proj = nn.Conv2d(in_ch, boundary_rank, kernel_size=1, bias=True)
            self.pool = nn.AdaptiveAvgPool2d(spatial_pool)
            flat_dim = boundary_rank * spatial_pool[0] * spatial_pool[1]
            # Also include global invariant summary
            self.global_proj = nn.Linear(in_ch, boundary_rank)
            self.boundary_norm = nn.LayerNorm(flat_dim + boundary_rank)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(flat_dim + boundary_rank, n_classes)

    def count_bulk_and_boundary_params(self) -> Tuple[int, int]:
        bulk_p = sum(p.numel() for p in self.bulk.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return bulk_p, total_p - bulk_p

    def forward(self, x_grid: torch.Tensor) -> torch.Tensor:
        out = self.bulk.forward_trajectory(x_grid)
        inv = out["invariants"]  # (N, 6*B, H, W)
        if self.global_invariant_only:
            g_mean = inv.mean(dim=(2, 3))
            g_std = inv.std(dim=(2, 3))
            g_abs = inv.abs().mean(dim=(2, 3))
            feat = torch.cat([g_mean, g_std, g_abs], dim=1)
            return self.boundary(feat)
        else:
            sp = self.pool(self.ch_proj(inv)).flatten(1)
            gl = self.global_proj(inv.mean(dim=(2, 3)))
            feat = self.drop(self.boundary_norm(torch.cat([sp, gl], dim=1)))
            return self.head(feat)


class ZeroBulkCliffordForecaster(nn.Module):
    """0-BULK-PARAM Clifford-Dirac Closed-Loop Future Wave Forecaster.

    Runs the fixed 0-parameter Clifford-Dirac wave propagator through the history
    window + forecast_horizon free-evolution steps, then applies a tiny local 1x1
    boundary readout (~300-600 params!) mapping final multivector state + recent
    electrode voltage to the predicted future MEA frame.
    """

    def __init__(
        self,
        n_bands: int = 8,
        forecast_horizon: int = 3,
        hidden_dim: int = 16,
    ):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.bulk = AnalyticalCliffordDiracBulk(
            n_bands=n_bands,
            sfreq=10.0,
            freq_range=(0.15, 2.2),
            speed_range=(0.10, 0.55),
            damping_range=(0.02, 0.22),
        )
        # Local 1x1 boundary features: final (s, vx, vy, b) + last 2 raw frames + cubic u^3
        in_dim = 4 * n_bands + 3
        self.boundary = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )

    def count_bulk_and_boundary_params(self) -> Tuple[int, int]:
        bulk_p = sum(p.numel() for p in self.bulk.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return bulk_p, total_p - bulk_p

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        out = self.bulk.forward_trajectory(x_hist, extra_free_steps=self.forecast_horizon)
        last_u = x_hist[:, -1:]
        prev_u = x_hist[:, -2:-1]
        feats = torch.cat(
            [out["s"], out["vx"], out["vy"], out["b"], last_u, last_u - prev_u, torch.tanh(last_u) ** 3],
            dim=1,
        )
        return self.boundary(feats).squeeze(1)  # (N, H, W)


# =============================================================================
# 3. Learned Clifford-Dirac PDE Model (Parameter Ladder: 2K / 4K / 8K / 16K)
# =============================================================================

class LearnedCliffordPDENet(nn.Module):
    """Learnable Clifford-Dirac Wave-PDE Bulk + Boundary.

    Learns per-channel physical wave speeds c, Dirac mass/frequencies omega,
    damping gamma, and 1x1 Clifford grade-preserving channel mixing in the bulk,
    while enforcing exact first-order Clifford spatial operator D = e1*dx + e2*dy.
    Supports both classification and 2D forecasting.
    """

    def __init__(
        self,
        n_classes: int = 4,
        n_bands: int = 8,
        sfreq: float = 80.0,
        freq_range: Tuple[float, float] = (5.0, 32.0),
        task: str = "classify",  # "classify" or "forecast"
        forecast_horizon: int = 3,
        spatial_pool: Tuple[int, int] = (3, 3),
        boundary_rank: int = 12,
        global_invariant_only: bool = False,
        scalp_mask: Optional[np.ndarray] = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_bands = n_bands
        self.task = task
        self.forecast_horizon = forecast_horizon
        self.global_invariant_only = global_invariant_only

        # Learnable physical PDE constants (constrained to CFL-stable ranges)
        freqs = np.geomspace(freq_range[0], freq_range[1], n_bands).astype(np.float32)
        self.raw_c = nn.Parameter(torch.linspace(-0.8, 0.8, n_bands))
        self.raw_gamma = nn.Parameter(torch.linspace(-2.4, -1.0, n_bands))
        self.omega_dt = nn.Parameter(torch.from_numpy(2.0 * np.pi * freqs / float(sfreq)))

        # Learnable 1x1 multivector channel mixing + geometric-product nonlinearity gate
        self.in_drive = nn.Conv2d(1, n_bands, kernel_size=1)
        self.bulk_mix_even = nn.Conv2d(n_bands, n_bands, kernel_size=1, bias=False)
        self.bulk_mix_odd = nn.Conv2d(n_bands, n_bands, kernel_size=1, bias=False)
        # Initialize close to identity so wave propagation starts clean
        nn.init.eye_(self.bulk_mix_even.weight.view(n_bands, n_bands))
        nn.init.eye_(self.bulk_mix_odd.weight.view(n_bands, n_bands))
        self.nl_gate = nn.Parameter(torch.full((1, n_bands, 1, 1), 0.05))

        if scalp_mask is not None:
            self.register_buffer(
                "scalp_mask",
                torch.from_numpy(scalp_mask.astype(np.float32)).view(1, 1, *scalp_mask.shape),
            )
        else:
            self.scalp_mask = None

        if task == "forecast":
            self.head = nn.Sequential(
                nn.Conv2d(4 * n_bands + 2, max(16, n_bands * 2), kernel_size=1),
                nn.GELU(),
                nn.Conv2d(max(16, n_bands * 2), 1, kernel_size=1),
            )
        else:
            in_ch = 6 * n_bands
            if global_invariant_only:
                feat_dim = in_ch * 3
                self.head = nn.Sequential(
                    nn.LayerNorm(feat_dim),
                    nn.Dropout(dropout),
                    nn.Linear(feat_dim, boundary_rank),
                    nn.GELU(),
                    nn.Linear(boundary_rank, n_classes),
                )
            else:
                self.ch_proj = nn.Conv2d(in_ch, boundary_rank, kernel_size=1)
                self.pool = nn.AdaptiveAvgPool2d(spatial_pool)
                self.global_proj = nn.Linear(in_ch, boundary_rank)
                flat_dim = boundary_rank * spatial_pool[0] * spatial_pool[1]
                self.norm = nn.LayerNorm(flat_dim + boundary_rank)
                self.drop = nn.Dropout(dropout)
                self.head = nn.Linear(flat_dim + boundary_rank, n_classes)

    def forward(self, x_seq: torch.Tensor, extra_loops: int = 0) -> torch.Tensor:
        N, T, H, W = x_seq.shape
        B = self.n_bands
        device, dtype = x_seq.device, x_seq.dtype

        s = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        b = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        vx = torch.zeros((N, B, H, W), device=device, dtype=dtype)
        vy = torch.zeros((N, B, H, W), device=device, dtype=dtype)

        acc_e_even = torch.zeros_like(s)
        acc_e_odd = torch.zeros_like(s)
        acc_chir = torch.zeros_like(s)
        acc_fx = torch.zeros_like(s)
        acc_fy = torch.zeros_like(s)
        acc_sb = torch.zeros_like(s)
        prev_vx, prev_vy = torch.zeros_like(vx), torch.zeros_like(vy)
        n_acc = 0
        mask = self.scalp_mask

        # Precompute input drive for all T frames in one batched 1x1 conv
        # For long sequences (e.g. EEG T=240), pool adjacent frames by 2 (T->120) inside
        # LearnedCliffordPDENet to keep CPU BPTT fast & memory-light while keeping exact PDE physics.
        if T > 64 and self.task == "classify":
            x_seq_eff = 0.5 * (x_seq[:, 0::2] + x_seq[:, 1::2])
            eff_scale = 2.0
        else:
            x_seq_eff = x_seq
            eff_scale = 1.0
        T_eff = x_seq_eff.shape[1]

        # CFL-safe physical parameters (adjusted for eff_scale if strided)
        c_dt = (0.58 * torch.sigmoid(self.raw_c)).view(1, B, 1, 1)
        decay = torch.exp(-0.45 * eff_scale * torch.sigmoid(self.raw_gamma)).view(1, B, 1, 1)
        cos_w = torch.cos(self.omega_dt * eff_scale).view(1, B, 1, 1)
        sin_w = torch.sin(self.omega_dt * eff_scale).view(1, B, 1, 1)

        drive_all = self.in_drive(x_seq_eff.reshape(N * T_eff, 1, H, W)).view(N, T_eff, B, H, W)
        total_steps = T_eff + (self.forecast_horizon if self.task == "forecast" else extra_loops)
        start_acc = min(2, max(0, T_eff // 8))

        for t in range(total_steps):
            ds_v, db_v = clifford_dirac_spatial_odd_to_even(vx, vy)
            drive = drive_all[:, t] if t < T_eff else 0.0

            # Nonlinear self-interaction (FitzHugh-Nagumo / cubic wave saturation)
            nl_s = -self.nl_gate * torch.tanh(s) * (s * s)
            s_pre = s + c_dt * ds_v + drive + nl_s
            b_pre = b + c_dt * db_v

            s_new = decay * (cos_w * s_pre - sin_w * b_pre)
            b_new = decay * (sin_w * s_pre + cos_w * b_pre)
            if mask is not None:
                s_new, b_new = s_new * mask, b_new * mask

            dvx_e, dvy_e = clifford_dirac_spatial_even_to_odd(s_new, b_new)
            vx_new = decay * (vx + c_dt * dvx_e)
            vy_new = decay * (vy + c_dt * dvy_e)
            if mask is not None:
                vx_new, vy_new = vx_new * mask, vy_new * mask

            if t >= start_acc and t < T_eff:
                acc_e_even = acc_e_even + (s_new * s_new + b_new * b_new)
                acc_e_odd = acc_e_odd + (vx_new * vx_new + vy_new * vy_new)
                acc_chir = acc_chir + (prev_vx * vy_new - prev_vy * vx_new)
                acc_fx = acc_fx + (s_new * vx_new)
                acc_fy = acc_fy + (s_new * vy_new)
                acc_sb = acc_sb + (s_new * b_new)
                n_acc += 1

            prev_vx, prev_vy = vx_new, vy_new
            s, b, vx, vy = s_new, b_new, vx_new, vy_new

        # Apply learned 1x1 multivector channel mixing ONCE on the evolved field
        s = self.bulk_mix_even(s)
        b = self.bulk_mix_even(b)
        vx = self.bulk_mix_odd(vx)
        vy = self.bulk_mix_odd(vy)

        if self.task == "forecast":
            last_u = x_seq[:, -1:]
            prev_u = x_seq[:, -2:-1]
            feats = torch.cat([s, vx, vy, b, last_u, last_u - prev_u], dim=1)
            return self.head(feats).squeeze(1)

        inv_n = 1.0 / max(1, n_acc)
        inv = torch.cat(
            [
                torch.log1p(acc_e_even * inv_n),
                torch.log1p(acc_e_odd * inv_n),
                torch.asinh(acc_chir * inv_n),
                torch.asinh(acc_fx * inv_n),
                torch.asinh(acc_fy * inv_n),
                torch.asinh(acc_sb * inv_n),
            ],
            dim=1,
        )
        if self.global_invariant_only:
            feat = torch.cat([inv.mean((2, 3)), inv.std((2, 3)), inv.abs().mean((2, 3))], dim=1)
            return self.head(feat)
        sp = self.pool(self.ch_proj(inv)).flatten(1)
        gl = self.global_proj(inv.mean((2, 3)))
        return self.head(self.drop(self.norm(torch.cat([sp, gl], dim=1))))


# =============================================================================
# 4. Stage-1 Unconstrained Looped Conv-PDE (For Symbolic Weight Collapse Test)
# =============================================================================

class LoopedConvPDENet(nn.Module):
    """Unconstrained weight-tied 3x3 recurrent Conv-PDE (Stage 1 of cirnosad's ladder).

    Used both as a benchmark model AND for the empirical Symbolic Weight-Inspection
    Collapse test (measuring R^2 of learned 3x3 filters onto D4-symmetric and
    Clifford-Dirac differential bases).
    """

    def __init__(
        self,
        in_frames: int,
        hidden_ch: int = 24,
        n_loops: int = 4,
        n_classes: int = 4,
        task: str = "classify",
        spatial_pool: Tuple[int, int] = (3, 3),
        global_invariant_only: bool = False,
    ):
        super().__init__()
        self.n_loops = n_loops
        self.task = task
        self.global_invariant_only = global_invariant_only

        self.encoder = nn.Conv2d(in_frames, hidden_ch, kernel_size=1)
        # Single weight-tied 3x3 spatial bulk operator looped n_loops times!
        self.bulk_conv = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False)
        self.bulk_norm = nn.GroupNorm(max(1, hidden_ch // 4), hidden_ch)
        self.step_scale = nn.Parameter(torch.tensor(0.25))

        if task == "forecast":
            self.head = nn.Sequential(
                nn.Conv2d(hidden_ch, hidden_ch, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(hidden_ch, 1, kernel_size=1),
            )
        elif global_invariant_only:
            self.head = nn.Sequential(
                nn.LayerNorm(hidden_ch * 2),
                nn.Linear(hidden_ch * 2, hidden_ch),
                nn.GELU(),
                nn.Linear(hidden_ch, n_classes),
            )
        else:
            self.pool = nn.AdaptiveAvgPool2d(spatial_pool)
            flat_dim = hidden_ch * spatial_pool[0] * spatial_pool[1]
            self.head = nn.Sequential(
                nn.LayerNorm(flat_dim),
                nn.Dropout(0.2),
                nn.Linear(flat_dim, n_classes),
            )

    def forward(self, x_seq: torch.Tensor, n_loops: Optional[int] = None) -> torch.Tensor:
        loops = self.n_loops if n_loops is None else n_loops
        h = self.encoder(x_seq)
        for _ in range(loops):
            dh = F.gelu(self.bulk_norm(self.bulk_conv(h)))
            h = h + self.step_scale * dh
        if self.task == "forecast":
            return self.head(h).squeeze(1)
        if self.global_invariant_only:
            feat = torch.cat([h.mean((2, 3)), h.std((2, 3))], dim=1)
            return self.head(feat)
        return self.head(self.pool(h).flatten(1))


# =============================================================================
# 5. Standard Neurotech & Deep Learning Baselines (EEGNet, 2D-CNN, Transformer)
# =============================================================================

class EEGNetBaseline(nn.Module):
    """Faithful EEGNet-8,2 (Lawhern et al., 2018) — gold-standard compact BCI baseline.

    Operates on raw channel x time EEG tensors: (N, C, T).
    """

    def __init__(
        self,
        n_channels: int = 64,
        n_times: int = 240,
        n_classes: int = 2,
        F1: int = 8,
        D: int = 2,
        kern_len: int = 32,
        dropout: float = 0.25,
    ):
        super().__init__()
        F2 = F1 * D
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_len), padding=(0, kern_len // 2), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F2, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F2, F2, (1, 15), padding=(0, 7), groups=F2, bias=False),
            nn.Conv2d(F2, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            flat = self.separable(self.spatial(self.temporal(dummy))).numel()
        self.classifier = nn.Linear(flat, n_classes)

    def forward(self, x_chan: torch.Tensor) -> torch.Tensor:
        x = x_chan.unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return self.classifier(x.flatten(1))


class SpatioTemporalCNNBaseline(nn.Module):
    """Standard multi-layer 2D Spatio-Temporal ConvNet baseline (~65K-130K params)."""

    def __init__(
        self,
        in_frames: int,
        n_classes: int = 4,
        base_ch: int = 32,
        task: str = "classify",
    ):
        super().__init__()
        self.task = task
        self.net = nn.Sequential(
            nn.Conv2d(in_frames, base_ch, 3, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
        )
        if task == "forecast":
            self.head = nn.Conv2d(base_ch, 1, kernel_size=1)
        else:
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d((3, 3)),
                nn.Flatten(),
                nn.Dropout(0.25),
                nn.Linear(base_ch * 9, n_classes),
            )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        h = self.net(x_seq)
        out = self.head(h)
        return out.squeeze(1) if self.task == "forecast" else out


class SpatioTemporalTransformerBaseline(nn.Module):
    """Compact Spatial Patch / Electrode Transformer baseline (~90K-160K params)."""

    def __init__(
        self,
        in_frames: int,
        grid_h: int,
        grid_w: int,
        n_classes: int = 4,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        patch_size: int = 2,
        task: str = "classify",
    ):
        super().__init__()
        self.task = task
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.patch_size = patch_size
        # Patchify grid if patch_size > 1
        self.patch_embed = nn.Conv2d(in_frames, d_model, kernel_size=patch_size, stride=patch_size)
        nh = grid_h // patch_size
        nw = grid_w // patch_size
        n_tokens = nh * nw
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        if task == "forecast":
            self.head = nn.ConvTranspose2d(d_model, 1, kernel_size=patch_size, stride=patch_size)
            self.nh, self.nw = nh, nw
        else:
            self.head = nn.Linear(d_model, n_classes)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        p = self.patch_embed(x_seq)  # (N, D, nh, nw)
        N, D, nh, nw = p.shape
        tok = p.flatten(2).transpose(1, 2) + self.pos_embed
        tok = self.norm(self.encoder(tok))
        if self.task == "forecast":
            feat = tok.transpose(1, 2).view(N, D, nh, nw)
            return self.head(feat).squeeze(1)
        return self.head(tok.mean(dim=1))


# =============================================================================
# 6. Pure-NumPy Contiguous Zero-Overhead CPU Kernel (Real-Time Closed-Loop)
# =============================================================================

class ZeroBulkCliffordNumPyKernel:
    """Zero-PyTorch-overhead contiguous float32 NumPy CPU kernel for single-frame
    closed-loop neurotech / MEA inference (<1 ms budget).

    Directly mirrors AnalyticalCliffordDiracBulk's exact symplectic leapfrog
    update on a single live frame (B, H, W) in L1/L2 CPU cache.
    """

    def __init__(self, bulk: AnalyticalCliffordDiracBulk, grid_h: int, grid_w: int):
        self.B = bulk.n_bands
        self.H = grid_h
        self.W = grid_w
        self.c_dt = bulk.c_dt.detach().cpu().numpy().reshape(self.B, 1, 1).astype(np.float32)
        self.decay = bulk.decay.detach().cpu().numpy().reshape(self.B, 1, 1).astype(np.float32)
        self.cos_w = bulk.cos_w.detach().cpu().numpy().reshape(self.B, 1, 1).astype(np.float32)
        self.sin_w = bulk.sin_w.detach().cpu().numpy().reshape(self.B, 1, 1).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        shape = (self.B, self.H, self.W)
        self.s = np.zeros(shape, dtype=np.float32)
        self.b = np.zeros(shape, dtype=np.float32)
        self.vx = np.zeros(shape, dtype=np.float32)
        self.vy = np.zeros(shape, dtype=np.float32)
        # Preallocated scratch buffers (zero heap allocations during real-time loop!)
        p_shape = (self.B, self.H + 2, self.W + 2)
        self._p1 = np.zeros(p_shape, dtype=np.float32)
        self._p2 = np.zeros(p_shape, dtype=np.float32)

    def _pad_replicate(self, arr: np.ndarray, buf: np.ndarray) -> np.ndarray:
        buf[:, 1:-1, 1:-1] = arr
        buf[:, 0, 1:-1] = arr[:, 0, :]
        buf[:, -1, 1:-1] = arr[:, -1, :]
        buf[:, :, 0] = buf[:, :, 1]
        buf[:, :, -1] = buf[:, :, -2]
        return buf

    def step_frame(self, frame_hw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance the 2+1D Clifford-Dirac field by 1 real-time sensor frame (H, W)."""
        vxp = self._pad_replicate(self.vx, self._p1)
        vyp = self._pad_replicate(self.vy, self._p2)
        ds_v = 0.5 * ((vxp[:, 1:-1, 2:] - vxp[:, 1:-1, :-2]) + (vyp[:, 2:, 1:-1] - vyp[:, :-2, 1:-1]))
        db_v = 0.5 * ((vyp[:, 1:-1, 2:] - vyp[:, 1:-1, :-2]) - (vxp[:, 2:, 1:-1] - vxp[:, :-2, 1:-1]))

        s_pre = self.s + self.c_dt * ds_v + frame_hw[None, :, :]
        b_pre = self.b + self.c_dt * db_v

        self.s = self.decay * (self.cos_w * s_pre - self.sin_w * b_pre)
        self.b = self.decay * (self.sin_w * s_pre + self.cos_w * b_pre)

        sp = self._pad_replicate(self.s, self._p1)
        bp = self._pad_replicate(self.b, self._p2)
        dvx = 0.5 * ((sp[:, 1:-1, 2:] - sp[:, 1:-1, :-2]) - (bp[:, 2:, 1:-1] - bp[:, :-2, 1:-1]))
        dvy = 0.5 * ((sp[:, 2:, 1:-1] - sp[:, :-2, 1:-1]) + (bp[:, 1:-1, 2:] - bp[:, 1:-1, :-2]))

        self.vx = self.decay * (self.vx + self.c_dt * dvx)
        self.vy = self.decay * (self.vy + self.c_dt * dvy)
        return self.s, self.vx, self.vy, self.b


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
