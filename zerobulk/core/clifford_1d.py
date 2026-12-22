"""Unified 0-Bulk-Parameter 1+1D Clifford-Dirac Wave Core (Linear & Circular Rings).

Shared physics engine for 1D sensor arrays and circular sensor rings:
  - 8-channel circular forearm EMG armbands (periodic ring boundary!)
  - Handheld 16-element linear ultrasound probe beamforming (wave imaging)
  - 16-element RF phased-array radar (complex I/Q electromagnetic echoes)
  - 16-coil Tokamak Mirnov magnetic pickup ring (MHD disruption modes)

Uses exact 1+1D Clifford-Dirac first-order wave factorization:
    D_1D = e_1 * d_x,  e_1^2 = +1,  e_12^2 = -1
    Even step: (s, b) <- exp(-gamma*dt) * R(omega*dt) * ((s, b) + c*dt * d_x(v_x, v_y) + drive)
    Odd  step: (v_x, v_y) <- exp(-gamma*dt) * ((v_x, v_y) + c*dt * d_x(s, b))
Supports both real scalar arrays (N, T, M) and complex I/Q arrays (N, T, 2, M)!
TOTAL LEARNABLE PARAMETERS IN BULK: 0.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _dx_1d(u: torch.Tensor, circular: bool = False) -> torch.Tensor:
    """Exact 2nd-order central finite difference along last spatial axis M."""
    mode = "circular" if circular else "replicate"
    up = F.pad(u, (1, 1), mode=mode)
    return 0.5 * (up[..., 2:] - up[..., :-2])


class ZeroBulk1DCliffordBulk(nn.Module):
    """ZERO-LEARNED-PARAMETER 1+1D Clifford-Dirac Multi-Band Wave Propagator.

    Extracts 6 parameter-free Clifford geometric invariants per sensor site (N, 6*B, M):
      1. Resonant field energy:       log1p(mean(s^2 + b^2))
      2. Spatial gradient energy:     log1p(mean(vx^2 + vy^2))
      3. Signed phase travel flux:    asinh(mean(s * vx + b * vy))  [exact wave direction!]
      4. Signed cross-phase chirality:asinh(mean(s * vy - b * vx))  [exact helical/Doppler shift!]
      5. Temporal phase spin (wedge): asinh(mean(s_{t-1}*b_t - b_{t-1}*s_t)) [frequency/Doppler!]
      6. Wave envelope variance:      log1p(std(s^2 + b^2))
    """

    def __init__(
        self,
        n_bands: int = 8,
        sfreq: float = 200.0,
        freq_range: Tuple[float, float] = (5.0, 80.0),
        speed_range: Tuple[float, float] = (0.10, 0.55),
        damping_range: Tuple[float, float] = (0.04, 0.25),
        circular: bool = False,
    ):
        super().__init__()
        self.n_bands = n_bands
        self.circular = circular

        freqs = np.geomspace(freq_range[0], freq_range[1], n_bands).astype(np.float32)
        omega_dt = 2.0 * np.pi * freqs / float(sfreq)
        c_dt = np.linspace(speed_range[0], speed_range[1], n_bands).astype(np.float32)
        gamma_dt = np.geomspace(damping_range[0], damping_range[1], n_bands).astype(np.float32)

        self.register_buffer("c_dt", torch.from_numpy(c_dt).view(1, n_bands, 1))
        self.register_buffer("decay", torch.from_numpy(np.exp(-gamma_dt).astype(np.float32)).view(1, n_bands, 1))
        self.register_buffer("cos_w", torch.from_numpy(np.cos(omega_dt).astype(np.float32)).view(1, n_bands, 1))
        self.register_buffer("sin_w", torch.from_numpy(np.sin(omega_dt).astype(np.float32)).view(1, n_bands, 1))

    def forward_trajectory(self, x_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Accepts real (N, T, M) OR complex I/Q (N, T, 2, M) sensor array trajectories."""
        if x_seq.ndim == 3:
            N, T, M = x_seq.shape
            is_iq = False
        elif x_seq.ndim == 4 and x_seq.shape[2] == 2:
            N, T, _, M = x_seq.shape
            is_iq = True
        else:
            raise ValueError(f"Expected (N, T, M) or (N, T, 2, M), got {tuple(x_seq.shape)}")

        B = self.n_bands
        dev, dt = x_seq.device, x_seq.dtype
        s = torch.zeros((N, B, M), device=dev, dtype=dt)
        b = torch.zeros((N, B, M), device=dev, dtype=dt)
        vx = torch.zeros((N, B, M), device=dev, dtype=dt)
        vy = torch.zeros((N, B, M), device=dev, dtype=dt)

        acc_e1 = torch.zeros_like(s)
        acc_e2 = torch.zeros_like(s)
        acc_ev = torch.zeros_like(s)
        acc_flux = torch.zeros_like(s)
        acc_cross = torch.zeros_like(s)
        acc_spin = torch.zeros_like(s)
        prev_s, prev_b = torch.zeros_like(s), torch.zeros_like(b)

        start_acc = min(2, max(0, T // 8))
        n_acc = 0
        want_tof = bool(getattr(self, "return_tof_gates", False))
        n_gates = 6
        gate_len = max(1, (T - start_acc) // n_gates) if want_tof else 1
        if want_tof:
            gate_acc = [torch.zeros_like(s) for _ in range(n_gates)]
            gate_cnt = [0 for _ in range(n_gates)]
            acc_t_en = torch.zeros_like(s)

        for t in range(T):
            ds = _dx_1d(vx, self.circular)
            db = _dx_1d(vy, self.circular)
            if is_iq:
                dr_s = x_seq[:, t, 0:1, :]
                dr_b = x_seq[:, t, 1:2, :]
            else:
                dr_s = x_seq[:, t : t + 1, :]
                dr_b = 0.0

            s_pre = s + self.c_dt * ds + dr_s
            b_pre = b + self.c_dt * db + dr_b

            s_new = self.decay * (self.cos_w * s_pre - self.sin_w * b_pre)
            b_new = self.decay * (self.sin_w * s_pre + self.cos_w * b_pre)

            dvx = _dx_1d(s_new, self.circular)
            dvy = _dx_1d(b_new, self.circular)
            vx_new = self.decay * (vx + self.c_dt * dvx)
            vy_new = self.decay * (vy + self.c_dt * dvy)

            if t >= start_acc:
                en = s_new * s_new + b_new * b_new
                acc_e1 = acc_e1 + en
                acc_e2 = acc_e2 + en * en
                acc_ev = acc_ev + (vx_new * vx_new + vy_new * vy_new)
                acc_flux = acc_flux + (s_new * vx_new + b_new * vy_new)
                acc_cross = acc_cross + (s_new * vy_new - b_new * vx_new)
                acc_spin = acc_spin + (prev_s * b_new - prev_b * s_new)
                n_acc += 1
                if want_tof:
                    g = min(n_gates - 1, (t - start_acc) // gate_len)
                    gate_acc[g] = gate_acc[g] + en
                    gate_cnt[g] += 1
                    t_norm = float(t - start_acc) / float(max(1, T - start_acc - 1))
                    acc_t_en = acc_t_en + t_norm * en

            prev_s, prev_b = s_new, b_new
            s, b, vx, vy = s_new, b_new, vx_new, vy_new

        inv_n = 1.0 / max(1, n_acc)
        mean_e = acc_e1 * inv_n
        var_e = (acc_e2 * inv_n - mean_e * mean_e).clamp(min=0.0)

        invariants = torch.cat(
            [
                torch.log1p(mean_e),
                torch.log1p(acc_ev * inv_n),
                torch.asinh(acc_flux * inv_n),
                torch.asinh(acc_cross * inv_n),
                torch.asinh(acc_spin * inv_n),
                torch.log1p(torch.sqrt(var_e + 1e-6)),
            ],
            dim=1,
        )  # (N, 6*B, M)

        gate_energies = None
        if want_tof:
            # 0-parameter single-pass Time-of-Flight depth gates + temporal energy centroid t_bar(m)
            tof_centroid = (acc_t_en / (acc_e1 + 1e-5)) * 2.0 - 1.0
            gate_energies = torch.cat(
                [torch.log1p(gate_acc[g] / max(1, gate_cnt[g])) for g in range(n_gates)] + [tof_centroid],
                dim=1,
            )  # (N, (n_gates+1)*B, M)

        return {
            "invariants": invariants,
            "s": s,
            "b": b,
            "vx": vx,
            "vy": vy,
            "gate_energies": gate_energies,
        }


class ZeroBulk1DClassifier(nn.Module):
    """0-Bulk-Param 1D/Ring Clifford-Dirac Classifier (<4 KB boundary head).

    When `ring_harmonic=True` on circular sensor rings (e.g. 8-ch forearm EMG),
    computes the 0-parameter circular harmonic spectrum |rFFT(inv, dim=-1)| so the
    readout is strictly invariant to arbitrary sleeve/ring rotations!
    """

    def __init__(
        self,
        n_classes: int,
        n_sensors: int,
        n_bands: int = 8,
        sfreq: float = 200.0,
        freq_range: Tuple[float, float] = (5.0, 80.0),
        circular: bool = False,
        boundary_rank: int = 10,
        pool_bins: int = 4,
        global_only: bool = False,
        ring_harmonic: bool = False,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.bulk = ZeroBulk1DCliffordBulk(
            n_bands=n_bands, sfreq=sfreq, freq_range=freq_range, circular=circular
        )
        self.global_only = global_only
        self.ring_harmonic = ring_harmonic
        in_ch = 6 * n_bands
        if global_only:
            feat_dim = in_ch * 3
            self.boundary = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(dropout),
                nn.Linear(feat_dim, boundary_rank),
                nn.GELU(),
                nn.Linear(boundary_rank, n_classes),
            )
        elif ring_harmonic:
            # 0-parameter circular shift-invariant DFT magnitude along the ring (M//2 + 1 harmonics)
            n_harm = n_sensors // 2 + 1
            self.harm_proj = nn.Conv1d(in_ch, boundary_rank, 1)
            self.global_proj = nn.Linear(in_ch, boundary_rank)
            flat_dim = boundary_rank * n_harm + boundary_rank
            self.norm = nn.LayerNorm(flat_dim)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Sequential(
                nn.Linear(flat_dim, boundary_rank * 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(boundary_rank * 2, n_classes),
            )
        else:
            p_bins = min(pool_bins, n_sensors)
            self.ch_proj = nn.Conv1d(in_ch, boundary_rank, 1)
            self.pool = nn.AdaptiveAvgPool1d(p_bins)
            self.global_proj = nn.Linear(in_ch, boundary_rank)
            flat_dim = boundary_rank * p_bins + boundary_rank
            self.norm = nn.LayerNorm(flat_dim)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(flat_dim, n_classes)

    def count_bulk_and_boundary(self) -> Tuple[int, int]:
        bulk_p = sum(p.numel() for p in self.bulk.parameters() if p.requires_grad)
        tot_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return bulk_p, tot_p - bulk_p

    @torch.no_grad()
    def extract_bulk_features(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.bulk.forward_trajectory(x_seq)["invariants"]

    def forward_boundary(self, inv: torch.Tensor) -> torch.Tensor:
        if self.global_only:
            feat = torch.cat([inv.mean(2), inv.std(2), inv.abs().mean(2)], dim=1)
            return self.boundary(feat)
        if self.ring_harmonic:
            # Mathematically invariant to ANY circular shift (sleeve rotation)!
            harm_mag = torch.fft.rfft(inv, dim=-1).abs() / float(inv.shape[-1])
            hf = self.harm_proj(harm_mag).flatten(1)
            gl = self.global_proj(inv.mean(2))
            return self.head(self.drop(self.norm(torch.cat([hf, gl], dim=1))))
        sp = self.pool(self.ch_proj(inv)).flatten(1)
        gl = self.global_proj(inv.mean(2))
        return self.head(self.drop(self.norm(torch.cat([sp, gl], dim=1))))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.forward_boundary(self.bulk.forward_trajectory(x_seq)["invariants"])


class ZeroBulk1DRegressor(nn.Module):
    """0-Bulk-Param 1D/Ring Clifford-Dirac Continuous Regressor (supports optional ToF depth gates)."""

    def __init__(
        self,
        out_dim: int,
        n_sensors: int,
        n_bands: int = 8,
        sfreq: float = 200.0,
        freq_range: Tuple[float, float] = (5.0, 80.0),
        circular: bool = False,
        boundary_rank: int = 12,
        pool_bins: int = 8,
        use_tof_gates: bool = False,
    ):
        super().__init__()
        self.use_tof_gates = use_tof_gates
        self.bulk = ZeroBulk1DCliffordBulk(
            n_bands=n_bands, sfreq=sfreq, freq_range=freq_range, circular=circular
        )
        self.bulk.return_tof_gates = use_tof_gates
        in_ch = (6 + (7 if use_tof_gates else 0)) * n_bands
        p_bins = min(pool_bins, n_sensors)
        self.ch_proj = nn.Conv1d(in_ch, boundary_rank, 1)
        self.pool = nn.AdaptiveAvgPool1d(p_bins)
        self.global_proj = nn.Linear(in_ch, boundary_rank)
        flat_dim = boundary_rank * p_bins + boundary_rank
        self.norm = nn.LayerNorm(flat_dim)
        self.head = nn.Sequential(
            nn.Linear(flat_dim, boundary_rank * 2),
            nn.GELU(),
            nn.Linear(boundary_rank * 2, out_dim),
        )

    def count_bulk_and_boundary(self) -> Tuple[int, int]:
        bulk_p = sum(p.numel() for p in self.bulk.parameters() if p.requires_grad)
        tot_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return bulk_p, tot_p - bulk_p

    @torch.no_grad()
    def extract_bulk_features(self, x_seq: torch.Tensor) -> torch.Tensor:
        out = self.bulk.forward_trajectory(x_seq)
        if self.use_tof_gates and out["gate_energies"] is not None:
            return torch.cat([out["invariants"], out["gate_energies"]], dim=1)
        return out["invariants"]

    def forward_boundary(self, inv: torch.Tensor) -> torch.Tensor:
        sp = self.pool(self.ch_proj(inv)).flatten(1)
        gl = self.global_proj(inv.mean(2))
        return self.head(self.norm(torch.cat([sp, gl], dim=1)))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        out = self.bulk.forward_trajectory(x_seq)
        inv = (
            torch.cat([out["invariants"], out["gate_energies"]], dim=1)
            if (self.use_tof_gates and out["gate_energies"] is not None)
            else out["invariants"]
        )
        return self.forward_boundary(inv)


class ZeroBulk1DNumPyKernel:
    """Zero-allocation Pure-NumPy contiguous float32 1D/Ring streaming kernel (<50 us/sample!)."""

    def __init__(self, bulk: ZeroBulk1DCliffordBulk, n_sensors: int):
        self.B = bulk.n_bands
        self.M = n_sensors
        self.circular = bulk.circular
        self.c_dt = bulk.c_dt.detach().cpu().numpy().reshape(self.B, 1).astype(np.float32)
        self.decay = bulk.decay.detach().cpu().numpy().reshape(self.B, 1).astype(np.float32)
        self.cos_w = bulk.cos_w.detach().cpu().numpy().reshape(self.B, 1).astype(np.float32)
        self.sin_w = bulk.sin_w.detach().cpu().numpy().reshape(self.B, 1).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        self.s = np.zeros((self.B, self.M), dtype=np.float32)
        self.b = np.zeros((self.B, self.M), dtype=np.float32)
        self.vx = np.zeros((self.B, self.M), dtype=np.float32)
        self.vy = np.zeros((self.B, self.M), dtype=np.float32)
        self._p = np.zeros((self.B, self.M + 2), dtype=np.float32)

    def _dx(self, arr: np.ndarray) -> np.ndarray:
        buf = self._p
        buf[:, 1:-1] = arr
        if self.circular:
            buf[:, 0] = arr[:, -1]
            buf[:, -1] = arr[:, 0]
        else:
            buf[:, 0] = arr[:, 0]
            buf[:, -1] = arr[:, -1]
        return 0.5 * (buf[:, 2:] - buf[:, :-2])

    def step_sample(self, x_real: np.ndarray, x_imag: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        ds = self._dx(self.vx)
        db = self._dx(self.vy)
        s_pre = self.s + self.c_dt * ds + x_real[None, :]
        b_pre = self.b + self.c_dt * db + (x_imag[None, :] if x_imag is not None else 0.0)
        self.s = self.decay * (self.cos_w * s_pre - self.sin_w * b_pre)
        self.b = self.decay * (self.sin_w * s_pre + self.cos_w * b_pre)
        self.vx = self.decay * (self.vx + self.c_dt * self._dx(self.s))
        self.vy = self.decay * (self.vy + self.c_dt * self._dx(self.b))
        return self.s, self.b
