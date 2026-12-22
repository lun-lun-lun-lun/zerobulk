"""Domain: Portable Wave Imaging & Sensing (Ultrafast Handheld Ultrasound Localization).

Real 2D acoustic wave equation FDTD simulator (d^2 p / dt^2 = c(x,z)^2 * Lap(p)):
Fires a broadband plane-wave ultrasonic pulse from a sparse 16-element handheld
linear transducer probe at z = 0 into noisy heterogeneous tissue containing a
localized scatterer/inclusion at continuous coordinates (x_0, z_0).

Records the back-scattered RF echo array (T = 48 time steps, M = 16 probe elements)
and benchmarks 0-bulk 1+1D Clifford-Dirac acoustic wave back-propagation vs. standard
1D/2D CNN baselines for sub-millisecond inclusion localization (x_0, z_0).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def simulate_ultrasound_probe_batch(
    n_samples: int,
    n_elements: int = 16,
    n_times: int = 64,
    seed: int = 42,
    noisy_tissue: bool = False,
) -> Dict[str, np.ndarray]:
    """Run true 2D acoustic FDTD wave scattering for n_samples tissue targets.

    Returns:
      X: (N, T, M) float32 back-scattered echo array (incident pulse muted)
      y_pos: (N, 2) float32 normalized inclusion coordinates (x_norm, z_norm) in [-1, 1]
    """
    rng = np.random.default_rng(seed)
    H, W = 24, n_elements  # z in [0..23], x in [0..15]
    c_bg = 0.50  # CFL-safe acoustic wave speed (c*dt/dx = 0.50 < 1/sqrt(2))

    # Build heterogeneous tissue speed maps c^2(z, x) for all N samples in batch!
    # With z0 in [5.5, 14.0] and c_bg = 0.50, round-trip echo times span t ~ 22..56,
    # fitting cleanly inside n_times = 64 without truncating deep scatterer echoes.
    zz, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    x0 = rng.uniform(2.5, W - 3.5, size=n_samples).astype(np.float32)
    z0 = rng.uniform(5.5, 14.0, size=n_samples).astype(np.float32)

    # Background tissue speckle heterogeneity + localized high-contrast inclusion scatterer
    speckle_amp = 0.008 if noisy_tissue else 0.005
    c_map = np.full((n_samples, H, W), c_bg, dtype=np.float32)
    c_map += rng.normal(0.0, speckle_amp, size=(n_samples, H, W)).astype(np.float32)

    for i in range(n_samples):
        r2 = (xx - x0[i]) ** 2 + (zz - z0[i]) ** 2
        # Localized acoustic impedance contrast (cyst/tumor scatterer)
        c_map[i] += 0.20 * np.exp(-0.5 * r2 / 2.0)

    c2 = np.clip(c_map, 0.25, 0.66) ** 2

    # Run vectorized 2D acoustic FDTD for both target tissue AND homogeneous reference
    # (subtracting reference isolates exact back-scattered echoes, as in real pulse-echo!)
    def _run_fdtd(c2_arr: np.ndarray) -> np.ndarray:
        N = c2_arr.shape[0]
        p_prev = np.zeros((N, H, W), dtype=np.float32)
        p_cur = np.zeros((N, H, W), dtype=np.float32)
        rec = np.zeros((N, n_times, W), dtype=np.float32)
        # Gradual absorbing sponge at bottom & lateral walls to suppress reverberations
        damp = np.ones((1, H, W), dtype=np.float32)
        for k, d_val in enumerate([0.96, 0.91, 0.84, 0.75, 0.65]):
            damp[:, H - 5 + k, :] = np.minimum(damp[:, H - 5 + k, :], d_val)
        damp[:, :, 0] *= 0.82
        damp[:, :, 1] *= 0.92
        damp[:, :, -1] *= 0.82
        damp[:, :, -2] *= 0.92

        for t in range(n_times):
            # Ricker wavelet plane-wave transmit pulse from probe row z=1
            if t < 10:
                tau = (t - 4.0) / 1.8
                src = (1.0 - 2.0 * tau * tau) * np.exp(-tau * tau)
                p_cur[:, 1, :] += np.float32(src)

            pp = np.pad(p_cur, ((0, 0), (1, 1), (1, 1)), mode="edge")
            lap = pp[:, :-2, 1:-1] + pp[:, 2:, 1:-1] + pp[:, 1:-1, :-2] + pp[:, 1:-1, 2:] - 4.0 * p_cur
            p_next = (2.0 * p_cur - p_prev + c2_arr * lap) * damp
            p_prev, p_cur = p_cur, p_next
            rec[:, t, :] = p_cur[:, 1, :]
        return rec

    ref_echo = _run_fdtd(np.full((1, H, W), c_bg * c_bg, dtype=np.float32))
    raw_echo = _run_fdtd(c2) - ref_echo

    # Mute transmit ring-down window (t < 10) + add realistic receiver thermal noise
    raw_echo[:, :10, :] = 0.0
    rx_noise = 0.008 if noisy_tissue else 0.003
    raw_echo += rng.normal(0.0, rx_noise, size=raw_echo.shape).astype(np.float32)

    # Normalize per shot (AGC)
    sd = raw_echo.std(axis=(1, 2), keepdims=True) + 1e-5
    X = (raw_echo / sd).astype(np.float32)

    y_pos = np.stack(
        [2.0 * (x0 / (W - 1.0)) - 1.0, 2.0 * ((z0 - 5.5) / (14.0 - 5.5)) - 1.0],
        axis=1,
    ).astype(np.float32)
    return {"X": X, "y_pos": y_pos}
