"""Domain: Seismology Early-Warning (2D Elastic P-Wave Divergence vs. S-Wave Curl).

In 2D linear elastodynamics (Navier-Lamé equations), seismic waves split into:
  - P-waves (primary, fast compressional): pure divergence  div(v) != 0, curl(v) == 0
  - S-waves (secondary, slower shear):     pure curl        div(v) == 0, curl(v) != 0

Notice the exact Clifford-Dirac physics match:
  D(v_x e_1 + v_y e_2) = (dx v_x + dy v_y) [SCALAR = P-wave!]
                       + (dx v_y - dy v_x) e_12 [BIVECTOR = S-wave!]
Our 0-parameter Clifford-Dirac bulk analytically separates P-waves from S-waves
and extracts Poynting propagation direction for earthquake early-warning azimuth
(cos(theta), sin(theta)) + wave-type discrimination!
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def simulate_seismic_array_batch(
    n_samples: int,
    grid_size: int = 12,
    n_frames: int = 24,
    seed: int = 42,
    high_noise: bool = False,
) -> Dict[str, np.ndarray]:
    """Generate 2-component (v_x, v_y) 2D seismic array recordings (N, T, 2, H, W).

    Tasks:
      - y_type (3 classes):
          0: Pure P-wave early arrival (compressional, longitudinal polarization || k)
          1: Pure S-wave arrival (transverse shear polarization perp k)
          2: Mixed P+S earthquake wavefront (fast P followed by high-energy S!)
      - y_azim (2 continuous targets): (cos(theta), sin(theta)) epicenter propagation vector!
    """
    rng = np.random.default_rng(seed)
    H = W = grid_size
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")

    y_type = np.arange(n_samples, dtype=np.int64) % 3
    rng.shuffle(y_type)
    azim = rng.uniform(-np.pi, np.pi, size=n_samples).astype(np.float32)

    X = np.zeros((n_samples, n_frames, 2, H, W), dtype=np.float32)
    t_arr = np.arange(n_frames, dtype=np.float32)

    for i in range(n_samples):
        cls = int(y_type[i])
        th = azim[i]
        # Propagation unit vector k = (kx, ky), transverse shear unit vector s = (-ky, kx)
        kx, ky = float(np.cos(th)), float(np.sin(th))
        sx, sy = -ky, kx
        proj = kx * xx + ky * yy  # distance along propagation direction

        c_p = rng.uniform(0.26, 0.34)   # fast P-wave speed
        c_s = c_p / 1.73                # physical Vp / Vs ~ sqrt(3) ratio!
        t0 = rng.uniform(4.0, 7.0)
        f0 = rng.uniform(0.45, 0.75)

        def _ricker(tau: np.ndarray) -> np.ndarray:
            u = (tau * f0)
            return (1.0 - 2.0 * u * u) * np.exp(-u * u)

        for t in range(n_frames):
            tau_p = (t - t0) - proj / c_p
            tau_s = (t - (t0 + 4.5)) - proj / c_s
            wp = _ricker(tau_p)
            ws = _ricker(tau_s)

            if cls == 0:  # P-wave only (polarized parallel to k -> pure divergence!)
                vx = wp * kx
                vy = wp * ky
            elif cls == 1:  # S-wave only (polarized perpendicular to k -> pure curl!)
                vx = ws * sx
                vy = ws * sy
            else:  # Mixed P + S earthquake arrival
                vx = 0.75 * wp * kx + 1.0 * ws * sx
                vy = 0.75 * wp * ky + 1.0 * ws * sy

            X[i, t, 0] = vx
            X[i, t, 1] = vy

    noise_std = 0.22 if high_noise else 0.12
    X += rng.normal(0.0, noise_std, size=X.shape).astype(np.float32)

    # Episode-level energy normalization (removes amplitude shortcuts!)
    rms = np.sqrt(np.mean(X * X, axis=(1, 2, 3, 4), keepdims=True)) + 1e-5
    X = (X / rms).astype(np.float32)
    y_azim = np.stack([np.cos(azim), np.sin(azim)], axis=1).astype(np.float32)
    return {"X": X, "y_type": y_type, "y_azim": y_azim}
