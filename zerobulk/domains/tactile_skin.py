"""Domain: Robotic Tactile Skins (16x16 Elastomer Shear/Slip & Rotational Chirality).

Models a 16x16 viscoelastic elastomer taxel skin recording 3-axis tactile stress
(normal pressure p_z, tangential shear tau_x, tau_y) at 1 kHz closed-loop rate.
Includes 4 dynamically distinct manipulation/slip regimes (energy-normalized so
static normal-force shortcuts fail):
  0: Stable Grasp (damped normal micro-ripple, zero net slip/chirality)
  1: Translational Linear Slip (random angle, coherent Poynting shear wave)
  2: Clockwise Rotational Slip (negative bivector chirality tau_x ^ tau_y)
  3: Counter-Clockwise Rotational Slip (positive bivector chirality tau_x ^ tau_y)
Also supports contact-shift drift (simulating object shift on the fingertip).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def simulate_tactile_skin_batch(
    n_samples: int,
    grid_size: int = 16,
    n_frames: int = 12,
    seed: int = 42,
    shift_drift: bool = False,
) -> Dict[str, np.ndarray]:
    """Generate 16x16 3-axis (normal, shear_x, shear_y) elastomer tactile episodes."""
    rng = np.random.default_rng(seed)
    H = W = grid_size
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")

    labels = np.arange(n_samples, dtype=np.int64) % 4
    rng.shuffle(labels)
    X = np.zeros((n_samples, n_frames, 3, H, W), dtype=np.float32)

    for i in range(n_samples):
        cls = int(labels[i])
        cx = rng.uniform(-0.22, 0.22) + (0.18 if shift_drift else 0.0)
        cy = rng.uniform(-0.22, 0.22) - (0.15 if shift_drift else 0.0)
        dx = xx - cx
        dy = yy - cy
        r = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)
        angle = rng.uniform(0.0, 2.0 * np.pi)
        freq = rng.uniform(0.55, 0.90)
        k_wave = rng.uniform(4.2, 5.8)

        # Contact patch envelope (Gaussian Hertzian pressure profile)
        patch = np.exp(-0.5 * (r / 0.58) ** 2)

        for t in range(n_frames):
            phase = freq * t
            # Normal pressure with traveling elastic contact ripples
            if cls == 0:  # Stable grasp: standing symmetric micro-ripple, random zero-mean jitter
                p_n = patch * (1.0 + 0.18 * np.cos(k_wave * r) * np.cos(phase))
                sx = patch * 0.25 * np.cos(k_wave * r + phase) * (dx / (r + 0.15))
                sy = patch * 0.25 * np.cos(k_wave * r + phase) * (dy / (r + 0.15))
            elif cls == 1:  # Linear translational slip along random angle
                kx, ky = np.cos(angle), np.sin(angle)
                proj = kx * dx + ky * dy
                wave = np.sin(k_wave * proj - phase * 1.4)
                p_n = patch * (1.0 + 0.22 * wave)
                # Shear traction wave traveling coherently along slip vector
                sx = patch * (0.55 * kx * (0.6 + 0.4 * wave) + 0.20 * np.cos(k_wave * proj - phase * 1.4) * kx)
                sy = patch * (0.55 * ky * (0.6 + 0.4 * wave) + 0.20 * np.cos(k_wave * proj - phase * 1.4) * ky)
            elif cls == 2:  # Clockwise rotational slip (tangential swirl + CW traveling ripple)
                wave = np.sin(2.0 * theta + k_wave * r + phase * 1.4)
                p_n = patch * (1.0 + 0.22 * wave)
                # CW tangent vector = (+dy, -dx) / r
                tx, ty = dy / (r + 0.12), -dx / (r + 0.12)
                sx = patch * (0.55 * tx * (0.6 + 0.4 * wave))
                sy = patch * (0.55 * ty * (0.6 + 0.4 * wave))
            else:  # Counter-Clockwise rotational slip (CCW tangent = (-dy, +dx) / r)
                wave = np.sin(2.0 * theta - k_wave * r - phase * 1.4)
                p_n = patch * (1.0 + 0.22 * wave)
                tx, ty = -dy / (r + 0.12), dx / (r + 0.12)
                sx = patch * (0.55 * tx * (0.6 + 0.4 * wave))
                sy = patch * (0.55 * ty * (0.6 + 0.4 * wave))

            X[i, t, 0] = p_n
            X[i, t, 1] = sx
            X[i, t, 2] = sy

    noise_std = 0.14 if shift_drift else 0.08
    X += rng.normal(0.0, noise_std, size=X.shape).astype(np.float32)

    # Anti-shortcut per-episode per-channel z-scoring (removes raw force magnitude shortcuts!)
    mu = X.mean(axis=(1, 3, 4), keepdims=True)
    sd = X.std(axis=(1, 3, 4), keepdims=True) + 1e-5
    X = ((X - mu) / sd).astype(np.float32)
    return {"X": X, "y": labels}
