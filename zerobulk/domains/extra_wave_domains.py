"""Bonus Newly Researched S-Tier Wave-Field Domains for ZeroBulk:

1. Cardiac Electrophysiology — Atrial Fibrillation Spiral-Wave Rotor Detection:
   True 2D Aliev-Panfilov cardiac excitable-tissue PDE recorded on an 8x8
   intracardiac basket catheter / body-surface vest. Distinguishes:
     0: Normal Sinus Planar Wave
     1: Focal Ectopic Pacemaker Source (outward radial div(s*v) > 0)
     2: Clockwise Reentrant AFib Spiral Rotor (negative chirality)
     3: Counter-Clockwise Reentrant AFib Spiral Rotor (positive chirality)
   Targets microwatt implantable cardiac defibrillators (ICDs) & mapping catheters.

2. Tokamak Fusion Plasma — MHD Disruption Early Warning (16-Coil Mirnov Ring):
   Models a periodic 16-coil toroidal Mirnov magnetic pickup ring sensing rotating
   helical Magnetohydrodynamic (MHD) tearing-mode wave perturbations (m=1, 2, 3)
   and the sharp frequency-slowdown ("mode locking") precursor before plasma
   disruption! Targets deterministic <100 us tokamak plasma control systems (PCS).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


# =============================================================================
# 1. Cardiac Electrophysiology: 2D Aliev-Panfilov AFib Rotor Detection (8x8)
# =============================================================================

def _lap_2d(u: np.ndarray) -> np.ndarray:
    up = np.pad(u, ((0, 0), (1, 1), (1, 1)), mode="edge")
    return up[:, :-2, 1:-1] + up[:, 2:, 1:-1] + up[:, 1:-1, :-2] + up[:, 1:-1, 2:] - 4.0 * u


def simulate_cardiac_afib_batch(
    n_samples: int,
    grid_size: int = 8,
    n_frames: int = 14,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Simulate 8x8 intracardiac catheter recordings via 2D Aliev-Panfilov cardiac PDE.

    Classes (energy-normalized so static amplitude shortcuts fail):
      0: Normal Sinus Planar Wave
      1: Focal Ectopic Pacemaker (radial outward wave)
      2: Clockwise Reentrant AFib Rotor
      3: Counter-Clockwise Reentrant AFib Rotor
    """
    rng = np.random.default_rng(seed)
    H = W = grid_size
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")

    # Aliev-Panfilov cardiac action-potential parameters
    k_ap, a_ap, eps0, mu1, mu2 = 8.0, 0.15, 0.002, 0.2, 0.3
    diff_u, dt = 0.14, 0.06

    labels = np.arange(n_samples, dtype=np.int64) % 4
    rng.shuffle(labels)

    u = np.zeros((n_samples, H, W), dtype=np.float32)
    v = np.zeros((n_samples, H, W), dtype=np.float32)

    for i in range(n_samples):
        cls = int(labels[i])
        cx, cy = rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25)
        dx, dy = xx - cx, yy - cy
        r = np.sqrt(dx * dx + dy * dy)
        th = np.arctan2(dy, dx)
        rot = rng.uniform(0.0, 2.0 * np.pi)

        if cls == 0:  # Sinus planar sweep
            proj = np.cos(rot) * dx + np.sin(rot) * dy
            phase = 3.2 * proj + rng.uniform(0, 2 * np.pi)
        elif cls == 1:  # Focal ectopic pacemaker (radial outward)
            phase = 3.6 * r + rng.uniform(0, 2 * np.pi)
        elif cls == 2:  # CW AFib spiral rotor
            phase = -(th + rot) + 2.8 * r
        else:  # CCW AFib spiral rotor
            phase = +(th + rot) + 2.8 * r

        u[i] = np.clip(0.5 + 0.45 * np.cos(phase), 0.0, 1.0)
        v[i] = np.clip(0.5 + 0.45 * np.sin(phase), 0.0, 1.5)

    frames = np.zeros((n_samples, n_frames, H, W), dtype=np.float32)
    # Short warmup onto Aliev-Panfilov cardiac wavefront manifold
    for _ in range(12):
        du = -k_ap * u * (u - a_ap) * (u - 1.0) - u * v + diff_u * _lap_2d(u)
        eps = eps0 + mu1 * v / (u + mu2)
        dv = eps * (-v - k_ap * u * (u - a_ap - 1.0))
        u = np.clip(u + dt * du, 0.0, 1.2)
        v = np.clip(v + dt * dv, 0.0, 2.5)

    for t in range(n_frames):
        frames[:, t] = u
        for _ in range(4):
            du = -k_ap * u * (u - a_ap) * (u - 1.0) - u * v + diff_u * _lap_2d(u)
            eps = eps0 + mu1 * v / (u + mu2)
            dv = eps * (-v - k_ap * u * (u - a_ap - 1.0))
            u = np.clip(u + dt * du + rng.normal(0.0, 0.008, u.shape).astype(np.float32), 0.0, 1.2)
            v = np.clip(v + dt * dv, 0.0, 2.5)

    frames += rng.normal(0.0, 0.04, frames.shape).astype(np.float32)
    mu = frames.mean(axis=(1, 2, 3), keepdims=True)
    sd = frames.std(axis=(1, 2, 3), keepdims=True) + 1e-5
    return {"X": ((frames - mu) / sd).astype(np.float32), "y": labels}


# =============================================================================
# 2. Tokamak Fusion Plasma MHD Disruption Early Warning (16-Coil Mirnov Ring)
# =============================================================================

def simulate_tokamak_mhd_batch(
    n_samples: int,
    n_coils: int = 16,
    n_times: int = 32,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Simulate a 16-coil toroidal Mirnov magnetic pickup ring around a tokamak.

    Classes (equalized RMS amplitude so trivial threshold triggers fail!):
      0: Stable Plasma (fast rotating low-amplitude m=3/m=4 turbulence)
      1: Rotating Tearing Mode (coherent rotating m=2 magnetic island, constant velocity)
      2: Imminent Locked-Mode Disruption (m=1/m=2 helical wave decelerating/locking + growing)
    """
    rng = np.random.default_rng(seed)
    phi = np.linspace(0.0, 2.0 * np.pi, n_coils, endpoint=False, dtype=np.float32)[None, :]  # (1, M)
    t_arr = np.arange(n_times, dtype=np.float32)[:, None]                                    # (T, 1)

    labels = np.arange(n_samples, dtype=np.int64) % 3
    rng.shuffle(labels)
    X = np.zeros((n_samples, n_times, n_coils), dtype=np.float32)

    for i in range(n_samples):
        cls = int(labels[i])
        p0 = rng.uniform(0.0, 2.0 * np.pi)
        direction = 1.0 if rng.random() > 0.5 else -1.0

        if cls == 0:  # Stable plasma: fast-rotating benign high-m turbulence
            w1 = direction * rng.uniform(0.55, 0.95)
            w2 = -direction * rng.uniform(0.45, 0.85)
            sig = 0.6 * np.cos(3.0 * phi - w1 * t_arr + p0) + 0.5 * np.cos(4.0 * phi - w2 * t_arr + 0.7 * p0)
        elif cls == 1:  # Coherent rotating m=2 tearing mode (steady rotation speed)
            w = direction * rng.uniform(0.45, 0.80)
            sig = np.cos(2.0 * phi - w * t_arr + p0) + 0.3 * np.cos(3.0 * phi - 1.5 * w * t_arr + p0)
        else:  # Imminent Locked-Mode Disruption: rapid rotational braking (mode locking) + m=1/2 growth
            w0 = direction * rng.uniform(0.55, 0.90)
            tau_lock = rng.uniform(8.0, 14.0)
            # Integrated braking phase int_0^t w0 * exp(-s/tau) ds
            phase_t = w0 * tau_lock * (1.0 - np.exp(-t_arr / tau_lock))
            growth = np.exp(0.035 * t_arr)
            sig = growth * (0.85 * np.cos(2.0 * phi - phase_t + p0) + 0.55 * np.cos(1.0 * phi - 0.5 * phase_t + p0 * 0.5))

        sig += rng.normal(0.0, 0.30, sig.shape)
        # Normalize RMS per window so amplitude-only threshold triggers score near chance!
        rms = np.sqrt(np.mean(sig * sig)) + 1e-6
        X[i] = (sig / rms).astype(np.float32)

    return {"X": X, "y": labels}
