"""Domain: RF Phased-Array Radar (Complex I/Q Micro-Doppler & Bearing Decoding).

Simulates a 16-element uniform linear phased-array radar (half-wavelength spacing)
receiving complex baseband I/Q electromagnetic echoes (N, T=32, 2 [I, Q], M=16):
  - Spatial phase progression across elements m=0..15 encodes Angle of Arrival (AoA)
    via exp(i * pi * m * sin(theta))
  - Temporal phase spin encodes radial Doppler shift + micro-Doppler modulation
    (e.g. rotating drone blades vs rigid vehicle vs tangential crossing vs clutter!)

4 classes (equalized total RF power so amplitude shortcuts score chance ~25%):
  0: Stationary Clutter / Multipath (zero Doppler, random bearing)
  1: Approaching Rigid Target (positive Doppler spin, steady envelope)
  2: Receding Rigid Target (negative Doppler spin, steady envelope)
  3: Hovering / Moving Drone with Micro-Doppler Rotor Sidebands (AM+FM blade signature)
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def simulate_rf_radar_batch(
    n_samples: int,
    n_antennas: int = 16,
    n_times: int = 32,
    seed: int = 42,
    low_snr: bool = False,
) -> Dict[str, np.ndarray]:
    """Generate complex I/Q phased-array radar echo tensors (N, T, 2, M)."""
    rng = np.random.default_rng(seed)
    m_idx = np.arange(n_antennas, dtype=np.float32)[None, :]   # (1, M)
    t_idx = np.arange(n_times, dtype=np.float32)[:, None]      # (T, 1)

    labels = np.arange(n_samples, dtype=np.int64) % 4
    rng.shuffle(labels)

    X = np.zeros((n_samples, n_times, 2, n_antennas), dtype=np.float32)
    aoa = rng.uniform(-np.pi / 3.0, np.pi / 3.0, size=n_samples).astype(np.float32)

    for i in range(n_samples):
        cls = int(labels[i])
        th = aoa[i]
        phi0 = rng.uniform(0.0, 2.0 * np.pi)
        spatial_phase = np.pi * np.sin(th) * m_idx  # exact Maxwell plane-wave phase progression

        if cls == 0:  # Stationary multipath clutter (near-zero Doppler + secondary reflection)
            th2 = rng.uniform(-np.pi / 3.0, np.pi / 3.0)
            sig = np.exp(1j * (spatial_phase + phi0)) + 0.45 * np.exp(1j * (np.pi * np.sin(th2) * m_idx + phi0 * 0.7))
            sig = np.broadcast_to(sig, (n_times, n_antennas)).copy()
        elif cls == 1:  # Approaching target (positive radial Doppler omega_d > 0)
            wd = rng.uniform(0.32, 0.78)
            sig = np.exp(1j * (spatial_phase + wd * t_idx + phi0))
        elif cls == 2:  # Receding target (negative radial Doppler omega_d < 0)
            wd = -rng.uniform(0.32, 0.78)
            sig = np.exp(1j * (spatial_phase + wd * t_idx + phi0))
        else:  # Drone with spinning blades (bulk slow drift + micro-Doppler FM/AM sidebands!)
            wd = rng.uniform(-0.18, 0.18)
            w_blade = rng.uniform(0.9, 1.5)
            beta_fm = rng.uniform(0.8, 1.4)
            sig = (1.0 + 0.35 * np.cos(w_blade * t_idx)) * np.exp(
                1j * (spatial_phase + wd * t_idx + beta_fm * np.sin(w_blade * t_idx) + phi0)
            )

        noise_lvl = 0.65 if low_snr else 0.35
        noise = (rng.normal(0.0, noise_lvl, sig.shape) + 1j * rng.normal(0.0, noise_lvl, sig.shape)) / np.sqrt(2.0)
        rx = sig + noise
        # Normalize complex power per CPI (coherent processing interval) -> defeats power shortcuts!
        rms = np.sqrt(np.mean(np.abs(rx) ** 2)) + 1e-6
        rx = rx / rms
        X[i, :, 0, :] = rx.real.astype(np.float32)
        X[i, :, 1, :] = rx.imag.astype(np.float32)

    return {"X": X, "y": labels, "aoa": np.sin(aoa).astype(np.float32)}
