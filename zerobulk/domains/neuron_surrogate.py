"""Domain: Biophysical Multi-Compartment Neuron Surrogate (Hodgkin-Huxley Cable PDE)
& Neuromorphic Hardware Audit (Int16 Fixed-Point + Event-Driven Spiking).

Ground-Truth Biophysical Solver:
  True 16-compartment active Hodgkin-Huxley dendritic cable PDE:
    C_m dV_i/dt = g_axial*(V_{i-1} - 2V_i + V_{i+1}) - I_Na(V_i,m,h) - I_K(V_i,n) - I_L(V_i) + I_syn_i(t)
  with voltage-gated Na+ (m, h) and K+ (n) kinetics solved at fine dt = 0.05 ms
  substeps (20 substeps per 1 ms readout frame).

Benchmarks ZeroBulkCableSurrogate (0 bulk cable params + <450 active ion-channel
boundary params = <0.9 KB) against standard 1D-CNN surrogates on:
  - Sub-threshold + active action-potential somatic voltage tracking (r, RMSE)
  - Spike-event F1 accuracy
  - Exact wall-clock acceleration factor over the true HH PDE solver!
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np


def _alpha_m(v: np.ndarray) -> np.ndarray:
    dv = v + 40.0
    return np.where(np.abs(dv) < 1e-4, 1.0, 0.1 * dv / (1.0 - np.exp(-dv / 10.0)))


def _beta_m(v: np.ndarray) -> np.ndarray:
    return 4.0 * np.exp(-(v + 65.0) / 18.0)


def _alpha_h(v: np.ndarray) -> np.ndarray:
    return 0.07 * np.exp(-(v + 65.0) / 20.0)


def _beta_h(v: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))


def _alpha_n(v: np.ndarray) -> np.ndarray:
    dv = v + 55.0
    return np.where(np.abs(dv) < 1e-4, 0.1, 0.01 * dv / (1.0 - np.exp(-dv / 10.0)))


def _beta_n(v: np.ndarray) -> np.ndarray:
    return 0.125 * np.exp(-(v + 65.0) / 80.0)


def simulate_hodgkin_huxley_cable_batch(
    n_trials: int,
    n_ms: int = 80,
    n_comp: int = 16,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], float]:
    """Simulate a batch of true 16-compartment active Hodgkin-Huxley neurons.

    Compartment 0 = active soma (full Na+/K+ spiking conductances).
    Compartments 1..15 = active dendritic tree (0.35x Na+/K+ dendritic excitability)
    receiving sparse excitatory & inhibitory synaptic bursts across the tree.

    Returns:
      data dict:
        I_syn:  (N, T_ms, n_comp) float32 synaptic input current (normalized)
        V_soma: (N, T_ms) float32 somatic membrane potential (normalized around rest -65 mV)
        spikes: (N, T_ms) float32 binary spike indicator (V_soma > -10 mV)
      solver_ms_per_trial: exact true HH PDE wall-clock runtime per trial (ms)
    """
    rng = np.random.default_rng(seed)

    # Generate realistic sparse exponential-decay synaptic input bursts across 16 dendritic sites
    I_syn = np.zeros((n_trials, n_ms, n_comp), dtype=np.float32)
    cur = np.zeros((n_trials, n_comp), dtype=np.float32)
    for t in range(n_ms):
        # Poisson synaptic events (excitatory + occasional inhibitory)
        exc = (rng.random((n_trials, n_comp)) < 0.055).astype(np.float32) * rng.uniform(8.0, 26.0, (n_trials, n_comp)).astype(np.float32)
        inh = (rng.random((n_trials, n_comp)) < 0.025).astype(np.float32) * rng.uniform(5.0, 14.0, (n_trials, n_comp)).astype(np.float32)
        cur = 0.72 * cur + exc - inh
        I_syn[:, t] = cur

    # True biophysical Hodgkin-Huxley parameters
    C_m = 1.0
    g_L = 0.3
    E_Na, E_K, E_L = 50.0, -77.0, -54.387
    g_axial = 0.45  # dendritic axial coupling conductance

    # Active channel density profile: strong at soma (comp 0), active dendrites (comp 1..15)
    active_scale = np.full((1, n_comp), 0.30, dtype=np.float64)
    active_scale[0, 0] = 1.00
    g_Na = 120.0 * active_scale
    g_K = 36.0 * active_scale

    V = np.full((n_trials, n_comp), -65.0, dtype=np.float64)
    m = np.full((n_trials, n_comp), 0.0529, dtype=np.float64)
    h = np.full((n_trials, n_comp), 0.5961, dtype=np.float64)
    n = np.full((n_trials, n_comp), 0.3177, dtype=np.float64)

    substeps = 20  # dt = 0.05 ms -> 20 substeps per 1 ms frame
    dt = 1.0 / substeps
    V_soma_rec = np.zeros((n_trials, n_ms), dtype=np.float32)
    spikes_rec = np.zeros((n_trials, n_ms), dtype=np.float32)

    t0 = time.perf_counter()
    for t in range(n_ms):
        I_t = I_syn[:, t].astype(np.float64)
        peak_v = np.full(n_trials, -100.0, dtype=np.float64)
        for _ in range(substeps):
            # Sealed-end (Neumann) 1D axial dendritic Laplacian
            vp = np.pad(V, ((0, 0), (1, 1)), mode="edge")
            I_ax = g_axial * (vp[:, :-2] + vp[:, 2:] - 2.0 * V)

            I_Na = g_Na * (m**3) * h * (V - E_Na)
            I_K = g_K * (n**4) * (V - E_K)
            I_L = g_L * (V - E_L)

            dV = (I_t + I_ax - I_Na - I_K - I_L) / C_m
            dm = _alpha_m(V) * (1.0 - m) - _beta_m(V) * m
            dh = _alpha_h(V) * (1.0 - h) - _beta_h(V) * h
            dn = _alpha_n(V) * (1.0 - n) - _beta_n(V) * n

            V = np.clip(V + dt * dV, -100.0, 70.0)
            m = np.clip(m + dt * dm, 0.0, 1.0)
            h = np.clip(h + dt * dh, 0.0, 1.0)
            n = np.clip(n + dt * dn, 0.0, 1.0)
            peak_v = np.maximum(peak_v, V[:, 0])

        V_soma_rec[:, t] = ((V[:, 0] + 65.0) / 30.0).astype(np.float32)
        spikes_rec[:, t] = (peak_v > -10.0).astype(np.float32)

    solver_ms_per_trial = (time.perf_counter() - t0) * 1000.0 / max(1, n_trials)
    return (
        {
            "I_syn": (I_syn / 15.0).astype(np.float32),
            "V_soma": V_soma_rec,
            "spikes": spikes_rec,
        },
        solver_ms_per_trial,
    )
