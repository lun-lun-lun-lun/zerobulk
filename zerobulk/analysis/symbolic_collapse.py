"""Symbolic Weight-Inspection Collapse Test.

Directly tests @cirnosad and @Revedelune9's hypothesis on trained unconstrained
3x3 looped conv filters:
  1. Measures exact R^2 variance explained when projecting every learned 3x3
     spatial filter onto:
       (a) The 3-parameter D4-symmetric isotropic basis (center, cardinal, diagonal)
       (b) The 4-parameter Clifford-Dirac + Laplacian differential basis
           (identity, dx, dy, laplacian)
       (c) Their combined 5-parameter physical basis (center, cardinal, diagonal, dx, dy)
  2. Performs zero-shot symbolic weight replacement (swapping the learned 3x3
     filters with their exact projected basis kernels) and measures performance
     retention + effective parameter reduction!
"""

from __future__ import annotations

import copy
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn as nn


def _orthonormalize(basis_9: np.ndarray) -> np.ndarray:
    """Gram-Schmidt / QR orthonormalization of shape (K, 9) basis vectors."""
    q, _ = np.linalg.qr(basis_9.T)  # (9, K)
    return q.T  # (K, 9)


# 1) 3-parameter D4-symmetric isotropic basis (what @Revedelune9's Helium locked!)
D4_BASIS = _orthonormalize(
    np.array(
        [
            [0, 0, 0, 0, 1, 0, 0, 0, 0],  # center
            [0, 1, 0, 1, 0, 1, 0, 1, 0],  # cardinal neighbors
            [1, 0, 1, 0, 0, 0, 1, 0, 1],  # diagonal neighbors
        ],
        dtype=np.float64,
    )
)

# 2) 4-parameter Clifford-Dirac + Laplacian differential basis (I, dx, dy, laplacian)
CLIFFORD_DIFF_BASIS = _orthonormalize(
    np.array(
        [
            [0, 0, 0, 0, 1, 0, 0, 0, 0],     # identity
            [0, 0, 0, -1, 0, 1, 0, 0, 0],    # dx (e1 * d_x)
            [0, -1, 0, 0, 0, 0, 0, 1, 0],    # dy (e2 * d_y)
            [0, 1, 0, 1, -4, 1, 0, 1, 0],    # 5-pt Laplacian (D^2)
        ],
        dtype=np.float64,
    )
)

# 3) 5-parameter combined Physical Basis (D4 isotropic + first-order Dirac gradient)
PHYSICAL_5_BASIS = _orthonormalize(
    np.array(
        [
            [0, 0, 0, 0, 1, 0, 0, 0, 0],     # center
            [0, 1, 0, 1, 0, 1, 0, 1, 0],     # cardinal (gives Laplacian with center)
            [1, 0, 1, 0, 0, 0, 1, 0, 1],     # diagonal (9-pt isotropic stencil)
            [0, 0, 0, -1, 0, 1, 0, 0, 0],    # dx
            [0, -1, 0, 0, 0, 0, 0, 1, 0],    # dy
        ],
        dtype=np.float64,
    )
)


def project_3x3_weights(weight_tensor: torch.Tensor, basis_q: np.ndarray) -> Dict[str, object]:
    """Project (C_out, C_in, 3, 3) conv weights onto orthonormal basis_q (K, 9)."""
    w_np = weight_tensor.detach().cpu().numpy().astype(np.float64)
    orig_shape = w_np.shape
    flat = w_np.reshape(-1, 9)  # (M, 9)
    coeffs = flat @ basis_q.T   # (M, K)
    proj = coeffs @ basis_q     # (M, 9)

    ss_res = np.sum((flat - proj) ** 2)
    ss_tot = np.sum((flat - flat.mean(axis=1, keepdims=True)) ** 2) + 1e-12
    # Also compute uncentered energy fraction captured (more standard for zero-mean filters)
    energy_r2 = 1.0 - ss_res / (np.sum(flat**2) + 1e-12)
    centered_r2 = 1.0 - ss_res / ss_tot

    # Per-filter energy R^2 distribution
    per_filter_r2 = 1.0 - np.sum((flat - proj) ** 2, axis=1) / (np.sum(flat**2, axis=1) + 1e-12)

    proj_tensor = torch.from_numpy(proj.reshape(orig_shape).astype(np.float32)).to(weight_tensor.device)
    return {
        "energy_r2": float(energy_r2),
        "centered_r2": float(centered_r2),
        "median_filter_r2": float(np.median(per_filter_r2)),
        "p90_filter_r2": float(np.percentile(per_filter_r2, 90)),
        "proj_tensor": proj_tensor,
        "param_compression_ratio": 9.0 / basis_q.shape[0],
    }


def run_symbolic_collapse_audit(
    model: nn.Module,
    conv_attr: str,
    eval_fn: Callable[[nn.Module], float],
) -> Dict[str, Dict[str, float]]:
    """Inspect a trained LoopedConvPDENet's 3x3 bulk filters & test zero-shot collapse."""
    base_metric = float(eval_fn(model))
    conv_layer: nn.Conv2d = getattr(model, conv_attr)
    w = conv_layer.weight.data

    results: Dict[str, Dict[str, float]] = {
        "unconstrained": {"metric": base_metric, "energy_r2": 1.0, "dof_per_3x3": 9}
    }

    for name, basis in [
        ("d4_symmetric_3dof", D4_BASIS),
        ("clifford_dirac_4dof", CLIFFORD_DIFF_BASIS),
        ("physical_d4_plus_dirac_5dof", PHYSICAL_5_BASIS),
    ]:
        info = project_3x3_weights(w, basis)
        m_copy = copy.deepcopy(model)
        getattr(m_copy, conv_attr).weight.data.copy_(info["proj_tensor"])
        proj_metric = float(eval_fn(m_copy))
        results[name] = {
            "metric": proj_metric,
            "delta": proj_metric - base_metric,
            "energy_r2": info["energy_r2"],
            "centered_r2": info["centered_r2"],
            "median_filter_r2": info["median_filter_r2"],
            "dof_per_3x3": int(basis.shape[0]),
            "param_compression": info["param_compression_ratio"],
        }

    return results
