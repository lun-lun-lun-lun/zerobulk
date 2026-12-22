"""Unit tests verifying Clifford-Dirac algebra identities, energy stability,
0-bulk-param isolation, and PyTorch vs Pure-NumPy CPU kernel equivalence.
"""

import numpy as np
import torch

from zerobulk.analysis.symbolic_collapse import (
    CLIFFORD_DIFF_BASIS,
    D4_BASIS,
    project_3x3_weights,
)
from zerobulk.models.clifford_pde import (
    AnalyticalCliffordDiracBulk,
    ZeroBulkCliffordClassifier,
    ZeroBulkCliffordForecaster,
    ZeroBulkCliffordNumPyKernel,
    clifford_dirac_spatial_even_to_odd,
    clifford_dirac_spatial_odd_to_even,
)


def test_dirac_squared_equals_laplacian_on_interior():
    """Verify D^2(s, b) == (dx^2 + dy^2)(s, b) on interior grid points."""
    torch.manual_seed(0)
    s = torch.randn(1, 1, 16, 16)
    b = torch.randn(1, 1, 16, 16)

    vx, vy = clifford_dirac_spatial_even_to_odd(s, b, pad_mode="replicate")
    d2_s, d2_b = clifford_dirac_spatial_odd_to_even(vx, vy, pad_mode="replicate")

    # Central difference applied twice: (f[x+2] - 2f[x] + f[x-2]) / 4
    expected_s = (
        0.25 * (s[:, :, 2:-2, 4:] - 2 * s[:, :, 2:-2, 2:-2] + s[:, :, 2:-2, :-4])
        + 0.25 * (s[:, :, 4:, 2:-2] - 2 * s[:, :, 2:-2, 2:-2] + s[:, :, :-4, 2:-2])
    )
    expected_b = (
        0.25 * (b[:, :, 2:-2, 4:] - 2 * b[:, :, 2:-2, 2:-2] + b[:, :, 2:-2, :-4])
        + 0.25 * (b[:, :, 4:, 2:-2] - 2 * b[:, :, 2:-2, 2:-2] + b[:, :, :-4, 2:-2])
    )
    assert torch.allclose(d2_s[:, :, 2:-2, 2:-2], expected_s, atol=1e-5)
    assert torch.allclose(d2_b[:, :, 2:-2, 2:-2], expected_b, atol=1e-5)


def test_zero_bulk_params_and_long_horizon_stability():
    """Verify AnalyticalCliffordDiracBulk has literally 0 trainable parameters and
    remains strictly bounded over 500 symplectic wave steps."""
    clf = ZeroBulkCliffordClassifier(n_classes=4, grid_h=16, grid_w=16, n_bands=6, global_invariant_only=True)
    bulk_p, bnd_p = clf.count_bulk_and_boundary_params()
    assert bulk_p == 0
    assert 0 < bnd_p < 2000

    fcst = ZeroBulkCliffordForecaster(n_bands=8, forecast_horizon=3, hidden_dim=16)
    f_bulk, f_bnd = fcst.count_bulk_and_boundary_params()
    assert f_bulk == 0
    assert 0 < f_bnd < 1000

    # Long-horizon CFL stability test (500 free steps with impulse)
    x = torch.zeros(1, 500, 16, 16)
    x[:, 0, 8, 8] = 5.0
    out = clf.bulk.forward_trajectory(x)
    assert torch.isfinite(out["s"]).all()
    assert float(out["s"].abs().max()) < 10.0


def test_numpy_kernel_matches_pytorch_bulk():
    """Verify the zero-overhead Pure-NumPy CPU kernel matches PyTorch numerically."""
    torch.manual_seed(7)
    bulk = AnalyticalCliffordDiracBulk(n_bands=6, sfreq=10.0, freq_range=(0.2, 2.0))
    kernel = ZeroBulkCliffordNumPyKernel(bulk, grid_h=16, grid_w=16)

    x_seq = torch.randn(1, 12, 16, 16)
    pt_out = bulk.forward_trajectory(x_seq)

    x_np = x_seq[0].numpy()
    for t in range(12):
        s_np, vx_np, vy_np, b_np = kernel.step_frame(x_np[t])

    np.testing.assert_allclose(s_np, pt_out["s"][0].numpy(), atol=1e-4)
    np.testing.assert_allclose(vx_np, pt_out["vx"][0].numpy(), atol=1e-4)
    np.testing.assert_allclose(vy_np, pt_out["vy"][0].numpy(), atol=1e-4)
    np.testing.assert_allclose(b_np, pt_out["b"][0].numpy(), atol=1e-4)


def test_symbolic_projection_exact_on_known_stencils():
    """Exact Laplacian and gradient stencils must yield R^2 = 1.0 under physical bases."""
    lap = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]]])
    res_d4 = project_3x3_weights(lap, D4_BASIS)
    assert res_d4["energy_r2"] > 0.999999

    grad_x = torch.tensor([[[[0.0, 0.0, 0.0], [-0.5, 0.0, 0.5], [0.0, 0.0, 0.0]]]])
    res_cliff = project_3x3_weights(grad_x, CLIFFORD_DIFF_BASIS)
    assert res_cliff["energy_r2"] > 0.999999
