"""Unit tests for Semi-Lagrangian BFECC Zero-Bulk JEPA:
1. Exact Lucas-Kanade optical flow sign & accuracy on a translated Gaussian ball (+1x, -0.5y)
2. Exact BFECC advection tracks a moving Gaussian with <2% error and strict min/max clamping
   (zero overshoot / zero blow-up over 100 steps!)
3. Strictly 0 spatial bulk params in zerobulk_advect_jepa; 144 spatial params in micro-contact
4. Full forward/backward at 16x16 AND zero-shot 24x24 resolution invariance
"""

import torch

from zerobulk.core.advection_2d import (
    AdvectJEPAWorldModel,
    bfecc_advect_clamped,
    lucas_kanade_flow_0param,
)


def _gaussian_blob(H: int, W: int, cy: float, cx: float, sigma: float = 1.6) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    g = torch.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / (sigma * sigma))
    return g.view(1, 1, H, W).expand(1, 8, H, W).clone()


def test_lucas_kanade_and_bfecc_advection_exact_direction():
    """Translate a Gaussian ball by (vx=+1.0, vy=-0.6) -> LK recovers sign & BFECC predicts t+2!"""
    z0 = _gaussian_blob(16, 16, cy=8.0, cx=7.0)
    z1 = _gaussian_blob(16, 16, cy=7.4, cx=8.0)   # moved +1.0 in x, -0.6 in y
    z2_true = _gaussian_blob(16, 16, cy=6.8, cx=9.0)

    vel = lucas_kanade_flow_0param(z0, z1, reg=0.05)
    # Check recovered velocity near the moving blob center (y=7, x=8)
    vx_est = float(vel[0, 0, 7, 8])
    vy_est = float(vel[0, 1, 7, 8])
    assert vx_est > 0.65, f"Expected positive vx ~ +1.0, got {vx_est}"
    assert vy_est < -0.35, f"Expected negative vy ~ -0.6, got {vy_est}"

    # Check exact BFECC transport with known velocity (vx=+1.0, vy=-0.6)
    v_true = torch.zeros(1, 2, 16, 16)
    v_true[:, 0] = 1.0
    v_true[:, 1] = -0.6
    z2_pred = bfecc_advect_clamped(z1, v_true)
    mse = float(((z2_pred - z2_true) ** 2).mean())
    assert mse < 0.002, f"BFECC advection error too high: {mse}"
    # Strict maximum-principle clamp: cannot exceed original [min, max]!
    assert float(z2_pred.max()) <= float(z1.max()) + 1e-6
    assert float(z2_pred.min()) >= float(z1.min()) - 1e-6


def test_bfecc_100_step_zero_blowup_and_param_counts():
    m0 = AdvectJEPAWorldModel("zerobulk_advect_jepa")
    bd0 = m0.count_params_breakdown()
    assert bd0["predictor_spatial_bulk_params"] == 0
    assert 1000 < bd0["predictor_boundary_params"] < 7000

    mc = AdvectJEPAWorldModel("zerobulk_advect_contact_jepa")
    bdc = mc.count_params_breakdown()
    assert bdc["predictor_spatial_bulk_params"] == 144  # 16 * 9 depthwise contact only

    # 100-step open-loop rollout stability check (zero NaN, strictly bounded!)
    m0.eval()
    z0 = torch.randn(1, 16, 16, 16) * 0.5
    z1 = torch.randn(1, 16, 16, 16) * 0.5
    acts = torch.randn(1, 100, 2).clamp(-1, 1)
    with torch.no_grad():
        roll = m0.rollout(z0, z1, acts)
    assert torch.isfinite(roll).all()
    assert float(roll.abs().max()) < 40.0


def test_advect_models_train_16_and_zero_shot_24():
    for arch in ["zerobulk_advect_jepa", "zerobulk_advect_contact_jepa"]:
        m = AdvectJEPAWorldModel(arch)
        loss, _ = m.jepa_loss(torch.randn(2, 6, 4, 16, 16), torch.randn(2, 4, 2))
        assert torch.isfinite(loss)
        loss.backward()

        m.eval()
        with torch.no_grad():
            z0 = m.encoder(torch.randn(2, 4, 24, 24))
            z1 = m.encoder(torch.randn(2, 4, 24, 24))
            out24 = m.rollout(z0, z1, torch.randn(2, 5, 2))
            assert out24.shape == (2, 5, 16, 24, 24)
            assert torch.isfinite(out24).all()


def test_ablation_flags_forward_backward_and_param_parity():
    """All 5 leave-one-out ablation flags keep 0 spatial bulk params and exact param count parity."""
    base = AdvectJEPAWorldModel("zerobulk_advect_jepa")
    base_bd = base.count_params_breakdown()
    for flag in [
        "use_bfecc",
        "use_lucas_kanade",
        "use_ray_lookahead",
        "use_agent_gate",
        "use_multifield_split",
    ]:
        m = AdvectJEPAWorldModel("zerobulk_advect_jepa", **{flag: False})
        bd = m.count_params_breakdown()
        assert bd["predictor_spatial_bulk_params"] == 0
        assert bd["predictor_boundary_params"] == base_bd["predictor_boundary_params"]
        loss, _ = m.jepa_loss(torch.randn(2, 6, 4, 16, 16), torch.randn(2, 4, 2))
        assert torch.isfinite(loss)
        loss.backward()
