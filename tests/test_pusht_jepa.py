"""Smoke & contract tests for the PushT Frozen-Backbone Visual JEPA benchmark."""

import torch

from zerobulk.core.advection_2d import (
    ZeroBulkRigidSE2JEPAPredictor,
    se2_rigid_body_project_0param,
)
from zerobulk.domains.pusht_env import (
    PushTJEPAWorldModel,
    PushTSpatialAutoencoder,
    generate_pusht_episodes,
    render_pusht_goal_image,
)


def test_se2_rigid_body_projection_exact_torque_and_zero_shear():
    """Tapping the bottom stem tip of a synthetic T-block rigidly rotates the top crossbar opposite!"""
    w = torch.zeros(1, 1, 16, 16)
    # Draw synthetic upright T-block centered near (x=8, y=7):
    # top crossbar at y=5, x=5..11; vertical stem at x=8, y=6..11
    w[0, 0, 5, 5:12] = 1.0
    w[0, 0, 6:12, 8] = 1.0

    # Tap ONLY the bottom tip of the stem (y=11, x=8) toward +x (right)!
    vel_tap = torch.zeros(1, 2, 16, 16)
    vel_tap[0, 0, 11, 8] = 2.0  # vx = +2.0 at bottom tip

    vel_rigid, omega = se2_rigid_body_project_0param(vel_tap, w)
    # Torque = (r x F)_z = -(y - y_cm) * vx < 0 (counter-clockwise in image coords)
    assert float(omega.item()) < -0.02, f"Expected negative omega, got {omega.item()}"
    # Bottom tip (y=11) moves right (vx > 0), top crossbar (y=5) swings OPPOSITE relative to cm!
    vx_bot = float(vel_rigid[0, 0, 11, 8])
    vx_top = float(vel_rigid[0, 0, 5, 8])
    assert vx_bot > vx_top + 0.15, f"Expected rigid rotation shear-free swing: bot={vx_bot}, top={vx_top}"
    # Verify exact divergence-free Killing field on interior (dvx/dx + dvy/dy == 0!)
    dvx_dx = vel_rigid[0, 0, 1:-1, 2:] - vel_rigid[0, 0, 1:-1, :-2]
    dvy_dy = vel_rigid[0, 1, 2:, 1:-1] - vel_rigid[0, 1, :-2, 1:-1]
    assert float((dvx_dx + dvy_dy).abs().max()) < 1e-5


def test_rigid_se2_predictor_zero_spatial_params_and_pristine_background():
    """ZeroBulkRigidSE2 keeps 0 spatial bulk params and NEVER smears an empty static background!"""
    z_bg = torch.randn(1, 16, 16, 16) * 0.5
    pred = ZeroBulkRigidSE2JEPAPredictor(latent_ch=16, action_dim=2, use_micro_contact_3x3=False, z_bg=z_bg)
    sp_p, bnd_p = pred.count_spatial_bulk_and_boundary_params()
    assert sp_p == 0
    assert 2000 < bnd_p < 7000

    # If z_t == z_prev == z_bg (pure static background, no foreground objects), z_next MUST == z_bg!
    pred.eval()
    with torch.no_grad():
        state = pred.init_state(z_bg, z_bg)
        z_next, _ = pred.step(state, torch.tensor([[1.0, -1.0]]))
    assert float((z_next - z_bg).abs().max()) < 1e-5


def test_pusht_data_and_goal_image_generation():
    data = generate_pusht_episodes(n_episodes=2, ep_len=12, seed=7)
    assert data["frames"].shape == (2, 12, 3, 64, 64)
    assert data["actions"].shape == (2, 12, 2)
    assert data["states"].shape == (2, 12, 6)
    assert data["coverages"].shape == (2, 12)
    gimg = render_pusht_goal_image(hide_agent=True)
    assert gimg.shape == (3, 64, 64)


def test_pusht_jepa_models_forward_backward_and_param_counts():
    ae = PushTSpatialAutoencoder(latent_ch=16)
    ae.eval()
    z_seq = torch.randn(2, 6, 16, 16, 16) * 0.5
    z_bg = torch.zeros(1, 16, 16, 16)
    ab = torch.randn(2, 4, 2).clamp(-1, 1)
    for arch in [
        "zerobulk_advect_jepa",
        "zerobulk_advect_damped_jepa",
        "zerobulk_advect_contact_jepa",
        "zerobulk_rigid_se2_jepa",
        "zerobulk_rigid_se2_contact_jepa",
        "conv_resnet_jepa",
        "lehami_jepa",
        "vit_jepa",
    ]:
        kw = {"z_bg": z_bg} if "rigid_se2" in arch else {}
        m = PushTJEPAWorldModel(arch, shared_ae=ae, **kw)
        bd = m.count_params_breakdown()
        if arch in ("zerobulk_advect_jepa", "zerobulk_advect_damped_jepa", "zerobulk_rigid_se2_jepa"):
            assert bd["predictor_spatial_bulk_params"] == 0
        elif arch in ("zerobulk_advect_contact_jepa", "zerobulk_rigid_se2_contact_jepa"):
            assert bd["predictor_spatial_bulk_params"] == 144
        loss = m.latent_rollout_loss(z_seq, ab, z_bg=z_bg)
        assert torch.isfinite(loss)
        loss.backward()
