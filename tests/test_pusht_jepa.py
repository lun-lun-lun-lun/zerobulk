"""Smoke & contract tests for the PushT Frozen-Backbone Visual JEPA benchmark."""

import torch

from zerobulk.domains.pusht_env import (
    PushTJEPAWorldModel,
    PushTSpatialAutoencoder,
    generate_pusht_episodes,
    render_pusht_goal_image,
)


def test_pusht_data_and_goal_image_generation():
    data = generate_pusht_episodes(n_episodes=2, ep_len=12, seed=7)
    assert data["frames"].shape == (2, 12, 3, 64, 64)
    assert data["actions"].shape == (2, 12, 2)
    assert data["states"].shape == (2, 12, 6)
    assert data["coverages"].shape == (2, 12)
    gimg = render_pusht_goal_image()
    assert gimg.shape == (3, 64, 64)


def test_pusht_jepa_models_forward_backward_and_param_counts():
    ae = PushTSpatialAutoencoder(latent_ch=16)
    ae.eval()
    z_seq = torch.randn(2, 6, 16, 16, 16) * 0.5
    ab = torch.randn(2, 4, 2).clamp(-1, 1)
    for arch in [
        "zerobulk_advect_jepa",
        "zerobulk_advect_damped_jepa",
        "zerobulk_advect_contact_jepa",
        "conv_resnet_jepa",
        "lehami_jepa",
        "vit_jepa",
    ]:
        m = PushTJEPAWorldModel(arch, shared_ae=ae)
        bd = m.count_params_breakdown()
        if arch in ("zerobulk_advect_jepa", "zerobulk_advect_damped_jepa"):
            assert bd["predictor_spatial_bulk_params"] == 0
            assert m.predictor.use_multifield_split is False
        elif arch == "zerobulk_advect_contact_jepa":
            assert bd["predictor_spatial_bulk_params"] == 144
        loss = m.latent_rollout_loss(z_seq, ab)
        assert torch.isfinite(loss)
        loss.backward()
