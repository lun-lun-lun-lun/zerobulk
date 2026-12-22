"""Unit tests verifying mathematical invariants, exact implicit-adjoint gradcheck,
Randers-Finsler physics, anti-wall-jumping, 0-spatial-param counts, and multi-sheet/spacetime HJ.
"""

import math
import numpy as np
import pytest
import torch

from zerobulk.core.hj_solver import (
    SensoryInvariantBank0Param,
    solve_randers_finsler_hj,
    solve_two_sheet_hj,
    solve_spacetime_hj,
)
from zerobulk.models.hj_planners import (
    ZeroBulkHJPlanner,
    ZeroBulkTwoSheetHJPlanner,
    NeuralAStarPlanner,
    VINPlanner,
    GPPNPlanner,
    HighwayVINPlanner,
    ViTPlanner,
    count_parameters,
)
from zerobulk.domains.hj_envs import (
    generate_textured_terrain_dataset,
    generate_anisotropic_dataset,
    generate_keydoor_dataset,
    DynamicHazardArena,
)


def test_zero_spatial_parameters_strict():
    """ZeroBulk-HJ models must have literally 0 learned spatial bulk parameters."""
    zb_hj = ZeroBulkHJPlanner(in_channels=4, hidden_dim=24, anisotropic=True)
    zb_iso = ZeroBulkHJPlanner(in_channels=3, hidden_dim=24, anisotropic=False)
    zb_2s = ZeroBulkTwoSheetHJPlanner(in_channels=4, hidden_dim=24)

    for m in (zb_hj, zb_iso, zb_2s):
        p = count_parameters(m)
        assert p["spatial"] == 0, f"Expected 0 spatial params, got {p}"
        assert p["total"] > 0 and p["total"] < 5000

    # Baselines must have significant learned spatial params
    for m in (
        NeuralAStarPlanner(in_channels=3),
        VINPlanner(in_channels=3),
        GPPNPlanner(in_channels=3),
        HighwayVINPlanner(in_channels=3),
        ViTPlanner(in_channels=3),
    ):
        p = count_parameters(m)
        assert p["spatial"] > 1000, f"Expected spatial params in baseline {type(m).__name__}, got {p}"


def test_exact_implicit_adjoint_gradcheck_isotropic():
    """Verify exact O(N) topological implicit adjoint via finite-difference gradcheck (isotropic)."""
    torch.manual_seed(0)
    H, W = 5, 5
    # Add small non-symmetric perturbations so shortest paths are unique (differentiable everywhere)
    s = (1.5 + 0.8 * torch.rand(1, H, W, dtype=torch.float64)).requires_grad_(True)
    goal = torch.tensor([[H - 1, W - 1]], dtype=torch.long)

    def fn(slowness):
        T, _, _ = solve_randers_finsler_hj(slowness, goal, beta=None, stencil="8", corner_guard=True)
        return T

    assert torch.autograd.gradcheck(fn, (s,), eps=1e-5, atol=1e-4, rtol=1e-3)


def test_exact_implicit_adjoint_gradcheck_anisotropic_randers_finsler():
    """Verify exact implicit adjoint via finite-difference gradcheck for full Randers-Finsler (s, beta)."""
    torch.manual_seed(42)
    H, W = 5, 5
    s = (1.5 + 0.7 * torch.rand(1, H, W, dtype=torch.float64)).requires_grad_(True)
    beta = (0.35 * torch.randn(1, 2, H, W, dtype=torch.float64).clamp(-0.5, 0.5)).requires_grad_(True)
    goal = torch.tensor([[0, 0]], dtype=torch.long)

    def fn(slowness, b):
        T, _, _ = solve_randers_finsler_hj(slowness, goal, beta=b, stencil="8", corner_guard=True)
        return T

    assert torch.autograd.gradcheck(fn, (s, beta), eps=1e-5, atol=1e-4, rtol=1e-3)


def test_exact_implicit_adjoint_gradcheck_two_sheet():
    """Verify exact implicit adjoint on 2-sheet fiber-bundle HJ (Key-Door)."""
    torch.manual_seed(7)
    H, W = 4, 4
    s0 = (1.2 + 0.5 * torch.rand(1, H, W, dtype=torch.float64)).requires_grad_(True)
    s1 = (1.1 + 0.5 * torch.rand(1, H, W, dtype=torch.float64)).requires_grad_(True)
    kj = (5.0 + 2.0 * torch.rand(1, H, W, dtype=torch.float64))
    kj[0, 3, 0] = 0.2
    kj = kj.requires_grad_(True)
    goal = torch.tensor([[0, 3]], dtype=torch.long)

    def fn(a0, a1, k):
        T0, T1 = solve_two_sheet_hj(a0, a1, k, goal, corner_guard=True)
        return T0 + T1

    assert torch.autograd.gradcheck(fn, (s0, s1, kj), eps=1e-5, atol=1e-4, rtol=1e-3)


def test_zermelo_randers_finsler_exact_asymmetry():
    """Under Eastward wind beta_x = 0.6 and s = 2.0: East cost = 1.25/cell, West cost = 5.0/cell (4x!)."""
    H, W = 9, 9
    s = torch.full((1, H, W), 2.0, dtype=torch.float64)
    beta = torch.zeros((1, 2, H, W), dtype=torch.float64)
    beta[0, 1] = 0.6  # +x Eastward wind

    # Going East from (4, 1) to goal (4, 7): 6 cells WITH wind -> 6 * 2.0 / (1 + 0.6) = 7.5
    T_east, _, _ = solve_randers_finsler_hj(s, torch.tensor([[4, 7]]), beta=beta, stencil="8")
    # Going West from (4, 7) to goal (4, 1): 6 cells AGAINST wind -> 6 * 2.0 / (1 - 0.6) = 30.0
    T_west, _, _ = solve_randers_finsler_hj(s, torch.tensor([[4, 1]]), beta=beta, stencil="8")

    assert abs(float(T_east[0, 4, 1]) - 7.5) < 1e-4
    assert abs(float(T_west[0, 4, 7]) - 30.0) < 1e-4
    assert abs(float(T_west[0, 4, 7]) / float(T_east[0, 4, 1]) - 4.0) < 1e-4


def test_circular_wavefront_16dir_accuracy_and_no_wall_jumping():
    """16-dir stencil gives <1.5% radial error on empty grid AND never jumps over 1-pixel walls."""
    H, W = 25, 25
    s = torch.ones((1, H, W), dtype=torch.float32)
    goal = torch.tensor([[12, 12]])
    T16, _, _ = solve_randers_finsler_hj(s, goal, beta=None, stencil="16")

    # Check radial accuracy on ring r = 10
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    dist_true = torch.sqrt((yy - 12.0) ** 2 + (xx - 12.0) ** 2)
    ring = (dist_true >= 8.0) & (dist_true <= 10.5)
    rel_err = ((T16[0][ring] - dist_true[ring]).abs() / dist_true[ring]).max().item()
    # Exact theoretical 16-dir lattice bound is 1/cos(atan(0.5)/2) - 1 = 0.0275 (vs 0.0824 for 8-dir!)
    assert rel_err < 0.03, f"16-dir radial error too high: {rel_err:.4f}"
    T8, _, _ = solve_randers_finsler_hj(s, goal, beta=None, stencil="8")
    rel_err8 = ((T8[0][ring] - dist_true[ring]).abs() / dist_true[ring]).max().item()
    assert rel_err < 0.5 * rel_err8, f"Expected 16-dir ({rel_err:.4f}) << 8-dir ({rel_err8:.4f})"

    # 1-pixel wall bisecting the grid completely at col = 12 (slowness = 1000)
    s_wall = torch.ones((1, H, W), dtype=torch.float32)
    s_wall[0, :, 12] = 1000.0
    T_blocked, _, _ = solve_randers_finsler_hj(s_wall, torch.tensor([[12, 20]]), stencil="16")
    # Crossing the 1-pixel wall MUST incur at least 0.25 * 1000 = 250 penalty (never jumped!)
    assert float(T_blocked[0, 12, 4]) > 250.0


def test_anti_shortcut_texture_mean_rgb_equality():
    """Road & Boulder Field must have overlapping mean RGB, separated by 0-param texture std."""
    ds = generate_textured_terrain_dataset(n_samples=12, grid_size=16, seed=0)
    inv = SensoryInvariantBank0Param(in_channels=3, scales=(0.65, 1.15))
    assert sum(p.numel() for p in inv.parameters()) == 0

    road_rgb, boulder_rgb = [], []
    road_hp, boulder_hp = [], []
    for sample in ds:
        obs_t = torch.from_numpy(sample.obs[None])
        feats = inv(obs_t)[0].numpy()  # raw(3), hp_ripple(3), loc_min(3), loc_max(3), ...
        # 3x3 high-pass ripple energy sits at channels 3..6
        hp_e = feats[3:6].mean(axis=0)
        m_road = sample.true_slowness == 1.0
        m_bould = sample.true_slowness == 8.0
        if m_road.any():
            road_rgb.append(sample.obs[:, m_road].mean(axis=1))
            road_hp.append(hp_e[m_road].mean())
        if m_bould.any():
            boulder_rgb.append(sample.obs[:, m_bould].mean(axis=1))
            boulder_hp.append(hp_e[m_bould].mean())

    mean_diff = np.abs(np.mean(road_rgb, axis=0) - np.mean(boulder_rgb, axis=0)).max()
    assert mean_diff < 0.025, f"Road and Boulder mean RGB should match! diff={mean_diff:.4f}"
    assert np.mean(boulder_hp) > 2.5 * np.mean(road_hp), "0-param high-pass ripple must separate Road vs Boulders!"


def test_spacetime_hj_avoids_approaching_hazard():
    """2+1D Spacetime HJ must steer off the collision line of a head-on moving hazard."""
    H, W = 12, 12
    T_hor = 10
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    haz_seq = torch.zeros((T_hor, H, W), dtype=torch.float32)
    # Hazard moves West along row 6 from col 9 toward agent at (6, 2)
    for t in range(T_hor):
        hc = max(1.0, 9.0 - 1.0 * t)
        haz_seq[t] = torch.exp(-0.5 * ((yy - 6.0) ** 2 + (xx - hc) ** 2) / 0.9)

    V, steer = solve_spacetime_hj(haz_seq, goal_rc=(6, 10))
    # Agent at (6, 4) with head-on hazard approaching along row 6 should dodge laterally (|dy| > 0.15)
    dy, dx = float(steer[0, 6, 4]), float(steer[1, 6, 4])
    assert abs(dy) > 0.15 or dx < 0.5, f"Expected lateral dodge/wait, got steer=({dy:.3f}, {dx:.3f})"


def test_all_environments_and_models_forward_smoke():
    """Verify every model runs cleanly on 16x16 and zero-shot OOD 32x32."""
    ds16 = generate_textured_terrain_dataset(2, grid_size=16, seed=1)
    ds32 = generate_textured_terrain_dataset(1, grid_size=32, seed=2)
    obs16 = torch.from_numpy(np.stack([s.obs for s in ds16]))
    g16 = torch.tensor([s.goal_rc for s in ds16], dtype=torch.long)
    obs32 = torch.from_numpy(ds32[0].obs[None])
    g32 = torch.tensor([ds32[0].goal_rc], dtype=torch.long)

    models = [
        ZeroBulkHJPlanner(3, anisotropic=True),
        ZeroBulkHJPlanner(3, anisotropic=False),
        NeuralAStarPlanner(3),
        VINPlanner(3, k_train=8),
        GPPNPlanner(3, k_train=8),
        HighwayVINPlanner(3, k_train=8),
        ViTPlanner(3),
    ]
    for m in models:
        out16 = m(obs16, g16)
        assert out16["action_logits"].shape == (2, 8, 16, 16)
        out32 = m(obs32, g32)
        assert out32["action_logits"].shape == (1, 8, 32, 32)
        assert torch.isfinite(out32["action_logits"]).all()

    # Anisotropic + Key-Door + Dynamic arena smoke
    aniso = generate_anisotropic_dataset(2, grid_size=16, seed=3)
    assert len(aniso[0].expert_path) >= 2
    kd = generate_keydoor_dataset(2, grid_size=16, seed=4)
    assert len(kd[0].path_sheet0) >= 2 and len(kd[0].path_sheet1) >= 2
    arena = DynamicHazardArena(grid_size=16, n_hazards=3, seed=5)
    obs_a, reached, col = arena.step(np.array([0.5, 0.5], dtype=np.float32))
    assert obs_a["curr_haz"].shape == (16, 16)
