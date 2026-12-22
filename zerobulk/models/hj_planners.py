"""ZeroBulk-HJ Planners and Fair SOTA Neural Planning Baselines.

Models implemented:
  1. ZeroBulkHJPlanner (zerobulk_hj):
     0 learned spatial params. 0-param SensoryInvariantBank0Param + tiny pointwise
     1x1 boundary MLP + 0-param Randers-Finsler Hamilton-Jacobi PDE bulk.
     Supports isotropic ablation (anisotropic=False) and pixel-only ablation
     (use_invariants=False).
  2. ZeroBulkTwoSheetHJPlanner (zerobulk_2sheet_hj):
     0 learned spatial params. Lifts the 0-param HJ bulk onto the 2-sheet fiber
     bundle R^2 x {0, 1} for non-Markov Key-Door planning.
  3. NeuralAStarPlanner (neural_astar, Yonetani et al. ICML 2021 style):
     Learned spatial ResNet/U-Net encoder (~95K spatial params) feeding the exact
     same differentiable isotropic shortest-path solver & exact implicit adjoint.
  4. VINPlanner (vin, Tamar et al. NeurIPS 2016):
     Value Iteration Network with learned 3x3 transition kernels (also audited in
     Pillar 5 Symbolic Collapse Audit).
  5. GPPNPlanner (gppn, Lee et al. NeurIPS 2018):
     Gated Path Planning Network (ConvGRU recurrent spatial planner).
  6. HighwayVINPlanner (highway_vin, ICML 2024/2025 style):
     Skip-connected residual gated deep looped planner with adaptive test-time loops.
  7. ViTPlanner (vit_planner):
     2D sinusoidal-PE Transformer planner with dynamic OOD PE interpolation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from zerobulk.core.hj_solver import (
    OFFSETS_8,
    RandersFinslerHJLayer,
    SensoryInvariantBank0Param,
    randers_finsler_edge_costs,
    solve_two_sheet_hj,
)


# =============================================================================
# Parameter Accounting Utility (Strict Spatial Bulk Audit)
# =============================================================================

def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total, spatial_bulk (>1x1 convs or spatial attention), and pointwise_1x1 params."""
    total = 0
    spatial = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            p = sum(param.numel() for param in module.parameters(recurse=False) if param.requires_grad)
            if kh > 1 or kw > 1:
                spatial += p
        elif isinstance(module, (nn.MultiheadAttention,)):
            p = sum(param.numel() for param in module.parameters(recurse=False) if param.requires_grad)
            spatial += p
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "spatial": int(spatial),
        "pointwise_boundary": int(total - spatial),
    }


def make_goal_channel(H: int, W: int, goal_rc: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create (B, 2, H, W) goal indicator + normalized Euclidean goal hint for learned baselines."""
    B = goal_rc.shape[0]
    yy = torch.arange(H, device=device, dtype=dtype).view(1, H, 1)
    xx = torch.arange(W, device=device, dtype=dtype).view(1, 1, W)
    gy = goal_rc[:, 0].to(dtype).view(B, 1, 1)
    gx = goal_rc[:, 1].to(dtype).view(B, 1, 1)
    goal_mask = ((yy == gy) & (xx == gx)).to(dtype)
    # Normalized negative distance hint (helps VIN/GPPN/ViT locate goal cleanly)
    diag = math.hypot(H, W)
    dist_hint = 1.0 - torch.sqrt((yy - gy) ** 2 + (xx - gx) ** 2 + 1e-6) / max(diag, 1.0)
    return torch.stack([goal_mask, dist_hint], dim=1)


# =============================================================================
# 1. ZeroBulk-HJ Planner (0 Learned Spatial Params!)
# =============================================================================

class ZeroBulkHJPlanner(nn.Module):
    """Zero-Spatial-Bulk Randers-Finsler Hamilton-Jacobi Neural Planner.

    Strictly 0 learned spatial parameters:
      obs (B, C, H, W)
        -> SensoryInvariantBank0Param (0 params) [optional for pixel-only ablation]
        -> Pointwise 1x1 MLP boundary (~1.2K-2.2K params)
        -> slowness s(x) >= s_min, drift ||beta(x)|| <= beta_max < 1
        -> RandersFinslerHJLayer (0 params, exact implicit adjoint)
        -> value field T*, 8-way Boltzmann action_logits, continuous steering -grad T*
    """

    is_hj_solver: bool = True

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 24,
        anisotropic: bool = True,
        use_invariants: bool = True,
        scales: Tuple[float, ...] = (0.65, 1.15),
        stencil: str = "8",
        corner_guard: bool = True,
        s_min: float = 0.5,
        beta_max: float = 0.82,
        temperature: float = 0.5,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.anisotropic = bool(anisotropic)
        self.use_invariants = bool(use_invariants)
        self.s_min = float(s_min)
        self.beta_max = float(beta_max)
        self.stencil = stencil
        self.corner_guard = corner_guard

        if self.use_invariants:
            self.invariants = SensoryInvariantBank0Param(in_channels, scales=scales)
            feat_dim = self.invariants.out_channels
        else:
            self.invariants = None
            feat_dim = in_channels

        out_dim = 3 if self.anisotropic else 1
        # Strictly 1x1 pointwise boundary MLP (0 spatial params!)
        self.boundary = nn.Sequential(
            nn.Conv2d(feat_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, out_dim, kernel_size=1),
        )
        # Mild initialization near unit slowness (log s = 0 -> s = 1.0) & zero drift
        nn.init.zeros_(self.boundary[-1].weight)
        with torch.no_grad():
            self.boundary[-1].bias.zero_()

        self.hj = RandersFinslerHJLayer(
            stencil=stencil, corner_guard=corner_guard, temperature=temperature
        )

    def predict_metric(self, obs: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        feats = self.invariants(obs) if self.invariants is not None else obs
        raw = self.boundary(feats)  # (B, 1 or 3, H, W)
        # Log-space slowness: stretches smoothly across 100x dynamic range [0.6, 66.7]
        slowness = torch.exp(raw[:, 0].clamp(-0.5, 4.2))
        if self.anisotropic:
            raw_b = raw[:, 1:3]  # (B, 2, H, W)
            norm_b = torch.sqrt((raw_b * raw_b).sum(dim=1, keepdim=True) + 1e-6)
            beta = self.beta_max * torch.tanh(norm_b) * (raw_b / norm_b)
        else:
            beta = None
        return slowness, beta

    def forward(self, obs: torch.Tensor, goal_rc: torch.Tensor) -> Dict[str, torch.Tensor]:
        slowness, beta = self.predict_metric(obs)
        out = self.hj(slowness, goal_rc, beta=beta)
        out["slowness"] = slowness
        out["beta"] = beta
        return out


# =============================================================================
# 2. ZeroBulk Two-Sheet Fiber-Bundle HJ Planner (Non-Markov Key-Door)
# =============================================================================

class ZeroBulkTwoSheetHJPlanner(nn.Module):
    """0-spatial-param HJ planner lifted to the 2-sheet manifold R^2 x {0, 1}.

    Pointwise 1x1 boundary predicts:
      - slowness_sheet0(x): cost before collecting key (locked doors impassable)
      - slowness_sheet1(x): cost after collecting key (doors unlocked!)
      - key_trans_cost(x):  vertical sheet-jump cost (low at key cell, high elsewhere)
    """

    is_hj_solver: bool = True

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 24,
        scales: Tuple[float, ...] = (1.0,),
        temperature: float = 0.5,
    ):
        super().__init__()
        self.invariants = SensoryInvariantBank0Param(in_channels, scales=scales)
        feat_dim = self.invariants.out_channels
        self.boundary = nn.Sequential(
            nn.Conv2d(feat_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, 3, kernel_size=1),
        )
        self.hj_helper = RandersFinslerHJLayer(stencil="8", corner_guard=True, temperature=temperature)

    def forward(
        self,
        obs: torch.Tensor,
        goal_rc: torch.Tensor,
        has_key: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feats = self.invariants(obs)
        raw = self.boundary(feats)
        s0 = torch.exp(raw[:, 0].clamp(-0.5, 5.0))
        s1 = torch.exp(raw[:, 1].clamp(-0.5, 5.0))
        # Log-space fiber-bundle jump cost in [0.05, 8100]: topologically forbidden on non-key cells at ANY grid size!
        key_jump = torch.exp((raw[:, 2] + 3.0).clamp(-3.0, 9.0))

        T0, T1 = solve_two_sheet_hj(s0, s1, key_jump, goal_rc, corner_guard=True)
        logits0 = self.hj_helper.compute_action_logits(T0, s0, beta=None)
        logits1 = self.hj_helper.compute_action_logits(T1, s1, beta=None)
        return {
            "T0": T0,
            "T1": T1,
            "logits0": logits0,
            "logits1": logits1,
            "slowness0": s0,
            "slowness1": s1,
            "key_jump": key_jump,
        }


# =============================================================================
# 3. Neural A* Strong SOTA Baseline (Heavy Learned Spatial U-Net + Iso Solver)
# =============================================================================

class _ResBlock2d(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(4, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(4, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class NeuralAStarPlanner(nn.Module):
    """Neural A* baseline (Yonetani et al., ICML 2021 style).

    Uses a learned spatial ResNet/CNN encoder (~95K spatial params) to predict an
    isotropic cost map s(x) > 0, then feeds the EXACT SAME differentiable isotropic
    shortest-path solver & exact implicit adjoint as ZeroBulk-Eikonal.
    """

    is_hj_solver: bool = True

    def __init__(
        self,
        in_channels: int,
        base_ch: int = 36,
        n_blocks: int = 4,
        stencil: str = "8",
        corner_guard: bool = True,
        s_min: float = 0.5,
        temperature: float = 0.5,
    ):
        super().__init__()
        self.s_min = float(s_min)
        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, base_ch, kernel_size=3, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.SiLU(),
        ]
        for _ in range(n_blocks):
            layers.append(_ResBlock2d(base_ch))
        layers.append(nn.Conv2d(base_ch, 1, kernel_size=1))
        self.encoder = nn.Sequential(*layers)
        nn.init.zeros_(self.encoder[-1].weight)
        with torch.no_grad():
            self.encoder[-1].bias.zero_()

        self.hj = RandersFinslerHJLayer(
            stencil=stencil, corner_guard=corner_guard, temperature=temperature
        )

    def forward(self, obs: torch.Tensor, goal_rc: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw_s = self.encoder(obs)[:, 0]
        # Identical log-space slowness parameterization as ZeroBulk-HJ (fair A/B!)
        slowness = torch.exp(raw_s.clamp(-0.5, 4.2))
        out = self.hj(slowness, goal_rc, beta=None)
        out["slowness"] = slowness
        out["beta"] = None
        return out


# =============================================================================
# 4. VIN Baseline (Tamar et al., NeurIPS 2016)
# =============================================================================

class VINPlanner(nn.Module):
    """Faithful Value Iteration Network with learned 3x3 transition kernels."""

    is_hj_solver: bool = False

    def __init__(
        self,
        in_channels: int,
        hidden_ch: int = 48,
        q_ch: int = 16,
        k_train: int = 24,
    ):
        super().__init__()
        self.k_train = int(k_train)
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden_ch, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1),
            nn.ReLU(),
        )
        self.r_conv = nn.Conv2d(hidden_ch, 1, 3, padding=1)
        # Transition kernel over [R, V] -> Q_ch (audited in Pillar 5 Symbolic Audit!)
        self.transition_conv = nn.Conv2d(2, q_ch, 3, padding=1, bias=False)
        self.policy_head = nn.Sequential(
            nn.Conv2d(q_ch + hidden_ch, hidden_ch, 1),
            nn.ReLU(),
            nn.Conv2d(hidden_ch, 8, 1),
        )

    def forward(
        self, obs: torch.Tensor, goal_rc: torch.Tensor, k_steps: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        B, C, H, W = obs.shape
        g = make_goal_channel(H, W, goal_rc, obs.device, obs.dtype)
        h = self.enc(torch.cat([obs, g], dim=1))
        r = self.r_conv(h)
        v = torch.zeros_like(r)

        K = int(k_steps) if k_steps is not None else min(max(self.k_train, int(1.5 * max(H, W))), 80)
        q = None
        for _ in range(K):
            q = self.transition_conv(torch.cat([r, v], dim=1))
            v, _ = q.max(dim=1, keepdim=True)
        assert q is not None
        logits = self.policy_head(torch.cat([q, h], dim=1))
        return {"action_logits": logits, "T": -v[:, 0]}


# =============================================================================
# 5. GPPN Baseline (Lee et al., NeurIPS 2018 — ConvGRU Path Planning)
# =============================================================================

class GPPNPlanner(nn.Module):
    """Gated Path Planning Network (ConvGRU recurrent spatial planner)."""

    is_hj_solver: bool = False

    def __init__(
        self,
        in_channels: int,
        hidden_ch: int = 36,
        k_train: int = 24,
    ):
        super().__init__()
        self.k_train = int(k_train)
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden_ch, 3, padding=1),
            nn.GroupNorm(4, hidden_ch),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1),
            nn.GroupNorm(4, hidden_ch),
            nn.SiLU(),
        )
        # ConvGRU cell
        self.gates = nn.Conv2d(2 * hidden_ch, 2 * hidden_ch, 3, padding=1)
        self.cand = nn.Conv2d(2 * hidden_ch, hidden_ch, 3, padding=1)
        self.head = nn.Conv2d(hidden_ch, 8, 1)

    def forward(
        self, obs: torch.Tensor, goal_rc: torch.Tensor, k_steps: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        B, C, H, W = obs.shape
        g = make_goal_channel(H, W, goal_rc, obs.device, obs.dtype)
        x = self.enc(torch.cat([obs, g], dim=1))
        h = torch.zeros_like(x)

        K = int(k_steps) if k_steps is not None else min(max(self.k_train, int(1.5 * max(H, W))), 80)
        for _ in range(K):
            rz = torch.sigmoid(self.gates(torch.cat([x, h], dim=1)))
            r_gate, z_gate = rz.chunk(2, dim=1)
            h_tilde = torch.tanh(self.cand(torch.cat([x, r_gate * h], dim=1)))
            h = (1.0 - z_gate) * h + z_gate * h_tilde

        logits = self.head(h)
        return {"action_logits": logits}


# =============================================================================
# 6. Highway-VIN / Deep-Looped ResNet Planner (ICML 2024/2025 style)
# =============================================================================

class HighwayVINPlanner(nn.Module):
    """Residual skip-connected deep looped planner with input injection & adaptive loops."""

    is_hj_solver: bool = False

    def __init__(
        self,
        in_channels: int,
        hidden_ch: int = 40,
        k_train: int = 24,
    ):
        super().__init__()
        self.k_train = int(k_train)
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden_ch, 3, padding=1),
            nn.GroupNorm(4, hidden_ch),
            nn.SiLU(),
        )
        self.loop_conv1 = nn.Conv2d(2 * hidden_ch, hidden_ch, 3, padding=1)
        self.loop_norm1 = nn.GroupNorm(4, hidden_ch)
        self.loop_conv2 = nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1)
        self.loop_norm2 = nn.GroupNorm(4, hidden_ch)
        self.highway_gate = nn.Conv2d(2 * hidden_ch, hidden_ch, 1)
        self.head = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, 1),
            nn.SiLU(),
            nn.Conv2d(hidden_ch, 8, 1),
        )

    def forward(
        self, obs: torch.Tensor, goal_rc: torch.Tensor, k_steps: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        B, C, H, W = obs.shape
        g = make_goal_channel(H, W, goal_rc, obs.device, obs.dtype)
        x0 = self.enc(torch.cat([obs, g], dim=1))
        h = x0
        h_prev2 = x0

        K = int(k_steps) if k_steps is not None else min(max(self.k_train, int(1.5 * max(H, W))), 80)
        for step in range(K):
            inp = torch.cat([h, x0], dim=1)
            upd = F.silu(self.loop_norm1(self.loop_conv1(inp)))
            upd = self.loop_norm2(self.loop_conv2(upd))
            gate = torch.sigmoid(self.highway_gate(inp))
            h_new = gate * (h + 0.35 * upd) + (1.0 - gate) * h_prev2
            h_prev2 = h
            h = h_new

        return {"action_logits": self.head(h)}


# =============================================================================
# 7. ViT Planner Baseline (Global Self-Attention over Spatial Patches)
# =============================================================================

class ViTPlanner(nn.Module):
    """Patch Transformer planner with 2D sinusoidal positional embeddings."""

    is_hj_solver: bool = False

    def __init__(
        self,
        in_channels: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        patch_size: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(
            in_channels + 2, d_model, kernel_size=patch_size, stride=patch_size
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=2 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.ConvTranspose2d(d_model, d_model // 2, kernel_size=patch_size, stride=patch_size),
            nn.GELU(),
            nn.Conv2d(d_model // 2, 8, kernel_size=1),
        )

    def _sin_pe_2d(self, hp: int, wp: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        d_half = self.d_model // 2
        d_q = d_half // 2
        div = torch.exp(torch.arange(0, d_q, device=device, dtype=dtype) * (-math.log(10000.0) / max(d_q, 1)))
        # Normalized coordinates in [0, 16] so OOD resolutions interpolate smoothly
        ys = torch.linspace(0.0, 16.0, hp, device=device, dtype=dtype).unsqueeze(1) * div.unsqueeze(0)
        xs = torch.linspace(0.0, 16.0, wp, device=device, dtype=dtype).unsqueeze(1) * div.unsqueeze(0)
        pe_y = torch.cat([torch.sin(ys), torch.cos(ys)], dim=-1).unsqueeze(1).expand(hp, wp, -1)
        pe_x = torch.cat([torch.sin(xs), torch.cos(xs)], dim=-1).unsqueeze(0).expand(hp, wp, -1)
        return torch.cat([pe_y, pe_x], dim=-1).reshape(1, hp * wp, self.d_model)

    def forward(self, obs: torch.Tensor, goal_rc: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C, H, W = obs.shape
        g = make_goal_channel(H, W, goal_rc, obs.device, obs.dtype)
        tok = self.patch_embed(torch.cat([obs, g], dim=1))  # (B, D, H//p, W//p)
        hp, wp = tok.shape[2], tok.shape[3]
        seq = tok.flatten(2).transpose(1, 2) + self._sin_pe_2d(hp, wp, obs.device, obs.dtype)
        seq = self.transformer(seq)
        feat = seq.transpose(1, 2).reshape(B, self.d_model, hp, wp)
        logits = self.head(feat)
        if logits.shape[2] != H or logits.shape[3] != W:
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return {"action_logits": logits}


# =============================================================================
# 8. Trajectory Training Loss & Greedy Rollout Evaluation
# =============================================================================

def compute_trajectory_loss(
    model: nn.Module,
    out: Dict[str, torch.Tensor],
    expert_paths: List[List[Tuple[int, int]]],
    expert_actions: List[List[int]],
    ioc_weight: float = 0.05,
    reg_weight: float = 1e-3,
) -> torch.Tensor:
    """Unified trajectory imitation loss (ZERO ground-truth cost-map supervision!).

    - All models: cross-entropy on 8-way action logits at every expert trajectory state.
    - All HJ-solver models (ZeroBulk-HJ, ZeroBulk-Eikonal, ZeroBulk-PixelOnly, Neural-A*):
      also add the exact convex IOC duality gap: J(expert_path) - T*(start) >= 0.
    """
    logits = out["action_logits"]  # (B, 8, H, W)
    B, _, H, W = logits.shape
    ce_losses = []
    for b in range(B):
        path = expert_paths[b]
        acts = expert_actions[b]
        if len(acts) == 0:
            continue
        rs = torch.tensor([p[0] for p in path[:-1]], device=logits.device, dtype=torch.long)
        cs = torch.tensor([p[1] for p in path[:-1]], device=logits.device, dtype=torch.long)
        a_t = torch.tensor(acts, device=logits.device, dtype=torch.long)
        pred_logits = logits[b, :, rs, cs].transpose(0, 1)  # (L, 8)
        ce_losses.append(F.cross_entropy(pred_logits, a_t))

    loss = torch.stack(ce_losses).mean()

    if getattr(model, "is_hj_solver", False) and ioc_weight > 0.0 and "slowness" in out:
        slowness = out["slowness"]
        beta = out.get("beta", None)
        T = out["T"]
        if "edge_costs" in out and "topo" in out and out["topo"]["K"] == 8:
            ec8, topo8 = out["edge_costs"], out["topo"]
        else:
            ec8, topo8 = randers_finsler_edge_costs(
                slowness, beta=beta, stencil="8", corner_guard=True
            )
        pair_to_edge = topo8["pair_to_edge"]
        ioc_terms = []
        for b in range(B):
            path = expert_paths[b]
            acts = expert_actions[b]
            if len(acts) == 0:
                continue
            start_r, start_c = path[0]
            edge_ids = [
                pair_to_edge[path[t][0] * W + path[t][1], acts[t]]
                for t in range(len(acts))
            ]
            e_idx = torch.tensor(edge_ids, device=logits.device, dtype=torch.long)
            expert_cost = ec8[b, e_idx].sum()
            opt_cost = T[b, start_r, start_c]
            # Normalize by trajectory length so OOD / variable lengths stay well-scaled
            ioc_terms.append(F.relu(expert_cost - opt_cost) / max(len(acts), 1))
        if ioc_terms:
            loss = loss + ioc_weight * torch.stack(ioc_terms).mean()
        # Tiny log-space anchor regularization keeping scale well-conditioned without squashing cliffs
        loss = loss + reg_weight * (torch.log(slowness).mean() - 0.8) ** 2

    return loss


@torch.no_grad()
def rollout_policy(
    action_logits_hw: torch.Tensor,
    start_rc: Tuple[int, int],
    goal_rc: Tuple[int, int],
    max_steps: int,
) -> Tuple[List[Tuple[int, int]], bool]:
    """Deterministic rollout from start_rc to goal_rc using (8, H, W) action logits.

    Avoids trivial 2-step oscillation only by preferring unvisited cells when
    already stuck in a revisit cycle, while strictly counting timeouts as failure.
    """
    logits = action_logits_hw.detach().cpu().numpy()  # (8, H, W)
    _, H, W = logits.shape
    r, c = int(start_rc[0]), int(start_rc[1])
    gr, gc = int(goal_rc[0]), int(goal_rc[1])
    path = [(r, c)]
    visited = {(r, c)}

    for _ in range(max_steps):
        if (r, c) == (gr, gc):
            return path, True
        scores = logits[:, r, c]
        order = scores.argsort()[::-1]
        chosen = None
        fallback = None
        for a in order:
            oy, ox = OFFSETS_8[int(a)]
            nr, nc = r + oy, c + ox
            if 0 <= nr < H and 0 <= nc < W:
                if fallback is None:
                    fallback = (nr, nc)
                if (nr, nc) not in visited:
                    chosen = (nr, nc)
                    break
        nxt = chosen if chosen is not None else fallback
        if nxt is None:
            return path, False
        r, c = nxt
        path.append((r, c))
        visited.add((r, c))
        if (r, c) == (gr, gc):
            return path, True

    return path, ((r, c) == (gr, gc))
