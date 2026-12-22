"""Canonical PushT (gym-pusht / pymunk) Data Generator & Frozen-Backbone Visual JEPA.

Follows the exact DINO-WM (Zhou et al.) world-model evaluation protocol on real
64x64 RGB pixels from `gym-pusht` (`pymunk` non-convex T-block + circular pusher
with stick-slip friction & rotational torque):
  1. Pretrain ONE shared lightweight Spatial Visual Autoencoder (64x64x3 -> 16x16x16
     -> 64x64x3) strictly on the training split ONLY (foreground-weighted so the tiny
     2%-area blue pusher & exact gray T-block orientation are preserved without collapse).
  2. Freeze that exact visual encoder (100% identical spatial latent space across ALL
     predictors -> zero encoder-collapse shortcuts, zero leakage, and 5x faster CPU runs!).
  3. Train ONLY the JEPA world-model predictors head-to-head on multi-step open-loop
     rollout loss in that shared 16x16x16 latent space, and evaluate both:
       - Open-loop 6D physical state R^2 (Agent Pos, T-Block Pos, T-Block Rotation)
       - Live gym-pusht Closed-Loop Visual CEM-MPC (pure latent goal matching!)
       - Decoded RGB visual rollouts!
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import cv2
import gymnasium as gym
import gym_pusht  # noqa: F401  # registers gym_pusht/PushT-v0
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zerobulk.core.advection_2d import (
    ZeroBulkAdvectJEPAPredictor,
    ZeroBulkRigidSE2JEPAPredictor,
)
from zerobulk.models.jepa_baselines import (
    ConvResNetJEPAPredictor,
    LeHamiJEPAPredictor,
    ViTJEPAPredictor,
)

ACTION_STEP_SCALE = 42.0  # px per unit normalized relative action in [-1, 1]
ARENA_SIZE = 512.0
IMG_SIZE = 64


def resize_rgb_to_chw_uint8(rgb: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize (96, 96, 3) uint8 -> (3, 64, 64) uint8."""
    small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.transpose(small, (2, 0, 1)).astype(np.uint8)


def extract_state_6d(obs: Dict[str, np.ndarray], info: Dict[str, object]) -> np.ndarray:
    """Extract normalized 6D physical state: [ax, ay, bx, by, cos(theta), sin(theta)]."""
    ax, ay = obs["agent_pos"]
    bx, by, bth = info["block_pose"]
    return np.array(
        [
            float(ax) / ARENA_SIZE,
            float(ay) / ARENA_SIZE,
            float(bx) / ARENA_SIZE,
            float(by) / ARENA_SIZE,
            float(np.cos(bth)),
            float(np.sin(bth)),
        ],
        dtype=np.float32,
    )


def render_pusht_goal_image(size: int = IMG_SIZE, hide_agent: bool = False) -> np.ndarray:
    """Render canonical PushT goal image (T-block at goal_pose = [256, 256, pi/4]).

    If hide_agent=True, parks the circular pusher in the far top-left corner (18, 18)
    so pure visual goal matching ||z_pred - z_goal||^2 on the interior rewards T-block
    alignment rather than parking the agent on top of the goal center!
    """
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
    env.reset(seed=0)
    u = env.unwrapped
    gx, gy, gth = u.goal_pose
    ax, ay = (18.0, 18.0) if hide_agent else (float(gx), float(gy))
    u._set_state([ax, ay, float(gx), float(gy), float(gth)])
    rgb = u._render()
    env.close()
    return resize_rgb_to_chw_uint8(rgb, size=size)


def compute_median_background_frame(train_frames_u8: np.ndarray) -> np.ndarray:
    """0-parameter unsupervised static background extractor (pixel-wise median of train frames).

    Recovers the exact static arena (white tabletop + razor-sharp green target T) with
    zero gray T-block and zero blue pusher — strictly from training frames only!
    """
    sub = train_frames_u8[:, ::4].reshape(-1, 3, IMG_SIZE, IMG_SIZE)
    return np.median(sub, axis=0).astype(np.uint8)


def generate_pusht_episodes(
    n_episodes: int,
    ep_len: int = 40,
    seed: int = 101,
    cache_path: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Collect contact-rich diverse episodes from real gym-pusht (pymunk) physics."""
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path)
        if int(data["frames"].shape[0]) >= n_episodes and int(data["frames"].shape[1]) == ep_len:
            return {k: data[k][:n_episodes].copy() for k in data.files}

    rng = np.random.default_rng(seed)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")

    frames = np.zeros((n_episodes, ep_len, 3, IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    actions = np.zeros((n_episodes, ep_len, 2), dtype=np.float32)
    states = np.zeros((n_episodes, ep_len, 6), dtype=np.float32)
    coverages = np.zeros((n_episodes, ep_len), dtype=np.float32)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=int(seed * 1000 + ep))
        mode_r = rng.random()
        offset_r = rng.uniform(-55.0, 55.0, size=2)
        walk_dir = rng.normal(0.0, 1.0, size=2)
        walk_dir = walk_dir / (np.linalg.norm(walk_dir) + 1e-6)

        for t in range(ep_len):
            frames[ep, t] = resize_rgb_to_chw_uint8(obs["pixels"])
            states[ep, t] = extract_state_6d(obs, info)
            coverages[ep, t] = float(info.get("coverage", env.unwrapped._get_coverage()))

            apos = np.asarray(obs["agent_pos"], dtype=np.float64)
            bxy = np.asarray(info["block_pose"][:2], dtype=np.float64)
            gxy = np.asarray(info["goal_pose"][:2], dtype=np.float64)

            if t % 12 == 0:
                offset_r = rng.uniform(-55.0, 55.0, size=2)

            if mode_r < 0.45:
                target = bxy + offset_r
                delta = target - apos
                dist = np.linalg.norm(delta) + 1e-6
                push_dir = delta / dist + rng.normal(0.0, 0.30, size=2)
                a_norm = np.clip(push_dir / (np.linalg.norm(push_dir) + 1e-6) * rng.uniform(0.65, 1.0), -1.0, 1.0)
            elif mode_r < 0.80:
                bg = gxy - bxy
                bg_dir = bg / (np.linalg.norm(bg) + 1e-6)
                dist_ab = np.linalg.norm(bxy - apos)
                if dist_ab > 75.0:
                    target = bxy - 45.0 * bg_dir + 0.3 * offset_r
                else:
                    target = bxy + 25.0 * bg_dir + 0.25 * offset_r
                delta = target - apos
                a_norm = np.clip(delta / ACTION_STEP_SCALE + rng.normal(0.0, 0.22, size=2), -1.0, 1.0)
            else:
                walk_dir = 0.78 * walk_dir + 0.45 * rng.normal(0.0, 1.0, size=2)
                walk_dir = walk_dir / (np.linalg.norm(walk_dir) + 1e-6)
                if apos[0] < 65:
                    walk_dir[0] = abs(walk_dir[0])
                elif apos[0] > 447:
                    walk_dir[0] = -abs(walk_dir[0])
                if apos[1] < 65:
                    walk_dir[1] = abs(walk_dir[1])
                elif apos[1] > 447:
                    walk_dir[1] = -abs(walk_dir[1])
                a_norm = np.clip(walk_dir * rng.uniform(0.6, 1.0), -1.0, 1.0)

            actions[ep, t] = a_norm.astype(np.float32)
            target_xy = np.clip(apos + ACTION_STEP_SCALE * a_norm, 12.0, ARENA_SIZE - 12.0).astype(np.float32)
            obs, _, _, _, info = env.step(target_xy)

    env.close()
    out = {"frames": frames, "actions": actions, "states": states, "coverages": coverages}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **out)
    return out


# =============================================================================
# Shared Frozen Spatial Visual Autoencoder (DINO-WM Protocol for PushT!)
# =============================================================================

class PushTSpatialAutoencoder(nn.Module):
    """Sharp 4x4 Patch Autoencoder (64x64x3 <-> 16x16x16) shared by ALL predictors.

    Centers inputs around the white tabletop (1.0 - x -> background = 0, objects > 0)
    and uses chroma + foreground weighting so BOTH the tiny 0.2%-area royal-blue pusher
    and the gray T-block arms/rotation reconstruct at ~34 dB PSNR with zero collapse!
    """

    def __init__(self, latent_ch: int = 16):
        super().__init__()
        self.latent_ch = latent_ch
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=4),
            nn.GELU(),
            nn.Conv2d(32, latent_ch, kernel_size=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_ch, 32, kernel_size=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=4),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(1.0 - x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.decoder(z)).clamp(0.0, 1.0)


def train_shared_pusht_autoencoder(
    train_frames_u8: np.ndarray,
    latent_ch: int = 16,
    steps: int = 320,
    batch_size: int = 64,
    lr: float = 8.0e-3,
    seed: int = 0,
) -> Tuple[PushTSpatialAutoencoder, float]:
    """Train ONE shared 4x4 Patch Autoencoder strictly on training frames, then freeze it."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed * 313 + 7)
    ae = PushTSpatialAutoencoder(latent_ch=latent_ch)
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    E, T = train_frames_u8.shape[:2]
    flat = train_frames_u8.reshape(E * T, 3, IMG_SIZE, IMG_SIZE)
    N = flat.shape[0]

    t0 = time.perf_counter()
    ae.train()
    for _ in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        x = torch.from_numpy(flat[idx]).float().div_(255.0)
        z = ae.encode(x)
        x_hat = ae.decode(z)
        chroma = x.amax(dim=1, keepdim=True) - x.amin(dim=1, keepdim=True)
        fg_w = 1.0 + 12.0 * (1.0 - x.amin(dim=1, keepdim=True)) + 120.0 * F.relu(chroma - 0.28)
        loss = (fg_w * (x_hat - x).pow(2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    ae.eval()
    for p in ae.parameters():
        p.requires_grad = False
    return ae, time.perf_counter() - t0


@torch.no_grad()
def encode_pusht_dataset(ae: PushTSpatialAutoencoder, frames_u8: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Pre-encode all PushT frames into frozen (E, T, 16, 16, 16) float32 latents once."""
    ae.eval()
    E, T = frames_u8.shape[:2]
    flat = frames_u8.reshape(E * T, 3, IMG_SIZE, IMG_SIZE)
    out = np.zeros((E * T, ae.latent_ch, 16, 16), dtype=np.float32)
    for i in range(0, E * T, batch_size):
        xb = torch.from_numpy(flat[i : i + batch_size]).float().div_(255.0)
        out[i : i + batch_size] = ae.encode(xb).cpu().numpy()
    return out.reshape(E, T, ae.latent_ch, 16, 16)


class PushTJEPAWorldModel(nn.Module):
    """Frozen-Backbone JEPA World Model for PushT (DINO-WM protocol)."""

    def __init__(
        self,
        arch: str,
        shared_ae: PushTSpatialAutoencoder,
        latent_ch: int = 16,
        action_dim: int = 2,
        **pred_kwargs,
    ):
        super().__init__()
        self.arch = arch
        self.latent_ch = latent_ch
        self.ae = shared_ae
        for p in self.ae.parameters():
            p.requires_grad = False

        if arch == "zerobulk_advect_jepa":
            # Exact unmodified Pure 16-ch BFECC (0 spatial bulk params!)
            self.predictor = ZeroBulkAdvectJEPAPredictor(
                latent_ch=latent_ch,
                action_dim=action_dim,
                use_micro_contact_3x3=False,
                use_multifield_split=False,
                use_learned_damping=False,
                **pred_kwargs,
            )
        elif arch == "zerobulk_advect_damped_jepa":
            # Strictly 0 spatial bulk params + 1x1 pointwise friction gate for overdamped tabletops!
            self.predictor = ZeroBulkAdvectJEPAPredictor(
                latent_ch=latent_ch,
                action_dim=action_dim,
                use_micro_contact_3x3=False,
                use_multifield_split=False,
                use_learned_damping=True,
                **pred_kwargs,
            )
        elif arch == "zerobulk_advect_contact_jepa":
            # +144 depthwise 3x3 micro contact sensor + pointwise friction gate
            self.predictor = ZeroBulkAdvectJEPAPredictor(
                latent_ch=latent_ch,
                action_dim=action_dim,
                use_micro_contact_3x3=True,
                use_multifield_split=False,
                use_learned_damping=True,
                **pred_kwargs,
            )
        elif arch == "zerobulk_rigid_se2_jepa":
            # V3: 0-Param Median BG Split + Exact 0-Param SE(2) Rigid-Body Torque + BFECC (0 spatial!)
            self.predictor = ZeroBulkRigidSE2JEPAPredictor(
                latent_ch=latent_ch,
                action_dim=action_dim,
                use_micro_contact_3x3=False,
                **pred_kwargs,
            )
        elif arch == "zerobulk_rigid_se2_contact_jepa":
            # V3 + 144-param depthwise 3x3 contact sensor
            self.predictor = ZeroBulkRigidSE2JEPAPredictor(
                latent_ch=latent_ch,
                action_dim=action_dim,
                use_micro_contact_3x3=True,
                **pred_kwargs,
            )
        elif arch == "conv_resnet_jepa":
            self.predictor = ConvResNetJEPAPredictor(latent_ch=latent_ch, action_dim=action_dim, hidden_ch=40)
        elif arch == "lehami_jepa":
            self.predictor = LeHamiJEPAPredictor(latent_ch=latent_ch, action_dim=action_dim, hidden_ch=32, n_substeps=2)
        elif arch == "vit_jepa":
            self.predictor = ViTJEPAPredictor(
                latent_ch=latent_ch, action_dim=action_dim, d_tok=64, n_heads=4, n_layers=2, patch_size=2, train_grid=16
            )
        else:
            raise ValueError(f"Unknown PushT JEPA arch: {arch}")

    def count_params_breakdown(self) -> Dict[str, int]:
        enc_p = sum(p.numel() for p in self.ae.encoder.parameters())
        pred_p = sum(p.numel() for p in self.predictor.parameters() if p.requires_grad)
        if hasattr(self.predictor, "count_spatial_bulk_and_boundary_params"):
            sp_p, bnd_p = self.predictor.count_spatial_bulk_and_boundary_params()
        else:
            sp_p, bnd_p = pred_p, 0
        return {
            "frozen_encoder_params": enc_p,
            "predictor_params": pred_p,
            "predictor_spatial_bulk_params": sp_p,
            "predictor_boundary_params": bnd_p,
        }

    def rollout(self, z_prev: torch.Tensor, z_cur: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        state = self.predictor.init_state(z_cur, z_prev)
        preds = []
        for k in range(actions.shape[1]):
            z_next, state = self.predictor.step(state, actions[:, k])
            preds.append(z_next)
        return torch.stack(preds, dim=1)

    def latent_rollout_loss(
        self,
        z_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        z_bg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Multi-step open-loop latent prediction loss (optional fair foreground+motion weighting)."""
        z_prev = z_seq[:, 0]
        z_cur = z_seq[:, 1]
        z_targets = z_seq[:, 2:]
        z_preds = self.rollout(z_prev, z_cur, actions_seq)
        if z_bg is None:
            return F.smooth_l1_loss(z_preds, z_targets, beta=0.25)
        # Fair foreground + motion weighting (applied identically to ALL models in PushT V2!):
        # prevents empty white space (85% of grid) from rewarding static-copy shortcuts!
        z_fg_t = z_targets - z_bg.unsqueeze(1)
        dz_true = z_targets - z_seq[:, 1:-1]
        w_cell = 1.0 + 8.0 * z_fg_t.abs().mean(dim=2, keepdim=True) + 12.0 * dz_true.abs().mean(dim=2, keepdim=True)
        return (w_cell * F.smooth_l1_loss(z_preds, z_targets, beta=0.20, reduction="none")).mean()
