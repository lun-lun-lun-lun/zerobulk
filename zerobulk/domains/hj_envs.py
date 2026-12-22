"""5-Pillar Anti-Shortcut Navigation & Optimal Control Environments for ZeroBulk-HJ.

Pillar 1 (Isotropic Anti-Shortcut Textured Terrain):
  5 biome types where Smooth Slate Road (cost 1.0) and Rough Boulder Field (cost 8.0)
  have the EXACT SAME mean RGB color—only local spatial texture variance separates them!
  Includes winding cliff barriers (U-traps) and sensor noise. Zero cost-map supervision.

Pillar 2 (Anisotropic Randers-Finsler Elevation + Wind/Current Worlds):
  Noisy DEM elevation h(y,x), cliff obstacles, and swirling wind/river currents v(y,x).
  True travel cost is strictly asymmetric d(A,B) != d(B,A) (uphill/headwind costly,
  downhill/tailwind fast). Breaks isotropic Neural-A* and isotropic Eikonal structurally.

Pillar 3 (Few-Shot Winter/Night Biome & Sensor Drift Shift):
  Applies harsh channel permutation/inversion + spatial gain drift + 12% dead pixels +
  elevated noise to Pillar 1 terrains for 8-shot adaptation tests.

Pillar 4 (Continuous Dynamic Moving-Obstacle Arena):
  2D continuous physics arena with bouncing moving hazards + static pillars, rendering
  (frame_{t-1}, frame_t) to test unified 0-param ZeroBulk-Advect + ZeroBulk-HJ vs.
  Static-Eikonal, MPC-CEM, and Reactive Potential Fields.

Pillar 5B (Non-Markov Key-Door Topological Lift):
  Two-chamber maze separated by a locked door; agent must first visit the key in Chamber 1
  before unlocking the door to reach the goal in Chamber 2. Exposes single-sheet 2D HJ's
  honest failure mode and validates the 0-spatial-param 2-sheet fiber-bundle lift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from zerobulk.core.hj_solver import (
    OFFSETS_8,
    randers_finsler_edge_costs,
    solve_randers_finsler_hj,
    solve_two_sheet_hj,
)


@dataclass
class PlanningSample:
    obs: np.ndarray                         # (C, H, W) float32 raw sensory observation
    start_rc: Tuple[int, int]               # (r, c)
    goal_rc: Tuple[int, int]                # (r, c)
    expert_path: List[Tuple[int, int]]      # [(r0, c0), ..., (gr, gc)]
    expert_actions: List[int]               # [a0, ..., a_{L-1}] in 0..7
    true_slowness: np.ndarray               # (H, W) float32 (EVAL ONLY, never fed to train!)
    true_beta: Optional[np.ndarray]         # (2, H, W) float32 or None (EVAL ONLY!)
    opt_cost: float                         # exact optimal Randers-Finsler cost
    extra: Optional[Dict] = None


def _extract_exact_path(
    slowness_hw: np.ndarray,
    start_rc: Tuple[int, int],
    goal_rc: Tuple[int, int],
    beta_chw: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[int, int]], List[int], float]:
    """Compute exact optimal 8-connected Randers-Finsler path and cost."""
    H, W = slowness_hw.shape
    s_t = torch.from_numpy(slowness_hw[None].astype(np.float32))
    b_t = torch.from_numpy(beta_chw[None].astype(np.float32)) if beta_chw is not None else None
    g_t = torch.tensor([[goal_rc[0], goal_rc[1]]], dtype=torch.long)

    with torch.no_grad():
        T, ec8, topo8 = solve_randers_finsler_hj(s_t, g_t, beta=b_t, stencil="8", corner_guard=True)
    T_np = T[0].numpy()
    ec_np = ec8[0].numpy()
    pair_to_edge = topo8["pair_to_edge"]

    r, c = int(start_rc[0]), int(start_rc[1])
    gr, gc = int(goal_rc[0]), int(goal_rc[1])
    path = [(r, c)]
    actions: List[int] = []
    total_cost = 0.0
    max_steps = H * W

    for _ in range(max_steps):
        if (r, c) == (gr, gc):
            break
        u = r * W + c
        best_val = float("inf")
        best_a = -1
        best_step_c = 0.0
        for a, (oy, ox) in enumerate(OFFSETS_8):
            e = int(pair_to_edge[u, a])
            if e < 0:
                continue
            nr, nc = r + oy, c + ox
            val = float(ec_np[e]) + float(T_np[nr, nc])
            if val < best_val:
                best_val = val
                best_a = a
                best_step_c = float(ec_np[e])
        if best_a < 0:
            break
        oy, ox = OFFSETS_8[best_a]
        r, c = r + oy, c + ox
        path.append((r, c))
        actions.append(best_a)
        total_cost += best_step_c

    return path, actions, float(T_np[start_rc[0], start_rc[1]])


def evaluate_path_cost(
    path: List[Tuple[int, int]],
    true_slowness: np.ndarray,
    true_beta: Optional[np.ndarray] = None,
) -> float:
    """Evaluate exact hidden physical cost of any rolled-out path."""
    if len(path) < 2:
        return 0.0
    H, W = true_slowness.shape
    s_t = torch.from_numpy(true_slowness[None].astype(np.float32))
    b_t = torch.from_numpy(true_beta[None].astype(np.float32)) if true_beta is not None else None
    with torch.no_grad():
        ec8, topo8 = randers_finsler_edge_costs(s_t, beta=b_t, stencil="8", corner_guard=True)
    ec_np = ec8[0].numpy()
    p2e = topo8["pair_to_edge"]
    ot = topo8["offset_table"]
    cost = 0.0
    for i in range(len(path) - 1):
        r0, c0 = path[i]
        r1, c1 = path[i + 1]
        oy, ox = r1 - r0, c1 - c0
        slot = int(ot[oy + 2, ox + 2])
        e = int(p2e[r0 * W + c0, slot])
        if e >= 0:
            cost += float(ec_np[e])
        else:
            cost += 50.0
    return cost


# =============================================================================
# Pillar 1: Anti-Shortcut Visual Textured Terrain (Isotropic)
# =============================================================================

def _make_smooth_field(rng: np.random.Generator, H: int, W: int, sigma: float) -> np.ndarray:
    raw = rng.standard_normal((H, W)).astype(np.float32)
    f = gaussian_filter(raw, sigma=sigma, mode="reflect")
    f = (f - f.mean()) / (f.std() + 1e-6)
    return f


def _place_cliff_barriers(
    rng: np.random.Generator, H: int, W: int, n_barriers: int
) -> np.ndarray:
    """Place winding impassable cliff walls with gaps so detours & U-traps occur."""
    mask = np.zeros((H, W), dtype=bool)
    for _ in range(n_barriers):
        vertical = bool(rng.integers(0, 2))
        if vertical:
            col = int(rng.integers(2, W - 2))
            r0 = int(rng.integers(1, max(2, H // 3)))
            r1 = int(rng.integers(max(r0 + 3, (2 * H) // 3), H - 1))
            gap = int(rng.integers(r0 + 1, max(r0 + 2, r1 - 1)))
            for r in range(r0, r1):
                if abs(r - gap) > 1:
                    mask[r, col] = True
            # Optional U-hook
            if rng.random() < 0.6:
                hook_dir = 1 if rng.random() < 0.5 else -1
                hook_len = int(rng.integers(2, max(3, W // 5)))
                for dc in range(hook_len):
                    cc = col + hook_dir * dc
                    if 1 <= cc < W - 1:
                        mask[r0, cc] = True
                        mask[r1 - 1, cc] = True
        else:
            row = int(rng.integers(2, H - 2))
            c0 = int(rng.integers(1, max(2, W // 3)))
            c1 = int(rng.integers(max(c0 + 3, (2 * W) // 3), W - 1))
            gap = int(rng.integers(c0 + 1, max(c0 + 2, c1 - 1)))
            for c in range(c0, c1):
                if abs(c - gap) > 1:
                    mask[row, c] = True
            if rng.random() < 0.6:
                hook_dir = 1 if rng.random() < 0.5 else -1
                hook_len = int(rng.integers(2, max(3, H // 5)))
                for dr in range(hook_len):
                    rr = row + hook_dir * dr
                    if 1 <= rr < H - 1:
                        mask[rr, c0] = True
                        mask[rr, c1 - 1] = True
    return mask


def generate_textured_terrain_sample(
    rng: np.random.Generator,
    grid_size: int = 16,
    sensor_shift: bool = False,
) -> PlanningSample:
    """Generate one anti-shortcut textured RGB biome map.

    Crucial anti-shortcut property:
      - Smooth Slate Road (cost = 1.0) and Rough Boulder Field (cost = 8.0) share the
        EXACT SAME mean RGB [0.55, 0.55, 0.58]! Only local texture variance separates them.
    """
    H = W = int(grid_size)
    scale = max(1.0, H / 16.0)
    f1 = _make_smooth_field(rng, H, W, sigma=2.2 * scale)
    f2 = _make_smooth_field(rng, H, W, sigma=1.6 * scale)

    # Biome IDs: 0=Road(1.0), 1=Boulders(8.0, SAME mean RGB as Road!), 2=Grass(2.4), 3=Mud(6.5), 4=Cliff(32.0)
    biome = np.full((H, W), 2, dtype=np.int64)  # default grass
    biome[f1 < -0.45] = 0       # smooth slate road corridors
    biome[f1 > 0.55] = 1        # rough boulder fields (same grey mean!)
    biome[(f2 > 0.75) & (biome == 2)] = 3  # deep mud/swamp

    n_barriers = max(2, int(round(2.5 * scale)))
    cliffs = _place_cliff_barriers(rng, H, W, n_barriers=n_barriers)
    biome[cliffs] = 4

    costs_lut = np.array([1.0, 8.0, 2.4, 6.5, 32.0], dtype=np.float32)
    true_slowness = costs_lut[biome]

    # Render RGB with anti-shortcut texture
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    checker = (((yy + xx) % 2) * 2 - 1).astype(np.float32)  # +/- 1 high-freq texture
    stripe = (((yy % 2) * 2 - 1) * 0.6 + ((xx % 2) * 2 - 1) * 0.4).astype(np.float32)
    obs = np.zeros((3, H, W), dtype=np.float32)

    # 0: Smooth Slate Road — grey [0.55, 0.55, 0.58], smooth!
    m0 = biome == 0
    obs[0, m0], obs[1, m0], obs[2, m0] = 0.55, 0.55, 0.58

    # 1: Rough Boulder Field — IDENTICAL mean grey [0.55, 0.55, 0.58] + high-freq variance!
    m1 = biome == 1
    boulder_tex = 0.23 * checker + 0.08 * rng.standard_normal((H, W)).astype(np.float32)
    obs[0, m1] = 0.55 + boulder_tex[m1]
    obs[1, m1] = 0.55 + boulder_tex[m1]
    obs[2, m1] = 0.58 + boulder_tex[m1]

    # 2: Meadow Grass
    m2 = biome == 2
    obs[0, m2], obs[1, m2], obs[2, m2] = 0.32, 0.62, 0.30

    # 3: Deep Mud / Swamp
    m3 = biome == 3
    mud_tex = 0.08 * stripe
    obs[0, m3] = 0.42 + mud_tex[m3]
    obs[1, m3] = 0.34 + mud_tex[m3]
    obs[2, m3] = 0.22 + mud_tex[m3]

    # 4: Impassable Cliff Wall
    m4 = biome == 4
    obs[0, m4], obs[1, m4], obs[2, m4] = 0.16, 0.16, 0.20

    # Additive sensor noise
    obs += rng.normal(0.0, 0.025, size=obs.shape).astype(np.float32)

    if sensor_shift:
        # Pillar 3: Winter/Night palette shift + spatial gain drift + 12% dead pixels + extra noise!
        r_ch, g_ch, b_ch = obs[0].copy(), obs[1].copy(), obs[2].copy()
        obs[0] = 0.85 - b_ch
        obs[1] = 0.85 * r_ch + 0.10
        obs[2] = 0.70 * g_ch + 0.22
        gain = (1.0 + 0.25 * _make_smooth_field(rng, H, W, sigma=4.0)).clip(0.65, 1.35)
        obs = obs * gain[None]
        obs += rng.normal(0.0, 0.045, size=obs.shape).astype(np.float32)
        dead = rng.random((H, W)) < 0.12
        obs[:, dead] = 0.0

    obs = np.clip(obs, -0.2, 1.4).astype(np.float32)

    # Pick non-cliff start and goal separated by at least 0.55 * H
    free_cells = np.argwhere(biome != 4)
    min_dist = 0.55 * H
    start_rc = (1, 1)
    goal_rc = (H - 2, W - 2)
    for _ in range(80):
        i1, i2 = rng.integers(0, len(free_cells), size=2)
        s_cand = (int(free_cells[i1, 0]), int(free_cells[i1, 1]))
        g_cand = (int(free_cells[i2, 0]), int(free_cells[i2, 1]))
        if math.hypot(s_cand[0] - g_cand[0], s_cand[1] - g_cand[1]) >= min_dist:
            start_rc, goal_rc = s_cand, g_cand
            break

    path, actions, opt_cost = _extract_exact_path(true_slowness, start_rc, goal_rc, beta_chw=None)
    return PlanningSample(
        obs=obs,
        start_rc=start_rc,
        goal_rc=goal_rc,
        expert_path=path,
        expert_actions=actions,
        true_slowness=true_slowness,
        true_beta=None,
        opt_cost=opt_cost,
    )


def generate_textured_terrain_dataset(
    n_samples: int,
    grid_size: int = 16,
    seed: int = 0,
    sensor_shift: bool = False,
) -> List[PlanningSample]:
    rng = np.random.default_rng(seed)
    return [
        generate_textured_terrain_sample(rng, grid_size=grid_size, sensor_shift=sensor_shift)
        for _ in range(n_samples)
    ]


# =============================================================================
# Pillar 2: Anisotropic Randers-Finsler Worlds (Elevation Slopes + Wind/Current)
# =============================================================================

def generate_anisotropic_sample(
    rng: np.random.Generator,
    grid_size: int = 16,
) -> PlanningSample:
    """Generate an asymmetric Randers-Finsler terrain map where d(A, B) != d(B, A).

    Observations (C = 4):
      ch 0: Noisy DEM elevation h(y, x)
      ch 1: Obstacle / canyon ridge density
      ch 2: Ambient wind / river current v_y(y, x)
      ch 3: Ambient wind / river current v_x(y, x)

    Hidden true Randers-Finsler physics (NEVER given during training):
      - Uphill (-grad h opposing motion) & headwind slow the agent drastically;
      - Downhill (-grad h aligned) & tailwind accelerate the agent up to ~7x!
    """
    H = W = int(grid_size)
    scale = max(1.0, H / 16.0)

    # 1. Smooth elevation field h(y, x) with hills, ridges & sloped valleys
    elev = 2.2 * _make_smooth_field(rng, H, W, sigma=2.8 * scale)
    # Exact spatial gradient of true elevation
    dh_dy = np.gradient(elev, axis=0).astype(np.float32)
    dh_dx = np.gradient(elev, axis=1).astype(np.float32)

    # 2. Strong directional river/jet currents (opposite-direction highway bands!)
    yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    orient = int(rng.integers(0, 2))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    if orient == 0:
        # Alternating East / West jet streams
        vy = 0.25 * _make_smooth_field(rng, H, W, sigma=2.5 * scale)
        vx = 1.45 * np.sin(math.pi * yy * 1.5 + phase) * np.ones_like(xx)
    else:
        # Alternating North / South jet streams
        vy = 1.45 * np.sin(math.pi * xx * 1.5 + phase) * np.ones_like(yy)
        vx = 0.25 * _make_smooth_field(rng, H, W, sigma=2.5 * scale)
    vy = vy.astype(np.float32)
    vx = vx.astype(np.float32)

    # 3. Scattered impassable mountain peaks / canyon walls
    obs_field = (_make_smooth_field(rng, H, W, sigma=1.5 * scale) > 1.25).astype(np.float32)
    cliffs = _place_cliff_barriers(rng, H, W, n_barriers=max(1, int(round(1.5 * scale))))
    obs_field = np.maximum(obs_field, cliffs.astype(np.float32))

    # Hidden true slowness & normalized drift beta (strictly ||beta|| <= 0.78)
    slope_mag = np.sqrt(dh_dy ** 2 + dh_dx ** 2)
    true_slowness = (1.4 + 1.8 * slope_mag + 28.0 * obs_field).astype(np.float32)

    # True drift combines downhill gravity (-0.65 * grad h) + wind/river (+0.55 * v)
    raw_by = -0.65 * dh_dy + 0.55 * vy
    raw_bx = -0.65 * dh_dx + 0.55 * vx
    # Zero drift inside impassable cliffs
    raw_by = raw_by * (1.0 - obs_field)
    raw_bx = raw_bx * (1.0 - obs_field)
    bnorm = np.sqrt(raw_by ** 2 + raw_bx ** 2 + 1e-8)
    scale_b = 0.78 * np.tanh(bnorm) / bnorm
    true_beta = np.stack([raw_by * scale_b, raw_bx * scale_b], axis=0).astype(np.float32)

    # Noisy 4-channel sensory observation
    obs = np.stack([
        elev + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32),
        obs_field + rng.normal(0.0, 0.04, size=(H, W)).astype(np.float32),
        vy + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32),
        vx + rng.normal(0.0, 0.05, size=(H, W)).astype(np.float32),
    ], axis=0).astype(np.float32)

    # Choose separated non-cliff start & goal
    free_cells = np.argwhere(obs_field < 0.5)
    min_dist = 0.55 * H
    start_rc, goal_rc = (1, 1), (H - 2, W - 2)
    for _ in range(80):
        i1, i2 = rng.integers(0, len(free_cells), size=2)
        s_cand = (int(free_cells[i1, 0]), int(free_cells[i1, 1]))
        g_cand = (int(free_cells[i2, 0]), int(free_cells[i2, 1]))
        if math.hypot(s_cand[0] - g_cand[0], s_cand[1] - g_cand[1]) >= min_dist:
            start_rc, goal_rc = s_cand, g_cand
            break

    path, actions, opt_cost = _extract_exact_path(true_slowness, start_rc, goal_rc, beta_chw=true_beta)
    return PlanningSample(
        obs=obs,
        start_rc=start_rc,
        goal_rc=goal_rc,
        expert_path=path,
        expert_actions=actions,
        true_slowness=true_slowness,
        true_beta=true_beta,
        opt_cost=opt_cost,
    )


def generate_anisotropic_dataset(
    n_samples: int,
    grid_size: int = 16,
    seed: int = 0,
) -> List[PlanningSample]:
    rng = np.random.default_rng(seed)
    return [generate_anisotropic_sample(rng, grid_size=grid_size) for _ in range(n_samples)]


# =============================================================================
# Pillar 4: Continuous 2D Dynamic Moving-Obstacle Arena (for Advect + HJ)
# =============================================================================

class DynamicHazardArena:
    """Continuous 2D arena with bouncing moving hazards & static pillars.

    Renders clean Gaussian occupancy frames (hazard_frame, static_frame) so controllers
    receive ONLY visual grid frames (t-1, t)—no privileged hazard velocity vectors!
    """

    def __init__(
        self,
        grid_size: int = 16,
        n_hazards: int = 4,
        n_pillars: int = 2,
        dt: float = 0.5,
        agent_speed: float = 1.0,
        collision_radius: float = 1.15,
        seed: int = 0,
    ):
        self.H = self.W = int(grid_size)
        self.n_hazards = int(n_hazards)
        self.n_pillars = int(n_pillars)
        self.dt = float(dt)
        self.agent_speed = float(agent_speed)
        self.collision_radius = float(collision_radius)
        self.rng = np.random.default_rng(seed)

        yy, xx = np.meshgrid(
            np.arange(self.H, dtype=np.float32),
            np.arange(self.W, dtype=np.float32),
            indexing="ij",
        )
        self._yy = yy
        self._xx = xx
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        H, W = self.H, self.W
        self.agent_pos = np.array([1.5, 1.5], dtype=np.float32)
        self.goal_pos = np.array([H - 2.5, W - 2.5], dtype=np.float32)

        # Static interior pillars blocking direct line of sight
        pillars = []
        for _ in range(self.n_pillars):
            for _try in range(40):
                p = self.rng.uniform(3.2, H - 4.2, size=2).astype(np.float32)
                if all(np.linalg.norm(p - q) > 3.2 for q in pillars):
                    pillars.append(p)
                    break
        self.pillars = np.stack(pillars, axis=0) if pillars else np.zeros((0, 2), dtype=np.float32)

        # Moving hazards patrolling the middle arena
        h_pos = []
        h_vel = []
        for _ in range(self.n_hazards):
            for _try in range(50):
                p = self.rng.uniform(2.5, H - 3.5, size=2).astype(np.float32)
                ok_ag = np.linalg.norm(p - self.agent_pos) > 3.2
                ok_gl = np.linalg.norm(p - self.goal_pos) > 2.5
                ok_pil = all(np.linalg.norm(p - q) > 2.0 for q in self.pillars)
                if ok_ag and ok_gl and ok_pil:
                    h_pos.append(p)
                    ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                    spd = float(self.rng.uniform(0.75, 1.25))
                    h_vel.append(np.array([spd * math.sin(ang), spd * math.cos(ang)], dtype=np.float32))
                    break
        self.haz_pos = np.stack(h_pos, axis=0) if h_pos else np.zeros((0, 2), dtype=np.float32)
        self.haz_vel = np.stack(h_vel, axis=0) if h_vel else np.zeros((0, 2), dtype=np.float32)

        # Render static field & initial two frames (t-1, t)
        self.static_frame = self._render_blobs(self.pillars, sigma=0.95)
        self.prev_haz_frame = self._render_blobs(self.haz_pos - self.haz_vel * self.dt, sigma=0.95)
        self.curr_haz_frame = self._render_blobs(self.haz_pos, sigma=0.95)
        return self.get_obs()

    def _render_blobs(self, centers: np.ndarray, sigma: float = 0.95) -> np.ndarray:
        field = np.zeros((self.H, self.W), dtype=np.float32)
        inv_2s2 = 0.5 / (sigma * sigma)
        for p in centers:
            d2 = (self._yy - p[0]) ** 2 + (self._xx - p[1]) ** 2
            field = np.maximum(field, np.exp(-d2 * inv_2s2))
        return field

    def get_obs(self) -> Dict[str, np.ndarray]:
        return {
            "prev_haz": self.prev_haz_frame.copy(),
            "curr_haz": self.curr_haz_frame.copy(),
            "static": self.static_frame.copy(),
            "agent_pos": self.agent_pos.copy(),
            "goal_pos": self.goal_pos.copy(),
        }

    def step(self, action_vel: np.ndarray) -> Tuple[Dict[str, np.ndarray], bool, bool]:
        """Advance continuous agent + bouncing hazards by dt. Returns (obs, reached_goal, collided)."""
        v = np.asarray(action_vel, dtype=np.float32)
        vn = float(np.linalg.norm(v))
        if vn > self.agent_speed:
            v = v * (self.agent_speed / vn)

        self.prev_haz_frame = self.curr_haz_frame.copy()

        # Advance agent & check collisions at midpoint and endpoint (anti-tunneling)
        old_ag = self.agent_pos.copy()
        new_ag = np.clip(self.agent_pos + v * self.dt, 0.5, self.H - 1.5)

        # Advance bouncing hazards
        old_hz = self.haz_pos.copy()
        if len(self.haz_pos) > 0:
            self.haz_pos = self.haz_pos + self.haz_vel * self.dt
            for i in range(len(self.haz_pos)):
                for ax in range(2):
                    if self.haz_pos[i, ax] < 1.0:
                        self.haz_pos[i, ax] = 1.0 + (1.0 - self.haz_pos[i, ax])
                        self.haz_vel[i, ax] *= -1.0
                    elif self.haz_pos[i, ax] > self.H - 2.0:
                        self.haz_pos[i, ax] = (self.H - 2.0) - (self.haz_pos[i, ax] - (self.H - 2.0))
                        self.haz_vel[i, ax] *= -1.0
                # Bounce off static pillars
                for pil in self.pillars:
                    diff = self.haz_pos[i] - pil
                    dist = float(np.linalg.norm(diff))
                    if 1e-4 < dist < 1.7:
                        nrm = diff / dist
                        self.haz_pos[i] = pil + nrm * 1.7
                        if float(np.dot(self.haz_vel[i], nrm)) < 0:
                            self.haz_vel[i] -= 2.0 * float(np.dot(self.haz_vel[i], nrm)) * nrm

        collided = False
        for alpha in (0.5, 1.0):
            ag_p = (1.0 - alpha) * old_ag + alpha * new_ag
            if len(self.pillars) > 0:
                if np.min(np.linalg.norm(self.pillars - ag_p[None], axis=1)) < self.collision_radius:
                    collided = True
            if len(self.haz_pos) > 0:
                hz_p = (1.0 - alpha) * old_hz + alpha * self.haz_pos
                if np.min(np.linalg.norm(hz_p - ag_p[None], axis=1)) < self.collision_radius:
                    collided = True

        self.agent_pos = new_ag
        self.curr_haz_frame = self._render_blobs(self.haz_pos, sigma=0.95)
        reached = bool(np.linalg.norm(self.agent_pos - self.goal_pos) < 1.25)
        return self.get_obs(), reached, collided


# =============================================================================
# Pillar 5B: Non-Markov Key-Door Maze (Single-Sheet Failure -> 2-Sheet Lift!)
# =============================================================================

@dataclass
class KeyDoorSample:
    obs: np.ndarray                             # (4, H, W): [wall, door, key, noisy_floor]
    start_rc: Tuple[int, int]
    key_rc: Tuple[int, int]
    door_rc: Tuple[int, int]
    goal_rc: Tuple[int, int]
    path_sheet0: List[Tuple[int, int]]          # start -> key
    actions_sheet0: List[int]
    path_sheet1: List[Tuple[int, int]]          # key -> door -> goal
    actions_sheet1: List[int]


def generate_keydoor_sample(rng: np.random.Generator, grid_size: int = 16) -> KeyDoorSample:
    """Two-chamber Key-Door maze where visiting the key is mandatory before the door."""
    H = W = int(grid_size)
    wall = np.zeros((H, W), dtype=np.float32)
    door = np.zeros((H, W), dtype=np.float32)
    key = np.zeros((H, W), dtype=np.float32)

    # Full vertical dividing wall at mid_col with a single 1-cell locked door
    mid_c = int(rng.integers(max(4, W // 3), max(5, (2 * W) // 3)))
    door_r = int(rng.integers(2, H - 2))
    wall[:, mid_c] = 1.0
    wall[door_r, mid_c] = 0.0
    door[door_r, mid_c] = 1.0

    # Place Start & Key in Chamber 1 (left of mid_c), Goal in Chamber 2 (right of mid_c)
    # Place Key away from the straight line to the door so single-sheet greedy fails!
    start_r = int(rng.integers(2, H - 2))
    start_c = int(rng.integers(1, max(2, mid_c - 1)))
    if door_r < H // 2:
        key_r = int(rng.integers(max(H // 2 + 1, H - H // 3), H - 1))
    else:
        key_r = int(rng.integers(1, max(2, H // 3)))
    key_c = int(rng.integers(1, max(2, mid_c - 1)))
    if (key_r, key_c) == (start_r, start_c):
        key_c = max(1, (key_c + 1) % mid_c)
    key[key_r, key_c] = 1.0

    goal_r = int(rng.integers(2, H - 2))
    goal_c = int(rng.integers(min(W - 2, mid_c + 2), W - 1))

    # Build noisy 4-channel observation (never labeled semantically)
    obs = np.stack([
        wall + rng.normal(0.0, 0.03, size=(H, W)).astype(np.float32),
        door + rng.normal(0.0, 0.03, size=(H, W)).astype(np.float32),
        key + rng.normal(0.0, 0.03, size=(H, W)).astype(np.float32),
        0.5 + rng.normal(0.0, 0.08, size=(H, W)).astype(np.float32),
    ], axis=0).astype(np.float32)

    # True two-sheet slowness: sheet 0 blocks wall AND door; sheet 1 unlocks door!
    s0 = (1.0 + 60.0 * wall + 60.0 * door).astype(np.float32)
    s1 = (1.0 + 60.0 * wall).astype(np.float32)

    # Exact paths: sheet 0 (start -> key) and sheet 1 (key -> goal through unlocked door)
    p0, a0, _ = _extract_exact_path(s0, (start_r, start_c), (key_r, key_c))
    p1, a1, _ = _extract_exact_path(s1, (key_r, key_c), (goal_r, goal_c))

    return KeyDoorSample(
        obs=obs,
        start_rc=(start_r, start_c),
        key_rc=(key_r, key_c),
        door_rc=(door_r, mid_c),
        goal_rc=(goal_r, goal_c),
        path_sheet0=p0,
        actions_sheet0=a0,
        path_sheet1=p1,
        actions_sheet1=a1,
    )


def generate_keydoor_dataset(n_samples: int, grid_size: int = 16, seed: int = 0) -> List[KeyDoorSample]:
    rng = np.random.default_rng(seed)
    return [generate_keydoor_sample(rng, grid_size=grid_size) for _ in range(n_samples)]
