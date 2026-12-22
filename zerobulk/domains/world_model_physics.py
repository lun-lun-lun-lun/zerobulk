"""2D Continuous Controlled Multi-Body & Ripple-Field Physics World for JEPA A/B Study.

Renders continuous Newtonian multi-body dynamics (controlled agent pushed by
continuous 2D force action a_t = (fx, fy), elastic moving pucks, static interior
obstacles, elastic wall/body collisions, and damped collision ripple waves) onto
an H x W spatial observation grid (default 16x16, natively scalable to 24x24
for zero-shot OOD spatial resolution generalization).

Also returns exact ground-truth physical coordinates (agent x, y, vx, vy) for
frozen linear probing and downstream receding-horizon MPC planning evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class BodyState:
    pos: np.ndarray        # (M, 2) in [1.5, H-2.5]  (row=y, col=x)
    vel: np.ndarray        # (M, 2)
    obstacles: np.ndarray  # (K, 2) obstacle centers
    ripple: np.ndarray     # (H, W) damped collision wave field
    ripple_prev: np.ndarray
    grid_size: int


class ContinuousPhysicsWorld:
    """Fast deterministic 2D controlled elastic multi-body + wave-field physics engine."""

    def __init__(
        self,
        grid_size: int = 16,
        n_pucks: int = 1,
        n_obstacles: int = 2,
        dt: float = 0.35,
        friction: float = 0.03,
        seed: int = 0,
    ):
        self.H = grid_size
        self.W = grid_size
        self.n_pucks = n_pucks
        self.n_obstacles = n_obstacles
        self.dt = dt
        self.friction = friction
        self.rng = np.random.default_rng(seed)

        yy, xx = np.meshgrid(np.arange(self.H, dtype=np.float32), np.arange(self.W, dtype=np.float32), indexing="ij")
        self._yy = yy
        self._xx = xx
        self.state: Optional[BodyState] = None

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        M = 1 + self.n_pucks  # index 0 = controlled agent, 1..n_pucks = free pucks
        margin = 2.5

        # Place obstacles spaced apart
        obs = []
        for _ in range(self.n_obstacles):
            for _try in range(40):
                p = self.rng.uniform(margin + 1.0, self.H - margin - 1.0, size=2).astype(np.float32)
                if all(np.linalg.norm(p - o) > 3.2 for o in obs):
                    obs.append(p)
                    break
        obstacles = np.stack(obs, axis=0) if obs else np.zeros((0, 2), dtype=np.float32)

        # Place agent and pucks without overlapping obstacles or each other
        pos = []
        for _ in range(M):
            for _try in range(60):
                p = self.rng.uniform(margin, self.H - margin, size=2).astype(np.float32)
                ok_obs = all(np.linalg.norm(p - o) > 2.2 for o in obstacles)
                ok_bod = all(np.linalg.norm(p - b) > 2.2 for b in pos)
                if ok_obs and ok_bod:
                    pos.append(p)
                    break
            else:
                pos.append(self.rng.uniform(margin, self.H - margin, size=2).astype(np.float32))

        pos_arr = np.stack(pos, axis=0).astype(np.float32)
        vel_arr = self.rng.uniform(-1.1, 1.1, size=(M, 2)).astype(np.float32)
        ripple = np.zeros((self.H, self.W), dtype=np.float32)
        self.state = BodyState(
            pos=pos_arr,
            vel=vel_arr,
            obstacles=obstacles,
            ripple=ripple,
            ripple_prev=ripple.copy(),
            grid_size=self.H,
        )
        return self.render(), self.agent_kinematics()

    def clone_state(self) -> BodyState:
        assert self.state is not None
        return BodyState(
            pos=self.state.pos.copy(),
            vel=self.state.vel.copy(),
            obstacles=self.state.obstacles.copy(),
            ripple=self.state.ripple.copy(),
            ripple_prev=self.state.ripple_prev.copy(),
            grid_size=self.state.grid_size,
        )

    def set_state(self, st: BodyState) -> None:
        self.state = BodyState(
            pos=st.pos.copy(),
            vel=st.vel.copy(),
            obstacles=st.obstacles.copy(),
            ripple=st.ripple.copy(),
            ripple_prev=st.ripple_prev.copy(),
            grid_size=st.grid_size,
        )

    def agent_kinematics(self) -> np.ndarray:
        """Normalized agent (y, x, vy, vx) in [-1, 1] for probing & planning."""
        assert self.state is not None
        y, x = self.state.pos[0]
        vy, vx = self.state.vel[0]
        return np.array(
            [
                2.0 * (y / (self.H - 1.0)) - 1.0,
                2.0 * (x / (self.W - 1.0)) - 1.0,
                np.clip(vy / 2.5, -1.5, 1.5),
                np.clip(vx / 2.5, -1.5, 1.5),
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Advance physics by 1 step under continuous 2D force action = (fy, fx) in [-1, 1]^2."""
        assert self.state is not None
        st = self.state
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Symplectic leapfrog substeps (2 substeps for crisp elastic collisions)
        sub_dt = self.dt * 0.5
        M = len(st.pos)
        impulses: List[Tuple[float, float, float]] = []

        for _ in range(2):
            # Apply control force to agent (index 0) + light linear drag
            st.vel[0] += 0.95 * act * sub_dt
            st.vel *= (1.0 - self.friction * sub_dt)
            st.vel = np.clip(st.vel, -2.6, 2.6)
            st.pos += st.vel * sub_dt

            # Elastic wall reflections (margin 1.2)
            lo, hi = 1.2, self.H - 2.2
            for i in range(M):
                for ax in (0, 1):
                    if st.pos[i, ax] < lo:
                        st.pos[i, ax] = lo + (lo - st.pos[i, ax])
                        st.vel[i, ax] = abs(st.vel[i, ax]) * 0.94
                        impulses.append((float(st.pos[i, 0]), float(st.pos[i, 1]), 0.5))
                    elif st.pos[i, ax] > hi:
                        st.pos[i, ax] = hi - (st.pos[i, ax] - hi)
                        st.vel[i, ax] = -abs(st.vel[i, ax]) * 0.94
                        impulses.append((float(st.pos[i, 0]), float(st.pos[i, 1]), 0.5))

            # Elastic collisions with static circular obstacles (radius sum = 1.5)
            for i in range(M):
                for o in st.obstacles:
                    diff = st.pos[i] - o
                    dist = float(np.linalg.norm(diff))
                    min_d = 1.5
                    if dist < min_d and dist > 1e-5:
                        n = diff / dist
                        st.pos[i] = o + n * min_d
                        vn = float(np.dot(st.vel[i], n))
                        if vn < 0.0:
                            st.vel[i] -= 1.92 * vn * n
                            impulses.append((float(st.pos[i, 0]), float(st.pos[i, 1]), 0.8))

            # Pairwise elastic body-body collisions (momentum exchange!)
            for i in range(M):
                for j in range(i + 1, M):
                    diff = st.pos[i] - st.pos[j]
                    dist = float(np.linalg.norm(diff))
                    min_d = 1.6
                    if dist < min_d and dist > 1e-5:
                        n = diff / dist
                        overlap = 0.5 * (min_d - dist)
                        st.pos[i] += n * overlap
                        st.pos[j] -= n * overlap
                        rel_v = st.vel[i] - st.vel[j]
                        vn = float(np.dot(rel_v, n))
                        if vn < 0.0:
                            st.vel[i] -= 0.96 * vn * n
                            st.vel[j] += 0.96 * vn * n
                            mid = 0.5 * (st.pos[i] + st.pos[j])
                            impulses.append((float(mid[0]), float(mid[1]), 1.0))

        # Evolve damped 2D acoustic collision ripple field (real wave PDE!)
        r = st.ripple
        rp = np.pad(r, 1, mode="edge")
        lap = rp[:-2, 1:-1] + rp[2:, 1:-1] + rp[1:-1, :-2] + rp[1:-1, 2:] - 4.0 * r
        r_new = 1.82 * r - 0.85 * st.ripple_prev + 0.16 * lap
        for iy, ix, amp in impulses:
            r_new += amp * np.exp(-0.5 * ((self._yy - iy) ** 2 + (self._xx - ix) ** 2) / 1.0)
        st.ripple_prev = r
        st.ripple = np.clip(r_new, -2.5, 2.5).astype(np.float32)

        return self.render(), self.agent_kinematics()

    def render(self) -> np.ndarray:
        """Render 4-channel continuous spatial observation: (4, H, W) float32.
          ch 0: controlled agent Gaussian density
          ch 1: dynamic puck(s) Gaussian density
          ch 2: static obstacles + wall boundary field
          ch 3: damped collision ripple wave field
        """
        assert self.state is not None
        st = self.state
        obs = np.zeros((4, self.H, self.W), dtype=np.float32)

        # Agent
        ay, ax = st.pos[0]
        obs[0] = np.exp(-0.5 * ((self._yy - ay) ** 2 + (self._xx - ax) ** 2) / 1.15)

        # Pucks
        for i in range(1, len(st.pos)):
            py, px = st.pos[i]
            obs[1] = np.maximum(obs[1], np.exp(-0.5 * ((self._yy - py) ** 2 + (self._xx - px) ** 2) / 1.15))

        # Obstacles + borders
        obs[2, 0, :] = 0.6
        obs[2, -1, :] = 0.6
        obs[2, :, 0] = 0.6
        obs[2, :, -1] = 0.6
        for oy, ox in st.obstacles:
            obs[2] = np.maximum(obs[2], np.exp(-0.5 * ((self._yy - oy) ** 2 + (self._xx - ox) ** 2) / 1.25))

        # Collision wave ripple
        obs[3] = st.ripple * 0.5
        return obs


def generate_physics_episodes(
    n_episodes: int,
    ep_len: int = 44,
    grid_size: int = 16,
    n_pucks: int = 1,
    n_obstacles: int = 2,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate smooth correlated-action continuous physics trajectories."""
    rng = np.random.default_rng(seed)
    env = ContinuousPhysicsWorld(grid_size=grid_size, n_pucks=n_pucks, n_obstacles=n_obstacles, seed=seed)

    frames = np.zeros((n_episodes, ep_len, 4, grid_size, grid_size), dtype=np.float32)
    actions = np.zeros((n_episodes, ep_len - 1, 2), dtype=np.float32)
    kin = np.zeros((n_episodes, ep_len, 4), dtype=np.float32)

    for e in range(n_episodes):
        f0, k0 = env.reset(seed=int(rng.integers(0, 1_000_000)))
        frames[e, 0] = f0
        kin[e, 0] = k0
        act = np.zeros(2, dtype=np.float32)
        for t in range(ep_len - 1):
            # Smooth Ornstein-Uhlenbeck exploratory control forces
            act = 0.65 * act + rng.normal(0.0, 0.55, size=2).astype(np.float32)
            act = np.clip(act, -1.0, 1.0)
            actions[e, t] = act
            ft, kt = env.step(act)
            frames[e, t + 1] = ft
            kin[e, t + 1] = kt

    return {"frames": frames, "actions": actions, "kin": kin}
