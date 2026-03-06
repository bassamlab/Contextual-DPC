# f1tenth_multibody_simulation.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Callable
from pyglet import gl

import numpy as np
from numpy.typing import NDArray

# This backend uses classic gym (gym==0.19.0). We keep a small fallback so the
# module can still be imported in a different env without immediately crashing.
import gym

# Import triggers env registration: id="f110-v0"
import f110_gym  # noqa: F401

from .vehicle_simulation import VehicleSimulation, ObsDict, Action


class F1TenthMultibodySimulation(VehicleSimulation):
    """
    Adapter for the multibody fork (package f110_gym, env id: 'f110-v0').

    Standardized interface for your codebase:
      - reset(seed=None, poses=None) -> (obs_dict, info)
      - step(action) -> (obs_dict, reward, terminated, truncated, info)

    Notes:
      - This env is old-gym style:
          reset(initial_states) -> (obs, reward, done, info)
          step(action)          -> (obs, reward, done, info)
        We convert to gymnasium-like returns for the rest of your pipeline.
      - Observations are per-agent arrays (poses_x, poses_y, ...). We unwrap agent 0.
      - Action expected by this env: np.ndarray shape (num_agents, 2).
        We pass through your standard action [steer, accel_or_speed] as [[..., ...]].
    """

    def __init__(
        self,
        cfg: Any,
        *,
        env_id: str = "f110-v0",
        num_agents: int = 1,
        env_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        if gym is None:
            raise RuntimeError(
                "classic 'gym' is not available. This adapter must be used in the multibody venv."
            )

        self.cfg = cfg
        self.env_id = env_id
        self.num_agents = int(num_agents)

        self.env = None
        self._last_delta = 0.0  # from obs["delta"], used for action conversion

        sim_freq_hz = float(getattr(self.cfg.experiment, "simulation_freq_hz", 100.0))
        control_freq_hz = float(getattr(self.cfg.experiment, "control_freq_hz", 10.0))
        self.control_every_n_steps = max(1, int(round(sim_freq_hz / control_freq_hz)))

        self.timestep = float(getattr(self.cfg.experiment, "timestep", 0.1))
        self.simulation_timestep = float(getattr(self.cfg.experiment, "simulation_timestep", 0.01))
        self.n_simulation_steps = int(self.timestep/self.simulation_timestep)

        self.dynamic_friction = float(getattr(cfg.experiment.friction, "dynamic", False))
        self.mu = float(getattr(cfg.experiment.friction, "mu", 1.0))

        # steering velocity limit (same fallback logic as your BaseVehicleExperiment)
        if hasattr(self.cfg, "controller") and hasattr(self.cfg.controller, "action_interface"):
            self.max_steerv = float(getattr(self.cfg.controller.action_interface, "steerv_max", 1.0))
        else:
            self.max_steerv = float(getattr(self.cfg.experiment.random_policy, "max_steerv", 1.0))

        name = str(cfg.experiment.track.name)
        root = Path(cfg.experiment.track.root)
        track_dir = (root / name).resolve()

        map_path = str(track_dir / f"{name}_map")  # WITHOUT extension
        map_ext = ".png"

        kwargs: Dict[str, Any] = {}
        if env_kwargs:
            kwargs.update(env_kwargs)

        # Force the single-agent setup expected by the rest of your pipeline
        kwargs["num_agents"] = self.num_agents
        kwargs["map_ext"] = map_ext
        kwargs["map"] = map_path
        kwargs["timestep"] = 0.01
        kwargs["model"] = 'MB'
        kwargs["drive_control_mode"] = "acc"
        kwargs["steering_control_mode"] = "angle"

        # Create env
        self.env = gym.make(self.env_id, **kwargs)

        if self.dynamic_friction:
            tpamap_path = str(track_dir / "friction_data" / f"{name}_track_tpamap.csv")
            tpadata_path = str(track_dir / "friction_data" / f"{name}_track_tpadata.json")
            self.tpamap = np.loadtxt(tpamap_path, delimiter=';', skiprows=1)
            with open(tpadata_path) as f:
                self.tpadata = json.load(f)
        else:
            mu = self.mu
            for agent in self.env.sim.agents:
                agent.params['tire_p_dy1'] = mu * 0.9
                agent.params['tire_p_dx1'] = mu

        # Optional: disable early termination if supported
        self.env.unwrapped._check_done = lambda: (False, [])

        agent = self.env.sim.agents[0]
        print([k for k in dir(agent) if "mu" in k.lower() or "fric" in k.lower()])


        # Disable wall collision handling (iTTC) in multibody fork
        for agent in self.env.sim.agents:
            def _no_ttc(scan, a=agent):
                a.in_collision = False
                return False

            agent.check_ttc = _no_ttc

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        poses: Optional[np.ndarray] = None,
    ) -> Tuple[ObsDict, Dict[str, Any]]:
        # Best-effort seeding (old gym APIs vary)
        if seed is not None:
            try:
                self.env.seed(seed)  # type: ignore[attr-defined]
            except Exception:
                pass

        if poses is None:
            initial_states = np.zeros((self.num_agents, 3), dtype=float)
        else:
            p = np.asarray(poses, dtype=float)
            if p.ndim == 1 and p.shape[0] == 3:
                initial_states = p.reshape(1, 3)
            elif p.ndim == 2 and p.shape[1] == 3:
                initial_states = p
            else:
                raise ValueError("poses must have shape (3,) or (N,3) with columns [x, y, yaw].")

        if initial_states.shape[0] != self.num_agents:
            raise ValueError(
                f"poses has {initial_states.shape[0]} rows but env was created with num_agents={self.num_agents}."
            )

        obs, _reward, _done, info = self.env.reset(initial_states)
        return self._standardize_obs(obs), info

    def step(self, action: Action) -> Tuple[ObsDict, float, bool, bool, Dict[str, Any]]:
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape[0] != 2:
            raise ValueError("Expected action shape (2,) = [steerpos, accel]")

        steerpos = float(a[0])
        accel = float(a[1])

        action_env = np.array([[steerpos, accel]], dtype=float)

        for i in range(self.n_simulation_steps):
            obs, reward, done, info = self.env.step(action_env)

        if self.dynamic_friction:
            pos = np.array([obs["poses_x"][0], obs["poses_y"][0]])
            min_id = np.argmin(np.linalg.norm(self.tpamap[:, :2] - pos, axis=1))
            mu = self.tpadata[str(min_id)][0]
            for agent in self.env.sim.agents:
                agent.params['tire_p_dy1'] = mu * 0.9
                agent.params['tire_p_dx1'] = mu


        terminated = bool(done)
        truncated = False  # this env does not distinguish truncation
        return self._standardize_obs(obs), float(reward), terminated, truncated, info

    def render(self) -> None:
        mode = getattr(self.cfg.experiment, "render_mode", None)
        if mode in ["human", "human_fast"]:
            self.env.render(mode=mode)
        return

    def add_render_callback(self, callback) -> None:
        # The multibody env calls callbacks with the raw EnvRenderer instance.
        # We wrap it with a tiny proxy that exposes the methods visualize.py expects.
        sim = self

        class _SceneProxy:
            def __init__(self, renderer):
                self._r = renderer

            def render_lines(self, points, color=(255, 0, 0), size=1):
                return sim.render_lines(self._r, points, color=color, size=size)

            def render_closed_lines(self, points, color=(255, 0, 0), size=1):
                return sim.render_closed_lines(self._r, points, color=color, size=size)

            def render_points(self, points, color=(255, 0, 0), size=3):
                return sim.render_points(self._r, points, color=color, size=size)

        self.env.unwrapped.add_render_callback(
            lambda renderer, **kwargs: callback(_SceneProxy(renderer), **kwargs)
        )

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass

    @staticmethod
    def _standardize_obs(obs: Dict[str, Any]) -> ObsDict:
        """
        Convert multibody obs (arrays per agent) -> your single-agent dict.

        Keys you currently rely on in BaseVehicleExperiment:
          - pose_x, pose_y, pose_theta, linear_vel_x
        """
        # agent 0
        x = float(np.asarray(obs["poses_x"])[0])
        y = float(np.asarray(obs["poses_y"])[0])
        yaw = float(np.asarray(obs["poses_theta"])[0])
        v_x = float(np.asarray(obs["linear_vels_x"])[0])

        out: ObsDict = {
            "pose_x": x,
            "pose_y": y,
            "pose_theta": yaw,
            "linear_vel_x": v_x,
        }

        # Optional extras (kept harmless / useful for debugging)
        if "linear_vels_y" in obs:
            out["linear_vel_y"] = float(np.asarray(obs["linear_vels_y"])[0])
        if "ang_vels_z" in obs:
            out["ang_vel_z"] = float(np.asarray(obs["ang_vels_z"])[0])
        if "collisions" in obs:
            out["collision"] = bool(np.asarray(obs["collisions"])[0])

        # Keep raw for debugging without forcing the rest of the code to use it
        out["raw"] = obs
        return out

    def _scene_add_2d(self, renderer, points_xy: np.ndarray, mode: int, color=(255, 0, 0)) -> None:
        RENDER_SCALE = 50.0  # must match EnvRenderer.update_map()
        pts = np.asarray(points_xy, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points must have shape (N,2), got {pts.shape}")
        n = int(pts.shape[0])
        if n <= 0:
            return

        # 1) SHIFT to map-world frame
        pts = pts

        # 2) SCALE to renderer units
        pts = pts * RENDER_SCALE

        verts = pts.reshape(-1).tolist()
        cols = list(color) * n

        vlist = renderer.batch.add(
            n,
            mode,
            None,
            ("v2f/stream", verts),
            ("c3B/stream", cols),
        )

        if not hasattr(renderer, "_overlay_vls"):
            renderer._overlay_vls = []
        renderer._overlay_vls.append(vlist)

    def render_lines(self, renderer, points: np.ndarray, color=(255, 0, 0), size: int = 3) -> None:
        gl.glLineWidth(float(size))
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points must have shape (N,2), got {pts.shape}")
        n = pts.shape[0]
        if n < 2:
            return

        # Convert polyline to independent line segments (p0->p1, p1->p2, ...)
        segs = np.empty((2 * (n - 1), 2), dtype=np.float32)
        segs[0::2] = pts[:-1]
        segs[1::2] = pts[1:]

        self._scene_add_2d(renderer, segs, gl.GL_LINES, color)

    def render_closed_lines(self, renderer, points: np.ndarray, color=(255, 0, 0), size: int = 3) -> None:
        gl.glLineWidth(float(size))
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points must have shape (N,2), got {pts.shape}")
        n = pts.shape[0]
        if n < 2:
            return

        # Add the closing segment too
        segs = np.empty((2 * n, 2), dtype=np.float32)
        segs[0:-2:2] = pts[:-1]
        segs[1:-1:2] = pts[1:]
        segs[-2] = pts[-1]
        segs[-1] = pts[0]

        self._scene_add_2d(renderer, segs, gl.GL_LINES, color)

    def render_points(self, renderer, points: np.ndarray, color=(255, 0, 0), size: int = 3) -> None:
        gl.glPointSize(int(size))
        self._scene_add_2d(renderer, points, gl.GL_POINTS, color)

    def clear_overlays(self, renderer) -> None:
        vls = getattr(renderer, "_overlay_vls", [])
        for vl in vls:
            vl.delete()
        renderer._overlay_vls = []