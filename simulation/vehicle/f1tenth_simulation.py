from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Callable
import numpy as np
import gymnasium as gym
from omegaconf import DictConfig

from .vehicle_simulation import VehicleSimulation, ObsDict, Action  # import your interface


class F1TenthSimulation(VehicleSimulation):
    """
    Adapter for the *current* F1TENTH gymnasium env you use in BaseVehicleExperiment:
      gym.make("f1tenth_gym:f1tenth-v0", config={...})

    Standardizes:
      - obs: returns single-agent dict (agent_0 if present)
      - action: accepts [steerpos, accel] and converts to env [[steerv, accel]]
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg

        name = str(cfg.experiment.track.name)
        root = Path(cfg.experiment.track.root)
        track_dir = (root / name).resolve()

        map_yaml = str(track_dir / f"{name}_map.yaml")



        self.env = None
        self._last_delta = 0.0  # from obs["delta"], used for action conversion

        sim_freq_hz = float(getattr(self.cfg.experiment, "simulation_freq_hz", 100.0))
        control_freq_hz = float(getattr(self.cfg.experiment, "control_freq_hz", 10.0))
        self.control_every_n_steps = max(1, int(round(sim_freq_hz / control_freq_hz)))

        self.timestep = float(getattr(self.cfg.experiment, "timestep", 0.1))
        self.simulation_timestep = float(getattr(self.cfg.experiment, "simulation_timestep", 0.01))
        self.n_simulation_steps = int(self.timestep / self.simulation_timestep)

        # steering velocity limit (same fallback logic as your BaseVehicleExperiment)
        if hasattr(self.cfg, "controller") and hasattr(self.cfg.controller, "action_interface"):
            self.max_steerv = float(getattr(self.cfg.controller.action_interface, "steerv_max", 1.0))
        else:
            self.max_steerv = float(getattr(self.cfg.experiment.random_policy, "max_steerv", 1.0))

        render_mode = getattr(self.cfg.experiment, "render_mode", None)
        control_input = getattr(self.cfg.experiment, "control_input", "accl")

        self.env = gym.make(
            "f1tenth_gym:f1tenth-v0",
            config={
                "map": name,
                "num_agents": 1,
                "control_input": control_input,
                "observation_config": {"type": "dynamic_state"},
                "timestep": self.timestep,
            },
            render_mode=render_mode,
        )

        # never terminate early (esp. data collection)
        self.env.unwrapped._check_done = lambda: (False, [])
        for agent in self.env.unwrapped.sim.agents:
            # this is the "collision threshold for iTTC to environment" mentioned in base_classes.py
            if hasattr(agent, "ttc_thresh"):
                agent.ttc_thresh = -1.0  # disables iTTC collision intervention

    def reset(self, *, seed: Optional[int] = None, poses: Optional[np.ndarray] = None) -> Tuple[ObsDict, Dict[str, Any]]:
        """
        poses: optional, shape (1,3) -> [[x, y, yaw]]
        """
        options = {}
        if poses is not None:
            options["poses"] = poses

        obs, info = self.env.reset(seed=seed, options=options)

        agent_obs = obs.get("agent_0", obs)
        self._last_delta = float(agent_obs.get("delta", 0.0))
        return agent_obs, info

    def step(self, action: Action) -> Tuple[ObsDict, float, bool, bool, Dict[str, Any]]:
        """
        action: shape (2,) -> [steerpos, accel]
        env expects: [[steerv, accel]]
        """
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape[0] != 2:
            raise ValueError("Expected action shape (2,) = [steerpos, accel]")

        steerpos = float(a[0])
        accel = float(a[1])

        # convert steer position -> steer velocity (same as BaseVehicleExperiment.step_simulation)
        steerv = np.clip((steerpos - self._last_delta) / self.dt_plan, -self.max_steerv, self.max_steerv)

        env_action = np.array([[steerv, accel]], dtype=float)

        for _ in range(self.n_simulation_steps):
            obs, reward, terminated, truncated, info = self.env.step(env_action)

        agent_obs = obs.get("agent_0", obs)
        self._last_delta = float(agent_obs.get("delta", 0.0))
        return agent_obs, float(reward), bool(terminated), bool(truncated), info

    def render(self) -> None:
        if getattr(self.env, "render_mode", None) is None:
            return
        try:
            self.env.render()
        except Exception:
            pass

    def add_render_callback(self, callback: Callable[..., None]) -> None:
        # Only supported in certain render modes
        if getattr(self.env, "render_mode", None) not in {"human", "human_fast"}:
            return

        unwrapped = getattr(self.env, "unwrapped", None)
        if unwrapped is None:
            return

        add_cb = getattr(unwrapped, "add_render_callback", None)
        if add_cb is None:
            return

        try:
            add_cb(callback)
        except Exception:
            # deliberately silent: "do nothing if not supported"
            return

    def close(self) -> None:
        if self.env is not None:
            self.env.close()