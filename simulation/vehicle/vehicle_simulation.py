from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Callable

import numpy as np
from numpy.typing import NDArray

ObsDict = Dict[str, Any]
Action = NDArray[np.float64]


class VehicleSimulation(ABC):
    """
    Minimal interface your experiments/controllers use.

    - Obs is your *standardized* single-agent dict (e.g. pose_x, pose_y, pose_theta, linear_vel_x, ...)
    - Action is your standardized vector [steerpos, accel] (shape (2,))
    """

    @abstractmethod
    def reset(self, *, seed: Optional[int] = None) -> Tuple[ObsDict, Dict[str, Any]]:
        """
        Reset the simulation.

        Returns:
            obs: standardized observation dict
            info: backend-provided info dict (may be empty)
        """
        raise NotImplementedError

    @abstractmethod
    def step(self, action: Action) -> Tuple[ObsDict, float, bool, bool, Dict[str, Any]]:
        """
        Step the simulation forward by one simulator timestep.

        Args:
            action: np.ndarray shape (2,) -> [steerpos, accel]

        Returns:
            obs: standardized observation dict
            reward: float
            terminated: bool
            truncated: bool
            info: dict
        """
        raise NotImplementedError

    @abstractmethod
    def render(self) -> None:
        """Optional rendering. No-op if not supported."""
        raise NotImplementedError

    @abstractmethod
    def add_render_callback(self, callback: Callable[..., None]) -> None:
        """
        Register a render callback if supported. If not supported, do nothing.
        """
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Close any resources (render windows, processes, etc.)."""
        raise NotImplementedError