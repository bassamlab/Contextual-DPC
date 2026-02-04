import numpy as np

from dataset.online_update import get_update_fcn


class OnlineTrajectoryUpdater:
    """
    Collects online (input, output) samples and emits a full trajectory
    once enough samples have been accumulated.

    This class is purely runtime state.
    """

    def __init__(
        self,
        cfg,
    ):
        self.num_inputs = int(cfg.controller.num_inputs)
        self.num_outputs = int(cfg.controller.num_outputs)

        initialization_horizon = cfg.controller.initialization_horizon
        prediction_horizon = cfg.controller.prediction_horizon
        self.trajectory_length = int(initialization_horizon + prediction_horizon)

        update_method = cfg.dataset.online_trajectory_update.method
        seed = cfg.seed
        self.update_fcn = get_update_fcn(update_method)
        self.meta = {"num_seen_trajectories": 0,
                     "rng": np.random.default_rng(seed)}


        self._input_buffer = []
        self._output_buffer = []

    def reset(self) -> None:
        """Clear the buffer (e.g. after reset, collision, teleport)."""
        self._input_buffer.clear()
        self._output_buffer.clear()

    def push_sample(self, control_input: np.ndarray, system_output: np.ndarray) -> None:
        """
        Add one timestep of data.

        Args:
            control_input: shape (num_inputs,)
            system_output: shape (num_outputs,)
        """
        u = np.asarray(control_input, dtype=float).reshape(self.num_inputs)
        y = np.asarray(system_output, dtype=float).reshape(self.num_outputs)

        self._input_buffer.append(u)
        self._output_buffer.append(y)

        if len(self._input_buffer) > self.trajectory_length:
            self._input_buffer.pop(0)
            self._output_buffer.pop(0)

        if self.is_ready():
            self.meta["num_seen_trajectories"] += 1

    def is_ready(self) -> bool:
        """Returns True if a full trajectory is available."""
        return len(self._input_buffer) == self.trajectory_length

    def update(self, dataset) -> None:
        if self.is_ready():
            input_trajectory, output_trajectory = self.get_trajectory()
            self.update_fcn(dataset, input_trajectory, output_trajectory, self.meta)

    def get_trajectory(self):
        """
        Returns:
            input_trajectory:  (num_inputs, trajectory_length)
            output_trajectory: (num_outputs, trajectory_length)
        """
        if not self.is_ready():
            raise RuntimeError("OnlineTrajectoryUpdater is not ready yet")

        input_trajectory = np.stack(self._input_buffer, axis=1)
        output_trajectory = np.stack(self._output_buffer, axis=1)
        return input_trajectory, output_trajectory