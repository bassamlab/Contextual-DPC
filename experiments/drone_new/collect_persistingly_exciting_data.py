from typing import Any

import numpy as np
from experiments.base_experiment import BaseDroneExperiment
from pybullet import applyExternalForce, getEulerFromQuaternion, getQuaternionFromEuler, LINK_FRAME
from pathlib import Path

class CollectPEData(BaseDroneExperiment):
    """
    Experiment using DSLPIDControl for drone(s) with random spherical reference path.
    Goal is the collect Persitingly Exciting Data.
    """
    def __init__(self, cfg):
        super().__init__(cfg)
        self.data_rows = [] #aditional tracking variable

        #overriding path settings by data collection settings (temporary fix)
        self.cfg.experiments.path_type = self.cfg.collect_data.path_type
        self.cfg.experiments.path_params = self.cfg.collect_data.path_params

    def setup_data_and_planner(self):
        """
        Function is not necessary as this function is used to generate data
        """
        #creating empty storage variables
        self.initial_inputs = [[] for _ in range(4)]
        self.initial_outputs = [[] for _ in range(3)]


    def main_step_control(self, i: int, j: int, obs: Any, action: np.ndarray) -> None:
        # Use position controller for initialization, or direct reference position
        target_rpy, target_thrust = self.position_ctrl[j].computeRPYandThrust(
            control_timestep=self.env.CTRL_TIMESTEP,
            cur_pos=obs[j][0:3],
            cur_quat=obs[j][3:7],
            cur_vel=obs[j][10:13],
            target_pos=self.TARGET_POS[j][self.wp_counters[j], :],
            target_rpy=self.INIT_RPYS[j, :]
        )
        action[j, :] = self.attitude_ctrl[j].computeRPM(
            control_timestep=self.env.CTRL_TIMESTEP,
            cur_quat=obs[j][3:7],
            thrust=target_thrust,
            target_rpy=target_rpy,
        )
        return target_rpy, target_thrust

    def disturbance_step(self, j: int, obs, action):
        if self.cfg.collect_data.NOISE:
            for j in range(self.cfg.experiments.num_drones):
                obs[j][0:3] += np.random.normal(0, self.cfg.collect_data.position_noise, 3)
                current_euler = getEulerFromQuaternion(obs[j][3:7])
                noisy_euler = current_euler + np.random.normal(0, self.cfg.collect_data.orientation_noise, 3)
                obs[j][3:7] = getQuaternionFromEuler(noisy_euler)
                obs[j][10:13] += np.random.normal(0, self.cfg.collect_data.velocity_noise, 3)
        # Add wind if enabled
        if self.cfg.collect_data.WIND:
            for j in range(self.cfg.experiments.num_drones):
                drone_uid = self.env.DRONE_IDS[j]
                Fx = np.random.normal(0, self.cfg.collect_data.wind_std)
                Fy = np.random.normal(0, self.cfg.collect_data.wind_std)
                applyExternalForce(
                    objectUniqueId=drone_uid,
                    linkIndex=-1,
                    forceObj=[Fx, Fy, 0.0],
                    posObj=[0, 0, 0],
                    flags=LINK_FRAME,
                    physicsClientId=self.PYB_CLIENT
                )

    def post_step_control(self, i: int, j: int, obs: Any, action: np.ndarray, target_thrust, target_rpy) -> None:
        super().post_step_control(i, j, obs, action, target_thrust, target_rpy)
        if i % self.control_step_interval == 0:
            timestamp = i * self.env.CTRL_TIMESTEP
            drone_index = j
            input_row = list(map(float, target_rpy)) + [float(target_thrust)]
            output_row = list(map(float, obs[j][0:3]))
            row = [timestamp, drone_index] + input_row + output_row
            self.data_rows.append(row)
            print(f"[DEBUG] Step {i}, Drone {j}: row={row}")

    def end_experiment(self) -> None:
        super().end_experiment()
        folder = Path(self.cfg.collect_data.DataDir)
        folder.mkdir(parents=True, exist_ok=True)
        base_filename = "inputs_outputs"
        extension = ".csv"
        existing_files = list(folder.glob(f"{base_filename}*{extension}"))
        if existing_files:
            existing_numbers = [
                int(f.stem[len(base_filename):]) for f in existing_files
                if f.stem[len(base_filename):].isdigit()
            ]
            counter = max(existing_numbers) + 1
        else:
            counter = 1
        filename = folder / f"{base_filename}{counter}{extension}"

        array = np.array(self.data_rows)
        if self.verbose:
            print(f"[DEBUG] Final array shape: {array.shape}, dtype: {array.dtype}")
            print(f"[DEBUG] First array row: {array[0] if len(array) > 0 else 'EMPTY'}")

        with open(filename, "w") as f:
            # Write the header
            f.write(",".join(self.cfg.collect_data.columns) + "\n")
            # Write the data
            np.savetxt(f, array, delimiter=",")
        if self.verbose:
            print(f"[DEBUG] Saved inputs/outputs with headers to {filename}")


