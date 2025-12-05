from experiment.base_drone_experiment import BaseDroneExperiment
import numpy as np
from pybullet import addUserDebugText, addUserDebugLine


#Based on the original file closed_loop_control.py
class ClosedLoopControl(BaseDroneExperiment):
    name = "ClosedLoopControl"
    def main_step_control(self, i: int, j: int, obs, action) -> None:
        target_rpy, target_thrust = self.position_ctrl[j].computeRPYandThrust(
            control_timestep=self.env.CTRL_TIMESTEP,
            cur_pos=obs[j][0:3],
            cur_quat=obs[j][3:7],
            cur_vel=obs[j][10:13],
            target_pos=self.TARGET_POS[j][self.wp_counters[j], :],
            target_rpy=self.INIT_RPYS[j, :]
        )

        return target_rpy, target_thrust