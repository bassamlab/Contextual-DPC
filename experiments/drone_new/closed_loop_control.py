from experiments.base_experiment import BaseDroneExperiment
import numpy as np
from pybullet import addUserDebugText, addUserDebugLine


#Based on the original file closed_loop_control.py
class ClosedLoopControl(BaseDroneExperiment):
    name = "ClosedLoopControl"
    def main_step_control(self, i: int, j: int, obs, action) -> None:
        if True:
            target_rpy, target_thrust = self.position_ctrl[j].computeRPYandThrust(
                control_timestep=self.env.CTRL_TIMESTEP,
                cur_pos=obs[j][0:3],
                cur_quat=obs[j][3:7],
                cur_vel=obs[j][10:13],
                target_pos=self.TARGET_POS[j][self.wp_counters[j], :],
                target_rpy=self.INIT_RPYS[j, :]
            )

            #todo figure out nececity of the else statement bellow
        else:
            print('impossible')
            # roll, pitch, yaw, thrust, pred_x, pred_y, pred_z = self.planner.plan(self.initial_inputs,
            #                                                                      self.initial_outputs)
            # target_rpy[j] = [roll[0], pitch[0], yaw[0]]
            # target_thrust[j] = thrust[0]
            # for t in range(len(pred_x) - 1):
            #     addUserDebugLine(
            #         lineFromXYZ=[pred_x[t], pred_y[t], pred_z[t]],
            #         lineToXYZ=[pred_x[t + 1], pred_y[t + 1], pred_z[t + 1]],
            #         lineColorRGB=[0, 0, 1],
            #         lineWidth=2,
            #         lifeTime=1,
            #         physicsClientId=self.PYB_CLIENT
            #     )

        return target_rpy, target_thrust