from experiments.base_experiment import BaseDroneExperiment
import numpy as np
from pybullet import addUserDebugText, addUserDebugLine


#Based on the original file closed_loop_control.py
class ClosedLoopControl(BaseDroneExperiment):

    def step_control(self, i, obs, action):
        DEFAULT_CONTROL_FREQ_HZ = self.cfg.experiments.control_freq_hz
        DEFAULT_PLANNER_FREQ_HZ = 25  # You can use self.cfg.experiments.PLANNER_FREQ_HZ if you add it to cfg.experiments
        num_drones = self.cfg.experiments.num_drones
        for j in range(num_drones):
            if i % (DEFAULT_CONTROL_FREQ_HZ / DEFAULT_PLANNER_FREQ_HZ) == 0:
                target_rpy = np.zeros((num_drones, 3))
                target_thrust = np.zeros((num_drones,))
                # Use simple position controller for initialization
                if True:
                    target_rpy[j], target_thrust[j] = self.position_ctrl[j].computeRPYandThrust(
                        control_timestep=self.env.CTRL_TIMESTEP,
                        cur_pos=obs[j][0:3],
                        cur_quat=obs[j][3:7],
                        cur_vel=obs[j][10:13],
                        target_pos=self.TARGET_POS[j][self.wp_counters[j], :],
                        target_rpy=self.INIT_RPYS[j, :]
                    )
                else:
                    roll, pitch, yaw, thrust, pred_x, pred_y, pred_z = self.planner.plan(self.initial_inputs, self.initial_outputs)
                    target_rpy[j] = [roll[0], pitch[0], yaw[0]]
                    target_thrust[j] = thrust[0]
                    for t in range(len(pred_x) - 1):
                        addUserDebugLine(
                            lineFromXYZ=[pred_x[t], pred_y[t], pred_z[t]],
                            lineToXYZ=[pred_x[t + 1], pred_y[t + 1], pred_z[t + 1]],
                            lineColorRGB=[0, 0, 1],
                            lineWidth=2,
                            lifeTime=1,
                            physicsClientId=self.PYB_CLIENT
                        )
                action[j, :] = self.attitude_ctrl[j].computeRPM(
                    control_timestep=self.env.CTRL_TIMESTEP,
                    cur_quat=obs[j][3:7],
                    thrust=target_thrust[j],
                    target_rpy=target_rpy[j],
                )
                # Log initial inputs/outputs for planner
                self.initial_inputs[0].append(target_rpy[j][0])
                self.initial_inputs[1].append(target_rpy[j][1])
                self.initial_inputs[2].append(target_rpy[j][2])
                self.initial_inputs[3].append(target_thrust[j])
                self.initial_outputs[0].append(obs[j][0])
                self.initial_outputs[1].append(obs[j][1])
                self.initial_outputs[2].append(obs[j][2])
                # Update waypoints and debug text
                self.wp_counters[j] = self.wp_counters[j] + 1 if self.wp_counters[j] < (self.NUM_WP - 1) else 0
                addUserDebugText(
                    text="X",
                    textPosition=self.TARGET_POS[j][self.wp_counters[j], :],
                    textColorRGB=[1, 0, 0],
                    textSize=1.5,
                    lifeTime=1,
                    physicsClientId=self.PYB_CLIENT
                )