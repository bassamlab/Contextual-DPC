from experiments.base_experiment import BaseDroneExperiment
import numpy as np
from pybullet import addUserDebugText, addUserDebugLine


#Based on the original file closed_loop_control.py
class CircularTrajectoryExperiment(BaseDroneExperiment):
    def setup_waypoints(self):
        num_drones = self.args.num_drones
        control_freq_hz = self.args.control_freq_hz
        PERIOD = 1
        R = .3
        NUM_WP = control_freq_hz * PERIOD
        TARGET_POS = []
        for j in range(num_drones):
            drone_target_pos = np.zeros((NUM_WP, 3))
            for i in range(NUM_WP):
                t = (i / NUM_WP) * 2 * np.pi
                phase_shift = 2 * np.pi * j / num_drones
                drone_target_pos[i, 0] = R * np.sin(t + phase_shift) + self.INIT_XYZS[j, 0]
                drone_target_pos[i, 1] = R * np.sin(t + phase_shift) * np.cos(t + phase_shift) + self.INIT_XYZS[j, 1]
                drone_target_pos[i, 2] = self.INIT_XYZS[j, 2] + 0.2 * np.sin(2 * (t + phase_shift))
            TARGET_POS.append(drone_target_pos)
        wp_counters = np.array([int((i * NUM_WP / 6) % NUM_WP) for i in range(num_drones)])
        self.TARGET_POS = TARGET_POS
        self.wp_counters = wp_counters
        self.NUM_WP = NUM_WP

    def step_control(self, i, obs, action):
        DEFAULT_CONTROL_FREQ_HZ = self.args.control_freq_hz
        DEFAULT_PLANNER_FREQ_HZ = 25  # You can use self.args.PLANNER_FREQ_HZ if you add it to args
        num_drones = self.args.num_drones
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