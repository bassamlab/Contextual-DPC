from collections import deque

import numpy as np
from matplotlib import pyplot as plt, cm

from controllers.base.deepc import DPC, dpc_data
from controllers.helpers import make_hankel_matrix, make_input_output_matrices, get_nparray_from_matrix
from controllers.drone.drone_data_processing import normalize_drone_data, normalize_drone_trajectory



class DroneDDPC:
    def __init__(self,
                 waypoints,
                 data,
                 config,
                 ):
        self.config = config
        self.waypoints = waypoints
        self.waypoint_counter = 0
        self.last_roll = 0.0
        self.last_pitch = 0.0
        self.last_yaw = 0.0
        self.last_thrust = 40000
        self.initial_inputs = [deque(maxlen=self.config.INITIALIZATION_HORIZON),
                               deque(maxlen=self.config.INITIALIZATION_HORIZON),
                               deque(maxlen=self.config.INITIALIZATION_HORIZON),
                               deque(maxlen=self.config.INITIALIZATION_HORIZON)]
        self.initial_outputs = [deque(maxlen=self.config.INITIALIZATION_HORIZON),
                                deque(maxlen=self.config.INITIALIZATION_HORIZON),
                                deque(maxlen=self.config.INITIALIZATION_HORIZON)]

        full_input_matrix, full_output_matrix = make_input_output_matrices(data, self.config.INITIALIZATION_HORIZON,self.config.PREDICTION_HORIZON, self.config.NUM_INPUTS)
        full_output_matrix = normalize_drone_data(full_output_matrix, self.config.INITIALIZATION_HORIZON, self.config.NUM_OUTPUTS)

        data_matrix = dpc_data(full_input_matrix, full_output_matrix)

        self.dpc = DPC(debug=False, data=data_matrix, config=config, constraint_callback=self.drone_constraints)


    def plan(self, states, reference_trajectory=None):
        self.initial_inputs[0].append(self.last_roll)
        self.initial_inputs[1].append(self.last_pitch)
        self.initial_inputs[2].append(self.last_yaw)
        self.initial_inputs[3].append(self.last_thrust)

        self.initial_outputs[0].append(states[0])
        self.initial_outputs[1].append(states[1])
        self.initial_outputs[2].append(states[2])

        if (len(self.initial_inputs[0]) < self.config.INITIALIZATION_HORIZON):
            self.last_roll, self.last_pitch, self.last_yaw =0.0, 0.0, 0.0
            return self.last_roll, self.last_pitch, self.last_yaw, self.last_thrust

        if reference_trajectory is not None:
            self.reference_trajectory = reference_trajectory
        else:
            self.reference_trajectory = self.calc_ref_traj()

        last_output = states
        initial_outputs_normalized = normalize_drone_trajectory(np.array(self.initial_outputs), last_output)
        reference_trajectory_normalized = normalize_drone_trajectory(np.reshape(self.reference_trajectory, [self.config.NUM_OUTPUTS, self.config.PREDICTION_HORIZON], order='F'), last_output)

        inputs, outputs, trajectory_weights, output_matrix_past, output_matrix_future = self.dpc.solve_dpc_problem(reference_trajectory_normalized, self.initial_inputs, initial_outputs_normalized)

        if (self.config.DEBUG):
            self.debug_plot(reference_trajectory_normalized, self.initial_inputs, initial_outputs_normalized, inputs, outputs, output_matrix_past, output_matrix_future)

        roll = get_nparray_from_matrix(inputs[0,:])
        pitch = get_nparray_from_matrix(inputs[1, :])
        yaw = get_nparray_from_matrix(inputs[2, :])
        thrust = get_nparray_from_matrix(inputs[3, :])

        self.last_roll, self.last_pitch, self.last_yaw, self.last_thrust = roll[0], pitch[0], yaw[0], thrust[0]

        return roll[0], pitch[0], yaw[0], thrust[0]

    def calc_ref_traj(self):
        self.waypoint_counter = self.waypoint_counter + 1 if self.waypoint_counter < (len(self.waypoints) - 1) else 0
        target_position = self.waypoints[self.waypoint_counter]

        reference_trajectory = np.tile(target_position, self.config.PREDICTION_HORIZON)

        return reference_trajectory


    def drone_constraints(self, inputs, outputs):
        """
        Default constraints if no system-specific constraints function is passed.
        This can be as strict or relaxed as needed.
        """
        constraints = []

        return constraints


    def debug_plot(self, reference_trajectory, initial_inputs, initial_outputs, inputs, outputs,
                   output_matrix_past=None, output_matrix_future=None):
        """
        Plots the reference point, initial and final output trajectories in 3D with color gradients
        to show direction. Also overlays past and future trajectory samples from the output matrix.

        output_matrix_past, output_matrix_future: (3*T, N), each column is [x1,y1,z1,x2,y2,z2,...]
        """
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        ref = np.array(reference_trajectory)
        ini = np.array(initial_outputs)
        out = np.array(outputs)

        T_ini = ini.shape[1]
        T_out = out.shape[1]

        # Create a combined colormap from blue to red
        cmap = cm.get_cmap('plasma', T_ini + T_out)
        colors_ini = cmap(np.linspace(0.0, 0.5, T_ini))
        colors_out = cmap(np.linspace(0.5, 1.0, T_out))

        # Plot initial output trajectory with gradient
        for i in range(T_ini - 1):
            ax.plot(ini[0, i:i + 2], ini[1, i:i + 2], ini[2, i:i + 2], color=colors_ini[i])

        # Plot final output trajectory with gradient
        for i in range(T_out - 1):
            ax.plot(out[0, i:i + 2], out[1, i:i + 2], out[2, i:i + 2], color=colors_out[i])

        # Plot reference as a single point
        goal = np.array([ref[0][0], ref[1][0], ref[2][0]])
        ax.scatter(goal[0], goal[1], goal[2], color="black", label="Reference Goal", s=50, marker="x")

        # Plot output_matrix_past (gray lines)
        if output_matrix_past is not None:
            T_p = output_matrix_past.shape[0] // 3
            for i in range(output_matrix_past.shape[1]):
                traj = output_matrix_past[:, i].reshape(T_p, 3)
                ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color='gray', alpha=0.3, linewidth=0.8)

        # Plot output_matrix_future (light blue lines)
        if output_matrix_future is not None:
            T_f = output_matrix_future.shape[0] // 3
            for i in range(output_matrix_future.shape[1]):
                traj = output_matrix_future[:, i].reshape(T_f, 3)
                ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color='skyblue', alpha=0.3, linewidth=0.8)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("Trajectory with Direction, Reference, and Output Matrix Samples")
        ax.legend()
        plt.tight_layout()
        plt.show()