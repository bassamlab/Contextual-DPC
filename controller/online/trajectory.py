import os
from copy import deepcopy
from typing import List

import numpy as np
import torch

#This code is related to the data processing scripts in the controllers
#TODO create a general data processing module that is used, make it more generalized for better code reussage
from sigmarl.controllers.helpers import align_trajectory, align_single_trajectory
from sigmarl.deepc.vehicle_state import DPCVehicleState
from sigmarl.helper_training import Parameters
from sigmarl.scenarios.surface_traction import SurfaceFriction


class Trajectory:
    def __init__(self, parameters, states=None, actions=None, training_data=False, matrix_column=False, trajectory_set_matrix=None):
        self.parameters = parameters
        if states is None:
            states = []
        self.states = states
        self.actions = actions

        self.age = 0

        self.training_data = training_data

        if trajectory_set_matrix is not None:
            self.trajectory_set_matrix = trajectory_set_matrix
        elif training_data:
            self.trajectory_set_matrix = None
        else:
            self.trajectory_set_matrix = TrajectorySetMatrix.from_td_single(parameters, states=states,
                                                                            actions=actions,
                                                                            matrix_column=matrix_column)
        self.matrix_idx = 0

    def get_trajectory_set_matrix(self):
        if self.trajectory_set_matrix is None:
            self.trajectory_set_matrix = TrajectorySetMatrix.from_td_single(parameters=self.parameters,
                                                                            states=self.states,
                                                                            actions=self.actions,
                                                                            align=False,
                                                                            normalize=False,
                                                                            matrix_column=False)

        return self.trajectory_set_matrix

    def add_step(self, state, action):
        self.states.append(state)
        if self.actions is None:
            self.actions = np.array([action])
        else:
            self.actions = np.vstack((self.actions, action))

    def set_matrix_idx(self, matrix_idx):
        self.matrix_idx = matrix_idx

    def get_all_sub_trajectories(self, prev_length: int = None, future_length: int = None):
        if prev_length is None: prev_length = self.parameters.deepc_initial_trajectory_length
        if future_length is None: future_length = self.parameters.deepc_prediction_horizon

        num_traj = len(self.states) - (prev_length + future_length) + 1
        sub_trajectories = []

        for start_idx in range(num_traj):
            sub_trajectories.append(Trajectory(self.parameters,
                                               states=self.states[start_idx:start_idx + prev_length + future_length],
                                               actions=self.actions[start_idx:start_idx + prev_length + future_length],
                                               matrix_column=True))

        return sub_trajectories

    def get_all_windows(self, prev_length: int, future_length: int):
        total_windows = len(self.states) - (prev_length + future_length) + 1

        window = None
        for start_idx in range(prev_length, total_windows + prev_length - 1):
            if window is None:
                window = self.get_window(start_idx, prev_length, future_length)
            else:
                window.append(self.get_window(start_idx, prev_length, future_length))

        return window


class TrajectorySetMatrix:
    def __init__(self, parameters, prev_states=None, future_states=None, prev_actions=None, future_actions=None,
                 past_input=None, past_output=None, future_input=None, future_output=None,
                 matrix_column=True, aligned=False, dim=1):
        self.output_std = None
        self.output_mean = None
        self.input_std = None
        self.input_mean = None

        self.dim = dim
        self.parameters = parameters
        self.matrix_column = matrix_column
        self.aligned = aligned
        self.normalized = False

        self.prev_states = prev_states
        self.future_states = future_states
        self.prev_actions = prev_actions
        self.future_actions = future_actions

        self.past_input = past_input
        self.past_output = past_output
        self.future_input = future_input
        self.future_output = future_output

        self.friction_matrix = None

        self.original_set = None

        self.get_friction_matrix()

    @classmethod
    def from_td_single(cls, parameters: Parameters, states=None, actions=None, matrix_column=False, align=True,
                       alignment_state: DPCVehicleState = None, normalize=False, trajectory_set=None):
        prev_states = states[:parameters.deepc_initial_trajectory_length]
        future_states = states[parameters.deepc_initial_trajectory_length:]
        if len(future_states) == 0:
            future_states = None

        prev_actions = actions[:parameters.deepc_initial_trajectory_length]
        future_actions = actions[parameters.deepc_initial_trajectory_length:]
        if len(future_actions) == 0:
            future_actions = None

        cl = cls(parameters=parameters, prev_actions=prev_actions, future_actions=future_actions,
                 prev_states=prev_states, future_states=future_states,
                 matrix_column=matrix_column, dim=1)

        if matrix_column:
            cl.from_td_to_matrix_column()
        else:
            cl.from_td_to_single_trajectory_list(in_place=True)

        if align:
            if alignment_state is None:
                alignment_state = states[parameters.deepc_initial_trajectory_length]
            cl.align(alignment_state)

        if normalize:
            cl.normalize(trajectory_set)

        return cl

    @classmethod
    def from_trajectory_list(cls, parameters, trajectory_list: List[Trajectory], normalize=False):
        past_output_t = []
        future_output_t = []
        past_input_t = []
        future_input_t = []

        prev_states = []
        future_states = []

        for idx, traj in enumerate(trajectory_list):
            traj.matrix_idx = idx
            past_output_t.append(traj.trajectory_set_matrix.past_output)
            future_output_t.append(traj.trajectory_set_matrix.future_output)
            past_input_t.append(traj.trajectory_set_matrix.past_input)
            future_input_t.append(traj.trajectory_set_matrix.future_input)
            prev_states.append(traj.trajectory_set_matrix.prev_states)
            future_states.append(traj.trajectory_set_matrix.future_states)

        past_output = np.hstack(tuple(past_output_t))
        future_output = np.hstack(tuple(future_output_t))
        past_input = np.hstack(tuple(past_input_t))
        future_input = np.hstack(tuple(future_input_t))

        cl = cls(parameters=parameters, past_output=past_output, future_output=future_output,
                 past_input=past_input, future_input=future_input, prev_states=prev_states,
                 future_states=future_states,
                 dim=len(trajectory_list))

        if normalize:
            cl.normalize()

        return cl

    @classmethod
    def as_reference_trajectory(cls, parameters: Parameters, future_output, vehicle_state, align=True,
                                trajectory_set=None, normalize=False):
        cl = cls(parameters=parameters, future_output=future_output, matrix_column=False, dim=1)

        if align:
            cl.align(vehicle_state)

        if normalize:
            cl.normalize(trajectory_set)

        return cl

    def align(self, vehicle_state: DPCVehicleState = None):
        if self.aligned: return
        if self.dim == 1 and self.matrix_column is False:
            if vehicle_state is None:
                if self.past_output is not None:
                    vehicle_state = DPCVehicleState.from_arr(self.past_output[:, -1])
                elif self.future_output is not None:
                    vehicle_state = DPCVehicleState.from_arr(self.future_output[:, 0])
            if self.past_output is not None:
                self.past_output = align_single_trajectory(self.past_output, vehicle_state)
            if self.future_output is not None:
                self.future_output = align_single_trajectory(self.future_output, vehicle_state)
        else:
            past_rows, _ = self.past_output.shape

            combined_outputs = np.vstack((self.past_output, self.future_output))

            aligned_combined = align_trajectory(combined_outputs,
                                                   [DPCVehicleState.from_arr(
                                                       self.past_output[-self.parameters.deepc_state_vector_len:,
                                                       i])
                                                       for i in range(self.past_output.shape[1])])

            self.past_output = aligned_combined[:past_rows, :]
            self.future_output = aligned_combined[past_rows:, :]

        self.aligned = True

    def renormalize(self):
        self.denormalize()
        self.normalize()

    def normalize(self, trajectory_set=None):
        self.original_set = deepcopy(self)

        if self.normalized: return

        if trajectory_set is not None:
            trajectory_set.normalize_other_trajectory(self)
            return

        num_inputs = self.parameters.n_actions
        num_outputs = self.parameters.deepc_state_vector_len

        input_mean = np.zeros(num_inputs)
        input_std = np.ones(num_inputs)
        output_mean = np.zeros(num_outputs)
        output_std = np.ones(num_outputs)

        if self.dim == 1 and self.matrix_column is False:
            output_matrix = None
            if self.future_output is not None and self.past_output is not None:
                output_matrix = np.hstack((self.past_output, self.future_output))
            elif self.past_output is not None:
                output_matrix = self.past_output
            elif self.future_output is not None:
                output_matrix = self.future_output

            input_matrix = None
            if self.future_input is not None and self.past_input is not None:
                input_matrix = np.hstack((self.past_input, self.future_input))
            elif self.past_input is not None:
                input_matrix = self.past_input
            elif self.future_input is not None:
                input_matrix = self.future_input

            if input_matrix is not None:
                for i in range(num_inputs):
                    input_mean[i] = np.mean(input_matrix[i, :])
                    input_std[i] = np.std(input_matrix[i, :])
                    input_std[i] = 1 if input_std[i] == 0 else input_std[i]
                    input_matrix[i, :] = (input_matrix[i, :] - input_mean[i]) / input_std[i]
            if output_matrix is not None:
                for i in range(num_outputs):
                    output_mean[i] = np.mean(output_matrix[i, :])
                    output_std[i] = np.std(output_matrix[i, :])
                    output_std[i] = 1 if output_std[i] == 0 else output_std[i]
                    output_matrix[i, :] = (output_matrix[i, :] - output_mean[i]) / output_std[i]

            if self.future_output is not None and self.past_output is not None:
                self.past_output = output_matrix[:, :self.past_output.shape[1]]
                self.future_output = output_matrix[:, self.future_output.shape[1]:]
            elif self.past_output is not None:
                self.past_output = output_matrix[:, :]
            elif self.future_output is not None:
                self.past_output = output_matrix[:, :]

            if self.future_input is not None and self.past_input is not None:
                self.past_input = input_matrix[:, :self.past_input.shape[1]]
                self.future_input = input_matrix[:, self.future_input.shape[1]:]
            elif self.past_input is not None:
                self.past_input = input_matrix[:, :]
            elif self.future_input is not None:
                self.future_input = input_matrix[:, :]
        else:
            if self.future_output is not None:
                output_matrix = np.vstack((self.past_output, self.future_output))
            else:
                output_matrix = self.past_output

            if self.future_input is not None:
                input_matrix = np.vstack((self.past_input, self.future_input))
            else:
                input_matrix = self.past_input

            for i in range(num_inputs):
                input_mean[i] = np.mean(input_matrix[i::num_inputs, :])
                input_std[i] = np.std(input_matrix[i::num_inputs, :])
                input_std[i] = 1 if input_std[i] == 0 else input_std[i]
                input_matrix[i::num_inputs, :] = (input_matrix[i::num_inputs, :] - input_mean[i]) / input_std[i]
            for i in range(num_outputs):
                output_mean[i] = np.mean(output_matrix[i::num_outputs, :])
                output_std[i] = np.std(output_matrix[i::num_outputs, :])
                output_std[i] = 1 if output_std[i] == 0 else output_std[i]
                output_matrix[i::num_outputs, :] = (output_matrix[i::num_outputs, :] - output_mean[i]) / output_std[i]

            if self.future_output is not None:
                self.past_output = output_matrix[:self.past_output.shape[0], :]
                self.future_output = output_matrix[self.future_output.shape[0]:, :]
            else:
                self.past_output = output_matrix[:, :]

            if self.future_input is not None:
                self.past_input = input_matrix[:self.past_input.shape[0], :]
                self.future_input = input_matrix[self.future_input.shape[0]:, :]
            else:
                self.past_input = input_matrix[:, :]

        self.input_mean = input_mean
        self.input_std = input_std
        self.output_mean = output_mean
        self.output_std = output_std
        self.normalized = True

    def denormalize_other_trajectory(self, traj):
        num_inputs = self.parameters.n_actions
        num_outputs = self.parameters.deepc_state_vector_len

        output_matrix = None
        if traj.future_output is not None and traj.past_output is not None:
            output_matrix = np.hstack((traj.past_output, traj.future_output))
        elif traj.past_output is not None:
            output_matrix = traj.past_output
        elif traj.future_output is not None:
            output_matrix = traj.future_output

        input_matrix = None
        if traj.future_input is not None and traj.past_input is not None:
            input_matrix = np.hstack((traj.past_input, traj.future_input))
        elif traj.past_input is not None:
            input_matrix = traj.past_input
        elif traj.future_input is not None:
            input_matrix = traj.future_input

        if input_matrix is not None:
            for i in range(num_inputs):
                input_matrix[i, :] = (input_matrix[i, :] * self.input_std[i]) + self.input_mean[i]
        if output_matrix is not None:
            for i in range(num_outputs):
                output_matrix[i, :] = (output_matrix[i, :] * self.output_std[i]) + self.output_mean[i]

        if traj.future_output is not None and traj.past_output is not None:
            traj.past_output = output_matrix[:, :traj.past_output.shape[1]]
            traj.future_output = output_matrix[:, traj.future_output.shape[1]:]
        elif traj.past_output is not None:
            traj.past_output = output_matrix[:, :]
        elif traj.future_output is not None:
            traj.past_output = output_matrix[:, :]

        if traj.future_input is not None and traj.past_input is not None:
            traj.past_input = input_matrix[:, :traj.past_input.shape[1]]
            traj.future_input = input_matrix[:, traj.future_input.shape[1]:]
        elif traj.past_input is not None:
            traj.past_input = input_matrix[:, :]
        elif traj.future_input is not None:
            traj.future_input = input_matrix[:, :]

    def normalize_other_trajectory(self, traj):
        num_inputs = self.parameters.n_actions
        num_outputs = self.parameters.deepc_state_vector_len

        output_matrix = None
        if traj.future_output is not None and traj.past_output is not None:
            output_matrix = np.hstack((traj.past_output, traj.future_output))
        elif traj.past_output is not None:
            output_matrix = traj.past_output
        elif traj.future_output is not None:
            output_matrix = traj.future_output

        input_matrix = None
        if traj.future_input is not None and traj.past_input is not None:
            input_matrix = np.hstack((traj.past_input, traj.future_input))
        elif traj.past_input is not None:
            input_matrix = traj.past_input
        elif traj.future_input is not None:
            input_matrix = traj.future_input

        if input_matrix is not None:
            for i in range(num_inputs):
                input_matrix[i, :] = (input_matrix[i, :] - self.input_mean[i]) / self.input_std[i]
        if output_matrix is not None:
            for i in range(num_outputs):
                output_matrix[i, :] = (output_matrix[i, :] - self.output_mean[i]) / self.output_std[i]

        if traj.future_output is not None and traj.past_output is not None:
            traj.past_output = output_matrix[:, :traj.past_output.shape[1]]
            traj.future_output = output_matrix[:, traj.future_output.shape[1]:]
        elif traj.past_output is not None:
            traj.past_output = output_matrix[:, :]
        elif traj.future_output is not None:
            traj.past_output = output_matrix[:, :]

        if traj.future_input is not None and traj.past_input is not None:
            traj.past_input = input_matrix[:, :traj.past_input.shape[1]]
            traj.future_input = input_matrix[:, traj.future_input.shape[1]:]
        elif traj.past_input is not None:
            traj.past_input = input_matrix[:, :]
        elif traj.future_input is not None:
            traj.future_input = input_matrix[:, :]

    def normalize_action(self, action):
        for i in range(self.parameters.n_actions):
            action[i] = (action[i] - self.input_mean[i]) / self.input_std[i]
        return action

    def denormalize_action(self, action):
        for i in range(self.parameters.n_actions):
            action[i] = action[i] * self.input_std[i] + self.input_mean[i]
        return action

    def denormalize_trajectory(self, trajectory):
        for i in range(self.parameters.deepc_state_vector_len):
            trajectory[i, :] = trajectory[i, :] * self.output_std[i] + self.output_mean[i]
        return trajectory

    def normalize_trajectory(self, trajectory):
        for i in range(self.parameters.deepc_state_vector_len):
            trajectory[i, :] = trajectory[i, :] * self.output_std[i] + self.output_mean[i]
        return trajectory

    def denormalize(self):
        self.past_output = self.original_set.past_output
        self.future_output = self.original_set.future_output
        self.past_input = self.original_set.past_input
        self.future_input = self.original_set.future_input

        self.normalized = False

    def get_friction_matrix(self):

        if self.friction_matrix is not None or (self.prev_states is None and self.future_states is None):
            return self.friction_matrix

        if self.dim == 1:
            frictions = []

            if self.prev_states is not None:
                frictions.extend([state.friction_coefficient for state in self.prev_states])
            if self.future_states is not None:
                frictions.extend([state.friction_coefficient for state in self.future_states])

            self.friction_matrix = np.array(frictions)
            if self.matrix_column:
                self.friction_matrix = self.friction_matrix.reshape(-1, 1)

        else:
            frictions = []

            if self.prev_states is not None:
                frictions.append(np.array(
                    [[state.friction_coefficient for state in state_window] for state_window in self.prev_states]))
            if self.future_states is not None:
                frictions.append(np.array(
                    [[state.friction_coefficient for state in state_window] for state_window in self.future_states]))

            self.friction_matrix = np.hstack(tuple(frictions)).T

        return self.friction_matrix

    def from_td_to_single_trajectory_list(self, in_place=False):
        n_s = self.parameters.deepc_state_vector_len

        past_input = np.transpose(self.prev_actions)
        past_output = np.transpose(np.array([s.get_state_arr(dim=n_s) for s in self.prev_states]))

        future_output = None
        future_input = None
        if self.future_states is not None:
            future_output = np.transpose(np.array([s.get_state_arr(dim=n_s) for s in self.future_states]))
        if self.future_actions is not None:
            future_input = np.transpose(self.future_actions)

        if in_place:
            self.past_input = past_input
            self.past_output = past_output
            self.future_input = future_input
            self.future_output = future_output

        return past_input, past_output, future_input, future_output

    def from_single_to_matrix_columns(self, in_place=False):
        n_a = self.parameters.n_actions
        n_s = self.parameters.deepc_state_vector_len

        len_ini = self.parameters.deepc_initial_trajectory_length
        len_fut = self.parameters.deepc_prediction_horizon

        past_input_matrix = np.zeros((len_ini * n_a, 1))
        future_input_matrix = np.zeros((len_fut * n_a, 1))
        past_output_matrix = np.zeros((len_ini * n_s, 1))
        future_output_matrix = np.zeros((len_fut * n_s, 1))

        for i in range(self.parameters.n_actions):
            past_input_matrix[i::n_a, 0] = self.past_input[i]
            future_input_matrix[i::n_a, 0] = self.future_input[i]

        for i in range(self.parameters.deepc_state_vector_len):
            past_output_matrix[i::n_s, 0] = self.past_output[i]
            future_output_matrix[i::n_s, 0] = self.future_output[i]

        if in_place:
            self.past_input = past_input_matrix
            self.future_input = future_input_matrix
            self.past_output = past_output_matrix
            self.future_output = future_output_matrix

    def from_td_to_matrix_column(self):
        self.from_td_to_single_trajectory_list(in_place=True)
        self.from_single_to_matrix_columns(in_place=True)

    def from_td_to_matrix(self, prev_actions=None, future_actions=None, prev_states=None, future_states=None):
        past_input_matrix = np.array([])
        future_input_matrix = np.array([])
        past_output_matrix = np.array([])
        future_output_matrix = np.array([])

        num_states = self.parameters.deepc_state_vector_len

        if prev_actions is not None and len(prev_actions) > 0:
            if self.dim == 1:
                past_input_matrix = prev_actions[0].reshape(-1)
            else:
                past_transposed = np.transpose(prev_actions, (1, 2, 0))
                past_input_matrix = past_transposed.reshape(-1, self.dim)

        if future_actions is not None and len(future_actions) > 0:
            if self.dim == 1:
                future_input_matrix = future_actions[0].reshape(-1)
            else:
                future_transposed = np.transpose(future_actions, (1, 2, 0))
                future_input_matrix = future_transposed.reshape(-1, self.dim)

        if prev_states is not None and len(prev_states) > 0:
            if self.dim == 1:
                past_output_matrix = np.array([state.get_state_arr(num_states) for state in prev_states]).reshape(-1)
            else:
                if all(isinstance(traj, list) for traj in prev_states):
                    past = np.array([[state.get_state_arr(num_states) for state in traj] for traj in prev_states])
                    past_transposed = np.transpose(past, (1, 2, 0))
                    past_output_matrix = past_transposed.reshape(-1, self.dim)
                else:
                    past_output_matrix = np.array([])

        if future_states is not None and len(future_states) > 0:
            if self.dim == 1:
                future_output_matrix = np.array([state.get_state_arr(num_states) for state in future_states]).reshape(
                    -1)
            else:
                if all(isinstance(traj, list) for traj in future_states):
                    future = np.array([[state.get_state_arr(num_states) for state in traj] for traj in future_states])
                    future_transposed = np.transpose(future, (1, 2, 0))
                    future_output_matrix = future_transposed.reshape(-1, self.dim)
                else:
                    future_output_matrix = np.array([])

        return past_input_matrix, future_input_matrix, past_output_matrix, future_output_matrix

    def append(self, other_set):
        if self.original_set is not None:
            self.original_set.append(other_set.original_set)

        if self.dim != 1 and (other_set.dim != 1 or other_set.matrix_column):
            self.past_input = np.hstack((self.past_input, other_set.past_input))
            self.past_output = np.hstack((self.past_output, other_set.past_output))
            self.future_input = np.hstack((self.future_input, other_set.future_input))
            self.future_output = np.hstack((self.future_output, other_set.future_output))
            self.friction_matrix = np.hstack((self.friction_matrix, other_set.friction_matrix))

        self.dim += other_set.dim

        return self

    def filter(self, indices):
        """
        Only keep trajectories (columns) which are in the list indices.
        Filters all matrices if they exist and have dim > 1.

        Args:
            indices: List of column indices to keep
        """
        if self.dim <= 1:
            return

        if self.original_set is not None:
            self.original_set.filter(indices)

        indices = np.sort(np.array(indices))

        if self.past_input is not None and self.past_input.shape[1] > 1:
            self.past_input = self.past_input[:, indices]

        if self.past_output is not None and self.past_output.shape[1] > 1:
            self.past_output = self.past_output[:, indices]

        if self.future_input is not None and self.future_input.shape[1] > 1:
            self.future_input = self.future_input[:, indices]

        if self.future_output is not None and self.future_output.shape[1] > 1:
            self.future_output = self.future_output[:, indices]

        if self.friction_matrix is not None and self.friction_matrix.shape[1] > 1:
            self.friction_matrix = self.friction_matrix[:, indices]

        self.dim = len(indices)

    def replace(self, idx, other_set):
        assert other_set.dim == 1, "Given trajectory is not singular"
        assert self.dim != 1, "Cannot replace column of dim 1 matrix"
        assert idx < self.dim, "Index out of range"

        if other_set.matrix_column:
            self.past_input[:, idx] = other_set.past_input[:, 0]
            self.future_input[:, idx] = other_set.future_input[:, 0]
            self.past_output[:, idx] = other_set.past_output[:, 0]
            self.future_output[:, idx] = other_set.future_output[:, 0]
            self.friction_matrix[:, idx] = other_set.friction_matrix[:, 0]
        else:
            for i in range(self.parameters.n_actions):
                self.past_input[i::self.parameters.n_actions, idx] = other_set.past_input[i]
                self.future_input[i::self.parameters.n_actions, idx] = other_set.future_input[i]

            for i in range(self.parameters.deepc_state_vector_len):
                self.past_output[i::self.parameters.deepc_state_vector_len, idx] = other_set.past_output[i]
                self.future_output[i::self.parameters.deepc_state_vector_len, idx] = other_set.future_output[i]

            self.friction_matrix[:, idx] = other_set.friction_matrix

    def append_old(self, other_window):
        if self.dim == 1 and other_window.dim == 1:
            self.prev_actions = np.array([self.prev_actions, other_window.prev_actions])
            self.future_actions = np.array([self.future_actions, other_window.future_actions])

            self.prev_states = [self.prev_states, other_window.prev_states]
            self.future_states = [self.future_states, other_window.future_states]

        elif self.dim == 1:
            self.prev_actions = np.vstack((np.array([self.prev_actions]), other_window.prev_actions))
            self.future_actions = np.vstack((np.array([self.future_actions]), other_window.future_actions))

            self.prev_states = [self.prev_states] + other_window.prev_states
            self.future_states = [self.future_states] + other_window.future_states
        elif other_window.dim == 1:
            self.prev_actions = np.vstack((self.prev_actions, np.array([other_window.prev_actions])))
            self.future_actions = np.vstack((self.future_actions, np.array([other_window.future_actions])))

            self.prev_states = self.prev_states + [other_window.prev_states]
            self.future_states = self.future_states + [other_window.future_states]
        else:
            self.prev_actions = np.vstack((self.prev_actions, other_window.prev_actions))
            self.future_actions = np.vstack((self.future_actions, other_window.future_actions))

            self.prev_states = self.prev_states + other_window.prev_states
            self.future_states = self.future_states + other_window.future_states

        self.dim += other_window.dim

        return self

    def save(self, filepath):
        """
        Save the trajectory state to a file.

        Args:
            filepath (str): Path where the trajectory state should be saved
        """
        save_data = {
            'prev_tensordicts': self.prev_states,
            'future_tensordicts': self.future_states,
            'prev_actions': self.prev_actions,
            'future_actions': self.future_actions
        }

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        torch.save(save_data, filepath)

    @classmethod
    def load(cls, filepath, parameters):
        """
        Load a trajectory state from a file.

        Args:
            filepath (str): Path to the saved trajectory state file

        Returns:
            TrajectorySetMatrix: A new TrajectoryState object loaded from the file
        """
        save_data = torch.load(filepath, weights_only=False)

        return cls(
            parameters=parameters,
            prev_tensordicts=save_data['prev_tensordicts'],
            future_tensordicts=save_data['future_tensordicts'],
            prev_actions=save_data['prev_actions'],
            future_actions=save_data['future_actions']
        )


class TrajectoryWindowMatrices:
    """A class to store trajectory state information retrieved from a window."""

    def __init__(self, past_input=None, past_output=None, future_input=None, future_output=None):
        self.past_input = past_input
        self.past_output = past_output
        self.future_input = future_input
        self.future_output = future_output

    # def add_point_from_tensordict(self, tensordict, action_dict, agent_idx):
    #
    #     if self.actions.size == 0:
    #         self.actions = np.array([DPCVehicleState.action_dict_to_arr(action_dict, agent_idx=agent_idx)])
    #     else:
    #         # self.actions = np.vstack((self.actions, DPCVehicleState.action_dict_to_arr(action_dict, agent_idx=agent_idx)))
    #         self.actions = np.append(self.actions,
    #                                  np.array([DPCVehicleState.action_dict_to_arr(action_dict, agent_idx=agent_idx)]),
    #                                  axis=0)
    #
    #     self.states.append(DPCVehicleState.from_tensordict(tensordict, agent_idx=agent_idx,
    #                                                        surface_friction=self.surface_friction))

    # def get_window(self, start_idx: int, previous_length: int, future_length: int):
    #     prev_start = start_idx - previous_length + 1
    #     prev_end = start_idx + 1
    #     future_start = start_idx + 1
    #     future_end = start_idx + future_length + 1
    #
    #     prev_agent_states = self.states[prev_start:prev_end]
    #     prev_actions = self.actions[prev_start:prev_end]
    #
    #     if future_length == 0:
    #         return TrajectoryWindow(parameters=self.parameters, prev_states=prev_agent_states, prev_actions=prev_actions)
    #
    #     future_agent_states = self.states[future_start:future_end]
    #     future_actions = self.actions[future_start:future_end]
    #
    #     return TrajectoryWindow(
    #         parameters=self.parameters,
    #         prev_states=prev_agent_states,
    #         future_states=future_agent_states,
    #         prev_actions=prev_actions,
    #         future_actions=future_actions
    #     )

    # def get_initial_window(self):
    #     return self.get_window(len(self.states) - 1, self.parameters.deepc_initial_trajectory_length, 0)

    #
    #
    # def get_metric_of_all_windows(self, length: int, f):
    #     l = length / 2
    #     return [(window, f(window)) for window in self.get_all_windows(length)]

    # def save(self, filepath):
    #     save_data = {
    #         'current_idx': self.current_idx,
    #         'tensordicts': self.states,
    #         'action_dicts': self.actions
    #     }
    #
    #     os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    #
    #     torch.save(save_data, filepath)
    #
    # @classmethod
    # def load(cls, filepath):
    #     save_data = torch.load(filepath, weights_only=False)
    #
    #     trajectory = cls()
    #
    #     trajectory.current_idx = save_data['current_idx']
    #     trajectory.states = save_data['tensordicts']
    #     trajectory.actions = save_data['action_dicts']
    #
    #     return trajectory

        # num_inputs = self.parameters.n_actions
        # num_outputs = self.parameters.deepc_state_vector_len
        #
        # if self.dim == 1:
        #     if self.future_output is not None:
        #         output_matrix = np.hstack((self.past_output, self.future_output))
        #     else:
        #         output_matrix = self.past_output
        #
        #     if self.future_input is not None:
        #         input_matrix = np.hstack((self.past_input, self.future_input))
        #     else:
        #         input_matrix = self.past_input
        #
        #     for i in range(num_inputs):
        #         input_matrix[i, :] = input_matrix[i, :] * self.input_std[i] + self.input_mean[i]
        #     for i in range(num_outputs):
        #         output_matrix[i, :] = output_matrix[i, :] * self.output_std[i] + self.output_mean[i]
        #
        #     if self.future_output is not None:
        #         self.past_output = output_matrix[:self.past_output.shape[1], :]
        #         self.future_output = output_matrix[self.future_input.shape[1]:, :]
        #     else:
        #         self.past_output = output_matrix[:, :]
        #
        #     if self.future_input is not None:
        #         self.past_input = input_matrix[:self.past_input.shape[1], :]
        #         self.future_input = input_matrix[self.future_input.shape[1]:, :]
        #     else:
        #         self.past_input = input_matrix[:, :]
        # else:
        #     if self.future_output is not None:
        #         output_matrix = np.vstack((self.past_output, self.future_output))
        #     else:
        #         output_matrix = self.past_output
        #
        #     if self.future_input is not None:
        #         input_matrix = np.vstack((self.past_input, self.future_input))
        #     else:
        #         input_matrix = self.past_input
        #
        #     for i in range(num_inputs):
        #         input_matrix[i::num_inputs, :] = input_matrix[i::num_inputs, :] * self.input_std[i] + self.input_mean[i]
        #     for i in range(num_outputs):
        #         output_matrix[i::num_outputs, :] = output_matrix[i::num_outputs, :] * self.output_std[i] + self.output_mean[i]
        #
        #     if self.future_output is not None:
        #         self.past_output = output_matrix[:, :self.past_output.shape[1]]
        #         self.future_output = output_matrix[:, self.future_input.shape[1]:]
        #     else:
        #         self.past_output = output_matrix[:, :]
        #
        #     if self.future_input is not None:
        #         self.past_input = input_matrix[:, :self.past_input.shape[1]]
        #         self.future_input = input_matrix[:, self.future_input.shape[1]:]
        #     else:
        #         self.past_input = input_matrix[:, :]
        #
        # self.normalized = False

"""

    def to_single_trajectory_list(self):
        states = (self.prev_states if self.prev_states is not None else []) + (self.future_states if self.future_states is not None else [])
        past_output_matrix = np.vstack([state.get_state_arr(self.parameters.deepc_state_vector_len) for state in states])

        past_output_matrix = np.transpose(past_output_matrix, (1, 0))

        actions = None
        if self.prev_actions is not None and self.future_actions is not None:
            actions = np.vstack([self.prev_actions, self.future_actions])
        elif self.prev_actions is not None:
            actions = self.prev_actions
        elif self.future_actions is not None:
            actions = self.future_actions

        actions = np.transpose(actions, (1, 0))

        return TrajectoryWindowMatrices(past_output=past_output_matrix, past_input=actions)

"""
