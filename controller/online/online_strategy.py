# Copyright (c) 2024, Chair of Embedded Software (Informatik 11) - RWTH Aachen University.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod
from collections import deque
from copy import deepcopy

import numpy as np
import torch

from sigmarl.controllers.helpers import align_single_trajectory, deterministic_leverage_score_sampling, \
    unalign_single_trajectory
from sigmarl.deepc.trajectory import Trajectory, TrajectoryWindowMatrices, TrajectorySetMatrix
from sigmarl.deepc.trajectory_collection import TrajectoryCollection
from sigmarl.deepc.vehicle_state import DPCVehicleState
from sigmarl.deepc.data_processing import compute_state_space_distance, deterministic_norm_sampling, \
    iterative_norm_sampling, rrqr_factorization, random_sampling, compute_distance, fast_iterative_norm_sampling, \
    leverage_score_sampling
from sigmarl.helper_training import Parameters


class OnlineStrategy(ABC):
    """
    Abstract base class for trajectory sampling strategies.

    This class defines the interface for different trajectory sampling approaches
    to be used in trajectory-based control methods like DeePC.
    """

    def __init__(self, agent_idx: int, parameters):
        """
        Initialize the trajectory sampler.

        Args:
            agent_idx (int): Index of the agent this sampler is associated with
            model: Vehicle dynamics model or other model used for sampling
        """
        self.parameters = parameters
        self.agent_idx = agent_idx

    @abstractmethod
    def update(self):
        pass


#TODO restructure code to have less nested if-statements and more functional decomposition
#TODO describe functions and input and outputs of the functions
class OnlineFromParams(OnlineStrategy):
    def __init__(self, agent_idx: int, parameters):
        super().__init__(agent_idx, parameters)
        self.predicted_trajectories = deque(maxlen=self.parameters.deepc_prediction_horizon +
                                                   self.parameters.deepc_initial_trajectory_length)
        self.predicted_state_arr = None
        self.num_replacements = 0
        self.replacement_queue = []

    def append_trajectory(self, trajectory_collection: TrajectoryCollection = None, sampled_indices=None):
        traj_set = trajectory_collection.active_trajectory_set

        past_traj_set_matrix = TrajectorySetMatrix.from_td_single(actions=list(trajectory_collection.live_actions),
                                                                  states=list(trajectory_collection.live_states),
                                                                  matrix_column=True, align=True,
                                                                  parameters=self.parameters,
                                                                  trajectory_set=traj_set,
                                                                  normalize=self.parameters.deepc_normalize_trajectories)

        past_traj = Trajectory(self.parameters, trajectory_set_matrix=past_traj_set_matrix,
                               actions=list(trajectory_collection.live_actions),
                               states=list(trajectory_collection.live_states))

        trajectory_collection.append_trajectory(trajectory=past_traj)

        if self.parameters.deepc_online_sample_set == 'separate':
            if traj_set.dim - self.parameters.deepc_trajectory_set_size <= self.parameters.deepc_online_separate_set_size:
                trajectory_collection.num_replacements += 1
                return

            base_set_size = self.parameters.deepc_trajectory_set_size
            input_matrix = np.vstack(
                (traj_set.past_input[:, base_set_size:], traj_set.future_input[:, base_set_size:]))
            output_matrix = np.vstack(
                (traj_set.past_output[:, base_set_size:], traj_set.future_output[:, base_set_size:]))

            sample_size = self.parameters.deepc_online_separate_set_size

        elif self.parameters.deepc_online_sample_set == 'all':
            sample_size = self.parameters.deepc_trajectory_set_size

            input_matrix = np.vstack(
                (traj_set.past_input, traj_set.future_input))
            output_matrix = np.vstack(
                (traj_set.past_output, traj_set.future_output))

        elif self.parameters.deepc_online_sample_set == 'sampled':
            sample_size = self.parameters.deepc_num_sampled_trajectories
            sampled_indices = np.append(sampled_indices, [self.parameters.deepc_trajectory_set_size])

            input_matrix = np.vstack(
                (traj_set.past_input[:, sampled_indices], traj_set.future_input[:, sampled_indices]))
            output_matrix = np.vstack(
                (traj_set.past_output[:, sampled_indices], traj_set.future_output[:, sampled_indices]))

        if self.parameters.deepc_online_sampling_method == "deterministic_leverage_score":
            selected_indices = deterministic_leverage_score_sampling(input_matrix, output_matrix,
                                                                     sample_size,
                                                                     return_indices=True)
        elif self.parameters.deepc_online_sampling_method == "leverage_score":
            selected_indices = leverage_score_sampling(input_matrix, output_matrix,
                                                       sample_size,
                                                       return_indices=True)
        elif self.parameters.deepc_online_sampling_method == "rrqr":
            selected_indices = rrqr_factorization(input_matrix, output_matrix,
                                                  sample_size,
                                                  return_indices=True)
        elif self.parameters.deepc_online_sampling_method == "random":
            selected_indices = random_sampling(input_matrix, output_matrix,
                                               sample_size, return_indices=True,
                                               seed=self.parameters.random_seed)
        elif self.parameters.deepc_online_sampling_method == "deterministic_norm":
            selected_indices = deterministic_norm_sampling(input_matrix, output_matrix,
                                                           sample_size,
                                                           return_indices=True)
        elif self.parameters.deepc_online_sampling_method == "iterative_norm":
            selected_indices = iterative_norm_sampling(input_matrix, output_matrix,
                                                       sample_size,
                                                       return_indices=True)
        elif self.parameters.deepc_online_sampling_method == "fast_iterative_norm":
            selected_indices = fast_iterative_norm_sampling(input_matrix, output_matrix,
                                                            sample_size,
                                                            return_indices=True)
        else:
            raise ValueError(f"Unknown sampling method {self.parameters.deepc_online_sampling_method}")

        selected_indices = np.sort(selected_indices)

        if self.parameters.deepc_online_sample_set == 'sampled':
            i = 0
            while i < sample_size and selected_indices[i] == i: i += 1

            j = sampled_indices[i]
            selected_indices = np.delete(np.arange(self.parameters.deepc_trajectory_set_size + 1), j)

        elif self.parameters.deepc_online_sample_set == 'separate':
            selected_indices = np.concatenate((np.arange(self.parameters.deepc_trajectory_set_size),
                                               selected_indices + self.parameters.deepc_trajectory_set_size))

        selected_indices = np.sort(selected_indices)
        trajectory_collection.filter(selected_indices)

        if self.parameters.deepc_trajectory_set_size == selected_indices[-1]:
            trajectory_collection.num_replacements += 1

    def update(self, vehicle_state=None, predicted_trajectory=None, sampled_indices=None,
               trajectory_collection: TrajectoryCollection = None,
               slack_values=None):

        for i in reversed(range(len(self.replacement_queue))):
            if self.replacement_queue[i]["i"] > 1:
                self.replacement_queue[i]["i"] -= 1
                continue
            self.append_trajectory(trajectory_collection=trajectory_collection,
                                   sampled_indices=self.replacement_queue[i]["sampled_indices"])
            del self.replacement_queue[i]

        deviation_metric = None

        if self.parameters.deepc_online_detection_method == "slack":
            deviation_metric = detect_slack(slack_values)

        elif self.parameters.deepc_online_detection_method == "prediction_deviation":
            self.predicted_trajectories.append(predicted_trajectory)
            deviation_metric = detect_deviation_error(predicted_trajectory, self.predicted_trajectories,
                                                      self.parameters)

        elif self.parameters.deepc_online_detection_method == "prediction_error":
            curr_vehicle_state = deepcopy(vehicle_state)

            if self.predicted_state_arr is not None:
                deviation_metric = detect_prediction_error(
                    curr_vehicle_state.get_state_arr(self.parameters.deepc_state_vector_len),
                    self.predicted_state_arr, trajectory_collection, self.parameters.deepc_normalize_trajectories)

            if self.parameters.deepc_normalize_trajectories:
                self.predicted_state_arr = unalign_single_trajectory(
                    trajectory_collection.denormalize_trajectory(predicted_trajectory[:, [1]]), vehicle_state)[:, 0]
            else:
                self.predicted_state_arr = unalign_single_trajectory(predicted_trajectory[:, [1]], vehicle_state)[:, 0]

        elif self.parameters.deepc_online_detection_method == "always":
            deviation_metric = 0

        else:
            raise ValueError(f"Unknown detection method {self.parameters.deepc_online_detection_method}")

        if deviation_metric is not None and deviation_metric > self.parameters.deepc_online_update_threshold:
            self.replacement_queue.append({
                "i": self.parameters.deepc_prediction_horizon,
                "sampled_indices": sampled_indices
            })


class SRRQRReplacement(OnlineStrategy):
    def __init__(self, agent_idx: int, parameters):
        super().__init__(agent_idx, parameters)
        self.predicted_trajectories = deque(maxlen=self.parameters.deepc_prediction_horizon +
                                                   self.parameters.deepc_initial_trajectory_length)

        self.replacement_queue = []

    def update(self, predicted_trajectory, sampled_indices, trajectory_collection: TrajectoryCollection, **kwargs):
        traj_set = trajectory_collection.active_trajectory_set

        past_traj_set_matrix = TrajectorySetMatrix.from_td_single(actions=list(trajectory_collection.live_actions),
                                                                  states=list(trajectory_collection.live_states),
                                                                  matrix_column=True, align=True,
                                                                  parameters=self.parameters,
                                                                  trajectory_set=traj_set,
                                                                  normalize=self.parameters.deepc_normalize_trajectories)

        past_traj = Trajectory(self.parameters, trajectory_set_matrix=past_traj_set_matrix,
                               actions=list(trajectory_collection.live_actions),
                               states=list(trajectory_collection.live_states))

        trajectory_collection.append_trajectory(past_traj)
        input_matrix = np.vstack(
            (traj_set.past_input, traj_set.future_input))
        output_matrix = np.vstack(
            (traj_set.past_output, traj_set.future_output))
        all_trajectories = np.vstack((input_matrix, output_matrix))

        k = self.parameters.deepc_trajectory_set_size

        Q, R, p = sRRQR(all_trajectories, f=2.0, type='rank', par=k)

        selected_indices = np.sort(p[:k])

        trajectory_collection.filter(selected_indices)

        if self.parameters.deepc_trajectory_set_size in selected_indices:
            print(f"Inserted trajectory")


class LeverageScoreReplacement(OnlineStrategy):
    def __init__(self, agent_idx: int, parameters):
        super().__init__(agent_idx, parameters)
        self.predicted_trajectories = deque(maxlen=self.parameters.deepc_prediction_horizon +
                                                   self.parameters.deepc_initial_trajectory_length)

        self.replacement_queue = []

    def update(self, predicted_trajectory, sampled_indices, trajectory_collection: TrajectoryCollection, **kwargs):
        traj_set = trajectory_collection.active_trajectory_set

        past_traj_set_matrix = TrajectorySetMatrix.from_td_single(actions=list(trajectory_collection.live_actions),
                                                                  states=list(trajectory_collection.live_states),
                                                                  matrix_column=True, align=True,
                                                                  parameters=self.parameters,
                                                                  trajectory_set=traj_set,
                                                                  normalize=self.parameters.deepc_normalize_trajectories)

        past_traj = Trajectory(self.parameters, trajectory_set_matrix=past_traj_set_matrix,
                               actions=list(trajectory_collection.live_actions),
                               states=list(trajectory_collection.live_states))

        trajectory_collection.append_trajectory(past_traj)
        input_matrix = np.vstack(
            (traj_set.past_input, traj_set.future_input))
        output_matrix = np.vstack(
            (traj_set.past_output, traj_set.future_output))

        selected_indices = deterministic_leverage_score_sampling(input_matrix, output_matrix,
                                                                 self.parameters.deepc_trajectory_set_size,
                                                                 return_indices=True)

        trajectory_collection.filter(selected_indices)

        if self.parameters.deepc_trajectory_set_size in selected_indices:
            print(f"Inserted trajectory")


class OnlineLevOnSlack(OnlineStrategy):
    def __init__(self, agent_idx: int, parameters):
        super().__init__(agent_idx, parameters)
        self.predicted_trajectories = deque(maxlen=self.parameters.deepc_prediction_horizon +
                                                   self.parameters.deepc_initial_trajectory_length)

        self.replacement_queue = []

    def append_trajectory(self, trajectory_collection: TrajectoryCollection = None, ):
        traj_set = trajectory_collection.active_trajectory_set

        past_traj_set_matrix = TrajectorySetMatrix.from_td_single(actions=list(trajectory_collection.live_actions),
                                                                  states=list(trajectory_collection.live_states),
                                                                  matrix_column=True, align=True,
                                                                  parameters=self.parameters,
                                                                  trajectory_set=traj_set,
                                                                  normalize=self.parameters.deepc_normalize_trajectories)

        past_traj = Trajectory(self.parameters, trajectory_set_matrix=past_traj_set_matrix,
                               actions=list(trajectory_collection.live_actions),
                               states=list(trajectory_collection.live_states))

        trajectory_collection.append_trajectory(trajectory=past_traj)
        input_matrix = np.vstack(
            (traj_set.past_input, traj_set.future_input))
        output_matrix = np.vstack(
            (traj_set.past_output, traj_set.future_output))

        selected_indices = deterministic_leverage_score_sampling(input_matrix, output_matrix,
                                                                 self.parameters.deepc_trajectory_set_size,
                                                                 return_indices=True)

        trajectory_collection.filter(selected_indices)

        if self.parameters.deepc_trajectory_set_size in selected_indices:
            print(f"Inserted trajectory")

    def update(self, predicted_trajectory=None, sampled_indices=None,
               trajectory_collection: TrajectoryCollection = None,
               slack_values=None):
        self.predicted_trajectories.append(predicted_trajectory)
        if len(self.predicted_trajectories) < self.parameters.deepc_prediction_horizon:
            return

        for i in reversed(range(len(self.replacement_queue))):
            if self.replacement_queue[i] > 1:
                self.replacement_queue[i] -= 1
                continue
            self.append_trajectory(trajectory_collection)
            del self.replacement_queue[i]

        slack_u, slack_y = slack_values

        magn_u = np.linalg.norm(slack_u)
        magn_y = np.linalg.norm(slack_y)

        combined_magn = np.sqrt(np.sum(slack_u ** 2) + np.sum(slack_y ** 2))

        threshold = self.parameters.deepc_online_update_threshold
        if threshold is None:
            threshold = .1

        if combined_magn < threshold:
            return  # self.parameters.deepc_replacement_prediction_error_threshold:

        self.replacement_queue.append(self.parameters.deepc_prediction_horizon)


class OnlineAddOnSlack(OnlineStrategy):
    def __init__(self, agent_idx: int, parameters):
        super().__init__(agent_idx, parameters)
        self.predicted_trajectories = deque(maxlen=self.parameters.deepc_prediction_horizon +
                                                   self.parameters.deepc_initial_trajectory_length)

        self.replacement_queue = []

    def update(self, predicted_trajectory=None, sampled_indices=None,
               trajectory_collection: TrajectoryCollection = None,
               slack_values=None):
        self.predicted_trajectories.append(predicted_trajectory)
        if len(self.predicted_trajectories) < self.parameters.deepc_prediction_horizon:
            return

        for i in reversed(range(len(self.replacement_queue))):
            if self.replacement_queue[i] > 1:
                self.replacement_queue[i] -= 1
                continue
            trajectory_collection.append_trajectory()
            del self.replacement_queue[i]

        slack_u, slack_y = slack_values

        magn_u = np.linalg.norm(slack_u)
        magn_y = np.linalg.norm(slack_y)

        combined_magn = np.sqrt(np.sum(slack_u ** 2) + np.sum(slack_y ** 2))

        threshold = self.parameters.deepc_online_update_threshold
        if threshold is None:
            threshold = .1

        if combined_magn < threshold:
            return  # self.parameters.deepc_replacement_prediction_error_threshold:

        print(f"Adding new trajectory")
        self.replacement_queue.append(self.parameters.deepc_prediction_horizon)


class OnlinePredictionErrorReplacement(OnlineStrategy):
    def __init__(self, agent_idx: int, parameters):
        super().__init__(agent_idx, parameters)
        self.predicted_trajectories = deque(maxlen=self.parameters.deepc_prediction_horizon +
                                                   self.parameters.deepc_initial_trajectory_length)

        self.replacement_queue = []

    def update(self, predicted_trajectory=None, sampled_indices=None,
               trajectory_collection: TrajectoryCollection = None,
               slack_values=None):
        self.predicted_trajectories.append(predicted_trajectory)
        if len(self.predicted_trajectories) < self.parameters.deepc_prediction_horizon:
            return

        for i in reversed(range(len(self.replacement_queue))):
            if self.replacement_queue[i][0] > 1:
                self.replacement_queue[i][0] -= 1
                continue
            trajectory_collection.replace_trajectory(self.replacement_queue[i][1])
            del self.replacement_queue[i]

        last_predicted_trajectory = np.delete(self.predicted_trajectories[-2], 0, 1)
        last_predicted_trajectory = align_single_trajectory(last_predicted_trajectory,
                                                            DPCVehicleState.from_arr(last_predicted_trajectory[:, 0]))
        predicted_trajectory = np.delete(predicted_trajectory, self.parameters.deepc_prediction_horizon, 1)

        pred_flattened = np.matrix.flatten(predicted_trajectory, order='F')

        last_pred_flattened = np.array([np.matrix.flatten(last_predicted_trajectory, order='F')]).transpose()

        distances = compute_distance(pred_flattened, last_pred_flattened)

        threshold = self.parameters.deepc_online_update_threshold
        if threshold is None:
            threshold = .1

        if distances.max() < threshold:
            return  # self.parameters.deepc_replacement_prediction_error_threshold:

        nearest_trajectory_idx = sampled_indices[0]

        nearest_traj = trajectory_collection.get_trajectory_by_idx(nearest_trajectory_idx)

        if nearest_traj.age < 10:
            return

        # past_traj = TrajectorySetMatrix.from_td_single(actions=trajectory_collection.live_actions,
        #                                                states=trajectory_collection.live_states,
        #                                                matrix_column=True, align=True, parameters=self.parameters,
        #                                                trajectory_set=trajectory_collection.get_trajectory_set(),
        #                                                normalize=self.parameters.deepc_normalize_trajectory_set)

        print(f"Enqueue trajectory replacement {nearest_trajectory_idx}")
        self.replacement_queue.append((self.parameters.deepc_prediction_horizon, nearest_trajectory_idx))


def detect_prediction_error(vehicle_state_arr, predicted_state_arr, trajectory_collection: TrajectoryCollection,
                            normalize):

    if normalize:
        normalized = trajectory_collection.normalize_trajectory(np.hstack((vehicle_state_arr[:, np.newaxis],
                                                                           predicted_state_arr[:, np.newaxis])))
        vehicle_state_arr = normalized[:, 0]
        predicted_state_arr = normalized[:, 1]

    distance = np.linalg.norm(vehicle_state_arr - predicted_state_arr)

    return distance


def detect_deviation_error(predicted_trajectory, predicted_trajectories, parameters):
    if len(predicted_trajectories) < 2:
        return False
    last_predicted_trajectory = np.delete(predicted_trajectories[-2], 0, 1)
    last_predicted_trajectory = align_single_trajectory(last_predicted_trajectory,
                                                        DPCVehicleState.from_arr(last_predicted_trajectory[:, 0]))
    predicted_trajectory = np.delete(predicted_trajectory, parameters.deepc_prediction_horizon, 1)

    pred_flattened = np.matrix.flatten(predicted_trajectory, order='F')

    last_pred_flattened = np.array([np.matrix.flatten(last_predicted_trajectory, order='F')]).transpose()

    distances = compute_distance(pred_flattened, last_pred_flattened)

    return distances.max()


def detect_slack(slack_values):
    slack_u, slack_y = slack_values

    magn_u = np.linalg.norm(slack_u)
    magn_y = np.linalg.norm(slack_y)

    combined_magn = np.sqrt(np.sum(slack_u ** 2) + np.sum(slack_y ** 2))

    return combined_magn
