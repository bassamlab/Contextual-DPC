import itertools
import os
import random
from collections import deque
from typing import List

import cvxpy
import numpy as np
import torch
from sympy.physics.units import acceleration

from sigmarl.constants import AGENTS
from sigmarl.controllers.helpers import align_single_trajectory, deterministic_leverage_score_sampling
from sigmarl.deepc.data_processing import rrqr_factorization, random_sampling, deterministic_norm_sampling, \
    iterative_norm_sampling, leverage_score_sampling
from sigmarl.deepc.trajectory import Trajectory, TrajectorySetMatrix
from sigmarl.deepc.vehicle_state import DPCVehicleState

from sigmarl.scenarios.surface_traction import SurfaceFriction


#TODO restructure code to have less nested if statements and define input outputs
class TrajectoryCollection:

    def __init__(self, parameters, trajectories=None, training_trajectory=None, agent_idx=0, surface_friction_func=None):
        """Initialize the trajectory collector."""
        self.active_trajectory_set: TrajectorySetMatrix = None
        self.parameters = parameters
        self.agent_idx = agent_idx
        self.surface_friction_func = surface_friction_func

        if trajectories is None:
            trajectories = []

        self.trajectories: List[Trajectory] = trajectories

        for t in self.trajectories:
            t.parameters = parameters

        if training_trajectory is None:
            self.training_trajectory = Trajectory(parameters=parameters, training_data=True)
        else:
            self.training_trajectory = training_trajectory
            self.training_trajectory.parameters = parameters
            self.trajectories += training_trajectory.get_all_sub_trajectories()
            if self.parameters.deepc_collect_trajectories:
                self.training_trajectory = Trajectory(parameters=parameters, training_data=True)

        self.live_trajectory = Trajectory(parameters=parameters, training_data=True)

        self.live_states = deque(maxlen=self.parameters.deepc_initial_trajectory_length +
                                        self.parameters.deepc_prediction_horizon)
        self.live_actions = deque(maxlen=self.parameters.deepc_initial_trajectory_length +
                                         self.parameters.deepc_prediction_horizon)

        self.surface_friction = SurfaceFriction(parameters=parameters)

        self.previous_velocity = None
        self.num_collected = 0
        self.num_replacements = 0

    def initialize_trajectory_set(self):
        self.active_trajectory_set = TrajectorySetMatrix.from_trajectory_list(self.parameters, self.trajectories,
                                                                              normalize=False)

        if self.active_trajectory_set.dim > self.parameters.deepc_trajectory_set_size:
            sampling_method = self.parameters.deepc_initial_sampling_method
            if sampling_method is None:
                sampling_method = self.parameters.deepc_online_sampling_method
            if sampling_method == "deterministic_leverage_score":
                selected_indices = deterministic_leverage_score_sampling(
                    np.vstack((self.active_trajectory_set.past_input, self.active_trajectory_set.future_input)),
                    np.vstack((self.active_trajectory_set.past_output, self.active_trajectory_set.future_output)),
                    self.parameters.deepc_trajectory_set_size, return_indices=True)
            elif sampling_method == "leverage_score":
                selected_indices = leverage_score_sampling(
                    np.vstack((self.active_trajectory_set.past_input, self.active_trajectory_set.future_input)),
                    np.vstack((self.active_trajectory_set.past_output, self.active_trajectory_set.future_output)),
                    self.parameters.deepc_trajectory_set_size, return_indices=True)
            elif sampling_method == "rrqr":
                selected_indices = rrqr_factorization(
                    np.vstack((self.active_trajectory_set.past_input, self.active_trajectory_set.future_input)),
                    np.vstack((self.active_trajectory_set.past_output, self.active_trajectory_set.future_output)),
                    self.parameters.deepc_trajectory_set_size, return_indices=True)
            elif sampling_method == "random":
                selected_indices = random_sampling(
                    np.vstack((self.active_trajectory_set.past_input, self.active_trajectory_set.future_input)),
                    np.vstack((self.active_trajectory_set.past_output, self.active_trajectory_set.future_output)),
                    self.parameters.deepc_trajectory_set_size, return_indices=True, seed=self.parameters.random_seed)
            elif sampling_method == "deterministic_norm":
                selected_indices = deterministic_norm_sampling(
                    np.vstack((self.active_trajectory_set.past_input, self.active_trajectory_set.future_input)),
                    np.vstack((self.active_trajectory_set.past_output, self.active_trajectory_set.future_output)),
                    self.parameters.deepc_trajectory_set_size, return_indices=True)
            elif sampling_method == "iterative_norm":
                selected_indices = iterative_norm_sampling(
                    np.vstack((self.active_trajectory_set.past_input, self.active_trajectory_set.future_input)),
                    self.parameters.deepc_trajectory_set_size, return_indices=True)
            else:
                selected_indices = deterministic_leverage_score_sampling(
                    np.vstack((self.active_trajectory_set.past_input, self.active_trajectory_set.future_input)),
                    np.vstack((self.active_trajectory_set.past_output, self.active_trajectory_set.future_output)),
                    self.parameters.deepc_trajectory_set_size, return_indices=True)
                print(f"Unknown initial sampling method: {self.parameters.deepc_initial_sampling_method}, defaulting to DLS")

            selected_indices = np.sort(selected_indices)

            #print(f"[INFO] Selected {len(selected_indices)} from {self.active_trajectory_set.dim} trajectories for initial set")

            self.filter(selected_indices)

        if self.parameters.deepc_normalize_trajectories:
            self.active_trajectory_set.normalize()

            return self.normalize_action
        return None

    def get_trajectory_by_idx(self, idx):
        if self.trajectories[idx].matrix_idx == idx:
            return self.trajectories[idx]

        for t in self.trajectories:
            if t.matrix_idx == idx:
                return t

        return None

    def filter(self, indices):
        self.get_trajectory_set().filter(indices)
        self.trajectories = [self.trajectories[i] for i in indices]
        for i, traj in enumerate(self.trajectories):
            traj.matrix_idx = i

    def get_trajectory_set(self):
        return self.active_trajectory_set

    def normalize_vehicle_state(self, vehicle_state: DPCVehicleState):
        traj = TrajectorySetMatrix(self.parameters,
                                   future_input=vehicle_state.get_action_arr()[:, np.newaxis],
                                   future_output=vehicle_state.get_state_arr(self.parameters.deepc_state_vector_len)[:,
                                                 np.newaxis])
        self.active_trajectory_set.normalize_other_trajectory(traj)
        return DPCVehicleState.from_arr(traj.future_output[:, 0])

    def denormalize_vehicle_state(self, vehicle_state: DPCVehicleState):
        traj = TrajectorySetMatrix(self.parameters,
                                   future_input=vehicle_state.get_action_arr()[:, np.newaxis],
                                   future_output=vehicle_state.get_state_arr(self.parameters.deepc_state_vector_len)[:,
                                                 np.newaxis])
        self.active_trajectory_set.denormalize_other_trajectory(traj)
        return DPCVehicleState.from_arr(traj.future_output[:, 0])

    def normalize_other_trajectory(self, traj: TrajectorySetMatrix):
        self.active_trajectory_set.normalize_other_trajectory(traj)

    def denormalize_action(self, action):
        return self.active_trajectory_set.denormalize_action(action)

    def normalize_action(self, action):
        return self.active_trajectory_set.normalize_action(action)

    def normalize_trajectory(self, trajectory):
        return self.active_trajectory_set.normalize_trajectory(trajectory)

    def denormalize_trajectory(self, trajectory):
        return self.active_trajectory_set.denormalize_trajectory(trajectory)

    def get_initial_trajectory(self, vehicle_state: DPCVehicleState):
        n_ini = self.parameters.deepc_initial_trajectory_length
        n_fut = self.parameters.deepc_prediction_horizon
        states = list(itertools.islice(self.live_states, n_fut, n_fut + n_ini))
        actions = list(itertools.islice(self.live_actions, n_fut, n_fut + n_ini))
        vectors = TrajectorySetMatrix.from_td_single(self.parameters, states, actions,
                                                     alignment_state=vehicle_state, align=True,
                                                     trajectory_set=self.get_trajectory_set(),
                                                     normalize=self.parameters.deepc_normalize_trajectories)

        return vectors

    def add_point_from_tensordict(self, tensordict, action_dict, agent_idx):
        state = DPCVehicleState.from_tensordict(tensordict, agent_idx=agent_idx, surface_friction_func=self.surface_friction_func)
        action = DPCVehicleState.action_dict_to_arr(action_dict, agent_idx=agent_idx)
        self.live_states.append(state)
        self.live_actions.append(action)
        self.num_collected += 1

        self.live_trajectory.add_step(state, action)

        if self.parameters.deepc_collect_trajectories:
            self.training_trajectory.add_step(state, action)

        if (self.num_collected <
                self.parameters.deepc_initial_trajectory_length + self.parameters.deepc_prediction_horizon):
            return

    def replace_trajectory(self, trajectory_idx, trajectory=None):
        if trajectory is None:
            traj_matrix = TrajectorySetMatrix.from_td_single(actions=list(self.live_actions),
                                                             states=list(self.live_states),
                                                             matrix_column=True, align=True, parameters=self.parameters,
                                                             trajectory_set=self.get_trajectory_set(),
                                                             normalize=self.parameters.deepc_normalize_trajectories)

            trajectory = Trajectory(parameters=self.parameters, actions=list(self.live_actions),
                                    states=list(self.live_states), matrix_column=True,
                                    trajectory_set_matrix=traj_matrix)

        self.trajectories.append(trajectory)
        trajectory.matrix_idx = trajectory_idx
        self.active_trajectory_set.replace(trajectory_idx, trajectory)

    def append_trajectory(self, trajectory=None):
        if trajectory is None:
            traj_matrix = TrajectorySetMatrix.from_td_single(actions=list(self.live_actions),
                                                             states=list(self.live_states),
                                                             matrix_column=True, align=True, parameters=self.parameters,
                                                             trajectory_set=self.get_trajectory_set(),
                                                             normalize=self.parameters.deepc_normalize_trajectories)

            trajectory = Trajectory(parameters=self.parameters, actions=list(self.live_actions),
                                    states=list(self.live_states), matrix_column=True,
                                    trajectory_set_matrix=traj_matrix)

        trajectory.matrix_idx = len(self.trajectories)
        self.trajectories.append(trajectory)
        self.active_trajectory_set.append(trajectory.trajectory_set_matrix)

    def update_trajectory_set(self):
        del self.trajectories[random.randint(0, len(self.trajectories) - 1)]
        self.trajectories.append(Trajectory(parameters=self.parameters, states=self.live_states,
                                            actions=self.live_actions))

    def increment_age(self, selected_indices=None):
        if selected_indices is None: selected_indices = range(len(self.trajectories))
        for t in selected_indices:
            self.trajectories[t].age += 1

    def save(self, filepath):
        save_data = {
            'count': len(self.trajectories),
            'trajectories': self.trajectories,
            'training_trajectory': self.training_trajectory,
        }

        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        torch.save(save_data, filepath)

    @classmethod
    def load(cls, filepath, parameters, agent_idx=0) -> 'TrajectoryCollection':
        save_data = torch.load(filepath, weights_only=False)

        trajectories = save_data['trajectories']
        training_trajectory = save_data['training_trajectory']

        return TrajectoryCollection(parameters, trajectories, training_trajectory, agent_idx)
