import os
import tracemalloc
from copy import deepcopy
from typing import Union, Any

import torch
import numpy as np
from networkx.algorithms.shortest_paths.generic import shortest_path
from tensordict.nn import TensorDictModule, NormalParamExtractor
from torchrl.data import TensorSpec
from torchrl.envs import VmasEnv
from torchrl.modules import MultiAgentMLP, ProbabilisticActor, TanhNormal

#TODO use deepc implementations
#TODO reformat deepc implentations for more generality and clarity
#TODO potentially create a seperate online_control in the base folder for clarity functional differces -> first need to see difference in implementation

from sigmarl.constants import AGENTS
from sigmarl.controllers.deepc import DeePCPlanner
from sigmarl.controllers.dpc_interface import DPCInterface
from sigmarl.controllers.helpers import plot, unalign_single_trajectory
from sigmarl.controllers.pure_pursuit import PurePursuitPlanner
from sigmarl.deepc.deepc_evaluation import DeePCEvaluation
from sigmarl.deepc.trajectory_generator import TrajectoryGenerator, MapBasedTrajectoryGenerator
from sigmarl.deepc.trajectory_sampler import RandomTrajectorySampler, TestTrajectorySampler, \
    ContextualTrajectorySampler, \
    ContextualRefTrajectorySampler
from sigmarl.deepc.trajectory_collection import TrajectoryCollection
from sigmarl.deepc.trajectory import Trajectory
from tensordict.tensordict import TensorDictBase, TensorDict
from sigmarl.deepc.online_strategy import *

from sigmarl.deepc.vehicle_state import DPCVehicleState
from sigmarl.helper_training import measure_time
from sigmarl.modules.module import Module

from sigmarl.scenarios.road_traffic import ScenarioRoadTraffic
from sigmarl.scenarios.surface_traction import SurfaceFriction


class DecisionMakingModule(Module):
    def __init__(self, env, parameters):
        """
        Initializes the DecisionMakingModule, which is responsible for generating decisions using a neural network policy.
        It also sets up a PPO loss module with an actor-critic architecture and GAE (Generalized Advantage Estimation) for RL optimization.

        Parameters:
        -----------
        env : TransformedEnvCustom
            The environment containing the observation specifications and other scenario parameters.
        mappo : bool, optional
            Flag to indicate whether to use centralised learning in the critic (MAPPO). Default is True.
        """
        super().__init__()

        self.parameters = parameters

        policy_net = torch.nn.Sequential(
            MultiAgentMLP(
                n_agent_inputs=env.observation_spec[self.get_observation_key()].shape[
                    -1
                ],  # n_obs_per_agent
                n_agent_outputs=(
                        2 * env.action_spec.shape[-1]
                ),  # 2 * n_actions_per_agent
                n_agents=env.n_agents,
                centralised=False,  # the policies are decentralised (ie each agent will act from its observation)
                share_params=True,
                # sharing parameters means that agents will all share the same policy, which will allow them to benefit from each other’s experiences, resulting in faster training. On the other hand, it will make them behaviorally homogenous, as they will share the same model
                device=self.parameters.device,
                depth=2,
                num_cells=256,
                activation_class=torch.nn.Tanh,
            ),
            NormalParamExtractor(),
            # this will just separate the last dimension into two outputs: a `loc` and a non-negative `scale``, used as parameters for a normal distribution (mean and standard deviation)
        )

        # print("policy_net:", policy_net, "\n")

        policy_module = TensorDictModule(
            policy_net,
            in_keys=[self.get_observation_key()],
            out_keys=[
                ("agents", "loc"),
                ("agents", "scale"),
            ],  # represents the parameters of the policy distribution for each agent
        )

        # Use a probabilistic actor allows for exploration
        policy = ProbabilisticActor(
            module=policy_module,
            spec=env.unbatched_action_spec,
            in_keys=[("agents", "loc"), ("agents", "scale")],
            out_keys=[env.action_key],
            distribution_class=TanhNormal,
            distribution_kwargs={
                "low": env.unbatched_action_spec[env.action_key].space.low,
                "high": env.unbatched_action_spec[env.action_key].space.high,
            },
            return_log_prob=True,
            log_prob_key=(
                "agents",
                "sample_log_prob",
            ),  # log probability favors numerical stability and gradient calculation
        )  # we'll need the log-prob for the PPO loss

        self.policy = policy

    @classmethod
    def from_env(cls, env, parameters):
        return cls(env, parameters)

    @classmethod
    def from_params(cls, parameters, n_agents):
        scenario = ScenarioRoadTraffic()

        env = VmasEnv(
            scenario=scenario,
            num_envs=1,
            continuous_actions=True,
            max_steps=parameters.max_steps,
            device=parameters.device,
            n_agents=n_agents,
        )

        return cls.from_env(env, parameters)

    def get_observation_key(self):
        return (
            ("agents", "observation")
            if not self.parameters.is_using_prioritized_marl
            else ("agents", "info", "base_observation")
        )


class DeePCDecisionMakingModule():
    """
    Decision making module using DeePC for control.
    Uses Deep Predictive Control to compute control actions based on reference path.
    """

    def __init__(self, env, parameters):
        """
        Initialize the DeePCDecisionMakingModule.
        
        Args:
            env: The environment the agent is operating in
            parameters: Configuration parameters
        """
        super().__init__()
        self.last_action_dict = None
        self.env = env
        self.parameters = parameters
        self.map = env.scenario.map
        self.surface_friction_func = self.env.base_env.scenario_name.get_surface_friction

        # tracemalloc.start()
        # self.snapshot1 = tracemalloc.take_snapshot()

        self.iteration = 1

        max_safe_acc = 1  # m/s^2

        self.acceleration_steps_needed = self.parameters.deepc_target_velocity / (self.parameters.dt * max_safe_acc)

        self.deepc_planners = []
        for agent_idx in range(parameters.n_agents):
            if self.parameters.deepc_evaluate_performance:
                evaluation = DeePCEvaluation(self.parameters, self.env, agent_idx)
                self.env.base_env.scenario_name.lap_callback = evaluation.lap
            else:
                evaluation = None

            reference_trajectory_generator = MapBasedTrajectoryGenerator(agent_idx, env, parameters)

            cls = globals().get(parameters.deepc_sampling_strategy)
            if cls is None:
                raise ValueError(f"Class '{parameters.deepc_sampling_strategy}' not found.")

            trajectory_sampler = cls(agent_idx, parameters, None)

            if self.parameters.deepc_online_updating:
                cls = globals().get(parameters.deepc_online_strategy)
                if cls is None:
                    raise ValueError(f"Class '{parameters.deepc_online_strategy}' not found.")

                online_strategy = cls(agent_idx, parameters)
            else:
                online_strategy = None

            trajectory_collector = TrajectoryCollection.load(self.parameters.deepc_trajectory_data_path,
                                                             self.parameters, agent_idx)
            constraint_callback = trajectory_collector.initialize_trajectory_set()

            if evaluation is not None:
                evaluation.trajectory_collection = trajectory_collector

            planner = DeePCPlanner(self.parameters, env.base_env.scenario_name.world.agents[agent_idx].dynamics,
                                   agent_idx=agent_idx,
                                   constraint_callback=constraint_callback)
            # planner = DPCInterface(self.parameters, env.base_env.scenario_name.world.agents[agent_idx].dynamics,
            #                        agent_idx=agent_idx,
            #                        constraint_callback=constraint_callback)

            self.deepc_planners.append(
                (agent_idx, reference_trajectory_generator, trajectory_sampler, planner, trajectory_collector,
                 online_strategy, evaluation))

    def policy(self, tensordict):
        """
        Compute control actions for all agents using DeePC.
        
        Args:
            tensordict: TensorDict containing observations, states, etc.
        
        Returns:
            TensorDict with control actions (acceleration and steering)
        """
        batch_size = tensordict.batch_size
        n_agents = self.parameters.n_agents
        device = tensordict.device
        actions = torch.zeros(batch_size + (n_agents, 2), device=device)

        for (agent_idx, reference_trajectory_generator, trajectory_sampler, planner, trajectory_collection,
             online_strategy, evaluation) \
                in self.deepc_planners:
            vehicle_state = DPCVehicleState.from_tensordict(tensordict, agent_idx,
                                                            surface_friction_func=self.surface_friction_func)
            if self.last_action_dict is not None:
                trajectory_collection.add_point_from_tensordict(tensordict, self.last_action_dict,
                                                                agent_idx)
            if self.iteration > self.acceleration_steps_needed:
                initial_trajectory = trajectory_collection.get_initial_trajectory(vehicle_state)

                ref_trajectory = reference_trajectory_generator.get_reference_trajectory(vehicle_state, align=True,
                                                                                         trajectory_set=trajectory_collection.get_trajectory_set(),
                                                                                         normalize=self.parameters.deepc_normalize_trajectories)

                sampled_trajectories, sampled_indices = measure_time(trajectory_sampler.sample,
                                                                     initial_trajectory,
                                                                     ref_trajectory,
                                                                     vehicle_state,
                                                                     trajectory_collection
                                                                     )

                if self.parameters.deepc_normalize_trajectories:
                    vehicle_state_x0 = deepcopy(vehicle_state)
                    vehicle_state_x0.x = 0
                    vehicle_state_x0.y = 0
                    vehicle_state_x0.yaw = 0
                    vehicle_state_x0 = trajectory_collection.normalize_vehicle_state(vehicle_state_x0)
                else:
                    vehicle_state_x0 = deepcopy(vehicle_state)
                    vehicle_state_x0.x = 0
                    vehicle_state_x0.y = 0
                    vehicle_state_x0.yaw = 0

                velocity, steer, predicted_trajectory, slack_values, regularization_vector = measure_time(planner.plan,
                                                                                                          vehicle_state_x0,
                                                                                                          ref_trajectory,
                                                                                                          sampled_trajectories,
                                                                                                          initial_trajectory)

                trajectory_collection.increment_age()

                if self.parameters.deepc_online_updating:
                    online_strategy.update(vehicle_state=vehicle_state,
                                           predicted_trajectory=deepcopy(predicted_trajectory),
                                           sampled_indices=deepcopy(sampled_indices),
                                           trajectory_collection=trajectory_collection,
                                           slack_values=slack_values)

                if self.parameters.deepc_evaluate_performance:
                    evaluation.step(self.iteration, vehicle_state=vehicle_state,
                                    predicted_trajectory=deepcopy(predicted_trajectory),
                                    sampled_trajectories=sampled_trajectories, initial_trajectory=initial_trajectory,
                                    reference_trajectory=ref_trajectory, trajectory_collection=trajectory_collection,
                                    sampled_indices=deepcopy(sampled_indices), slack_values=slack_values,
                                    regularization_vector=regularization_vector)

                if self.parameters.deepc_normalize_trajectories:
                    action = trajectory_collection.denormalize_action(np.array([velocity, steer]))
                    velocity, steer = action[0], action[1]

                    ref_trajectory_draw = deepcopy(ref_trajectory)
                    ref_trajectory_draw = unalign_single_trajectory(
                        trajectory_collection.denormalize_trajectory(ref_trajectory_draw), vehicle_state)
                    pred_trajectory_draw = deepcopy(predicted_trajectory)
                    pred_trajectory_draw = unalign_single_trajectory(
                        trajectory_collection.denormalize_trajectory(pred_trajectory_draw), vehicle_state)
                else:
                    ref_trajectory_draw = unalign_single_trajectory(ref_trajectory, vehicle_state)
                    pred_trajectory_draw = unalign_single_trajectory(predicted_trajectory, vehicle_state)

                self.env.base_env.scenario_name.store_decision_module_info(agent_idx,
                                                                           predicted_trajectory=pred_trajectory_draw,
                                                                           reference_trajectory=ref_trajectory_draw,
                                                                           action=[velocity, steer])

                if agent_idx == 0 and self.parameters.deepc_draw_sampled_trajectories:
                    plot(vehicle_state, self.parameters, self.iteration,
                         predicted_trajectory=predicted_trajectory,
                         reference_trajectory=ref_trajectory,
                         initial_trajectory=initial_trajectory,
                         sampled_trajectories=sampled_trajectories,
                         all_trajectories=trajectory_collection.get_trajectory_set())
            else:
                velocity, steer = (self.parameters.deepc_target_velocity *
                                   (self.iteration / self.acceleration_steps_needed), .0)

            if velocity is None or steer is None:
                velocity, steer = 0.0, 0.0

            actions[..., agent_idx, 0] = torch.tensor(velocity, device=device)
            actions[..., agent_idx, 1] = torch.tensor(steer, device=device)

        action_dict = TensorDict({
            "action": actions
        }, batch_size=batch_size, device=device)

        agents_dict = TensorDict({
            "action": actions
        }, batch_size=batch_size + (n_agents,), device=device)

        action_dict.set("agents", agents_dict)

        self.last_action_dict = action_dict

        self.iteration += 1

        # snapshot2 = tracemalloc.take_snapshot()
        # top_stats = snapshot2.compare_to(self.snapshot1, 'lineno')
        # self.snapshot1 = snapshot2
        #
        # with open(os.path.join(self.parameters.deepc_evaluation_folder_path, "memory.log"), "a") as f:
        #     f.write("Iteration: " + str(self.iteration) + "\n")
        #     for stat in top_stats[:10]:
        #         f.write(str(stat) + "\n")
        #         print(stat)
        #     f.write("\n")

        return action_dict

    def finalize(self):
        if self.parameters.deepc_save_final_trajectory_set:
            for agent_idx, _, _, _, trajectory_collection, _, _ in self.deepc_planners:
                trajectory_collection.save(os.path.join(self.parameters.deepc_evaluation_folder_path,
                                                        f"final_trajectories_{agent_idx}.pt"))
        if self.parameters.deepc_evaluate_performance:
            for _, _, _, _, _, _, evaluation in self.deepc_planners:
                evaluation.save()

    @classmethod
    def from_env(cls, env, parameters):
        return cls(env, parameters)

    @classmethod
    def from_params(cls, parameters, n_agents):
        scenario = ScenarioRoadTraffic()

        env = VmasEnv(
            scenario=scenario,
            num_envs=1,
            continuous_actions=True,
            max_steps=parameters.max_steps,
            device=parameters.device,
            n_agents=n_agents,
        )

        return cls.from_env(env, parameters)


class DPCLibDecisionMakingModule():
    """
    Decision making module using DeePC for control.
    Uses Deep Predictive Control to compute control actions based on reference path.
    """

    def __init__(self, env, parameters):
        """
        Initialize the DeePCDecisionMakingModule.

        Args:
            env: The environment the agent is operating in
            parameters: Configuration parameters
        """
        super().__init__()
        self.last_action_dict = None
        self.env = env
        self.parameters = parameters
        self.map = env.scenario.map
        self.surface_friction_func = self.env.base_env.scenario_name.get_surface_friction

        self.iteration = 1

        max_safe_acc = 2  # m/s^2

        self.acceleration_steps_needed = self.parameters.deepc_target_velocity / (self.parameters.dt * max_safe_acc)

        self.deepc_planners = []
        for agent_idx in range(parameters.n_agents):
            if self.parameters.deepc_evaluate_performance:
                evaluation = DeePCEvaluation(self.parameters, self.env, agent_idx)
                self.env.base_env.scenario_name.lap_callback = evaluation.lap
            else:
                evaluation = None

            reference_trajectory_generator = MapBasedTrajectoryGenerator(agent_idx, env, parameters)

            cls = globals().get(parameters.deepc_sampling_strategy)
            if cls is None:
                raise ValueError(f"Class '{parameters.deepc_sampling_strategy}' not found.")

            trajectory_sampler = cls(agent_idx, parameters, None)

            if self.parameters.deepc_online_updating:
                cls = globals().get(parameters.deepc_online_strategy)
                if cls is None:
                    raise ValueError(f"Class '{parameters.deepc_online_strategy}' not found.")

                online_strategy = cls(agent_idx, parameters)
            else:
                online_strategy = None

            trajectory_collector = TrajectoryCollection.load(self.parameters.deepc_trajectory_data_path,
                                                             self.parameters, agent_idx)
            constraint_callback = trajectory_collector.initialize_trajectory_set()

            if evaluation is not None:
                evaluation.trajectory_collection = trajectory_collector

            planner = DPCInterface(self.parameters, env.base_env.scenario_name.world.agents[agent_idx].dynamics,
                                   agent_idx=agent_idx,
                                   constraint_callback=constraint_callback)

            self.deepc_planners.append(
                (agent_idx, reference_trajectory_generator, trajectory_sampler, planner, trajectory_collector,
                 online_strategy, evaluation))

    def policy(self, tensordict):
        """
        Compute control actions for all agents using DeePC.

        Args:
            tensordict: TensorDict containing observations, states, etc.

        Returns:
            TensorDict with control actions (acceleration and steering)
        """
        batch_size = tensordict.batch_size
        n_agents = self.parameters.n_agents
        device = tensordict.device
        actions = torch.zeros(batch_size + (n_agents, 2), device=device)

        for (agent_idx, reference_trajectory_generator, trajectory_sampler, planner, trajectory_collection,
             online_strategy, evaluation) \
                in self.deepc_planners:
            vehicle_state = DPCVehicleState.from_tensordict(tensordict, agent_idx,
                                                            surface_friction_func=self.surface_friction_func)
            if self.last_action_dict is not None:
                trajectory_collection.add_point_from_tensordict(tensordict, self.last_action_dict,
                                                                agent_idx)
            if self.iteration > self.acceleration_steps_needed:
                initial_trajectory = trajectory_collection.get_initial_trajectory(vehicle_state)

                ref_trajectory = reference_trajectory_generator.get_reference_trajectory(vehicle_state, align=True,
                                                                                         trajectory_set=trajectory_collection.get_trajectory_set(),
                                                                                         normalize=self.parameters.deepc_normalize_trajectories)

                sampled_trajectories, sampled_indices = measure_time(trajectory_sampler.sample,
                                                                     initial_trajectory,
                                                                     ref_trajectory,
                                                                     vehicle_state,
                                                                     trajectory_collection
                                                                     )

                if self.parameters.deepc_normalize_trajectories:
                    vehicle_state_x0 = deepcopy(vehicle_state)
                    vehicle_state_x0.x = 0
                    vehicle_state_x0.y = 0
                    vehicle_state_x0.yaw = 0
                    vehicle_state_x0 = trajectory_collection.normalize_vehicle_state(vehicle_state_x0)
                else:
                    vehicle_state_x0 = deepcopy(vehicle_state)
                    vehicle_state_x0.x = 0
                    vehicle_state_x0.y = 0
                    vehicle_state_x0.yaw = 0

                velocity, steer, predicted_trajectory, slack_values, _, _, _, _ = measure_time(planner.plan,
                                                                                               vehicle_state_x0,
                                                                                               ref_trajectory,
                                                                                               sampled_trajectories,
                                                                                               initial_trajectory)

                trajectory_collection.increment_age()

                if self.parameters.deepc_online_updating:
                    online_strategy.update(predicted_trajectory=predicted_trajectory,
                                           sampled_indices=sampled_indices,
                                           trajectory_collection=trajectory_collection,
                                           slack_values=slack_values)

                if self.parameters.deepc_evaluate_performance:
                    evaluation.step(self.iteration, vehicle_state=vehicle_state,
                                    predicted_trajectory=predicted_trajectory,
                                    sampled_trajectories=sampled_trajectories, initial_trajectory=initial_trajectory,
                                    reference_trajectory=ref_trajectory, trajectory_collection=trajectory_collection)

                if self.parameters.deepc_normalize_trajectories:
                    action = trajectory_collection.denormalize_action(np.array([velocity, steer]))
                    velocity, steer = action[0], action[1]

                    velocity = np.clip(AGENTS["min_speed"], AGENTS["max_speed"], velocity)
                    steer = np.clip(-AGENTS["min_steering"], AGENTS["max_steering"], steer)

                    ref_trajectory_draw = deepcopy(ref_trajectory)
                    ref_trajectory_draw = unalign_single_trajectory(
                        trajectory_collection.denormalize_trajectory(ref_trajectory_draw), vehicle_state)
                    pred_trajectory_draw = deepcopy(predicted_trajectory)
                    pred_trajectory_draw = unalign_single_trajectory(
                        trajectory_collection.denormalize_trajectory(pred_trajectory_draw), vehicle_state)
                else:
                    ref_trajectory_draw = unalign_single_trajectory(ref_trajectory, vehicle_state)
                    pred_trajectory_draw = unalign_single_trajectory(predicted_trajectory, vehicle_state)

                self.env.base_env.scenario_name.store_decision_module_info(agent_idx,
                                                                           predicted_trajectory=pred_trajectory_draw,
                                                                           reference_trajectory=ref_trajectory_draw,
                                                                           action=[velocity, steer])

                if agent_idx == 0 and self.parameters.deepc_draw_sampled_trajectories:
                    plot(vehicle_state, self.parameters, self.iteration,
                         predicted_trajectory=predicted_trajectory,
                         reference_trajectory=ref_trajectory,
                         initial_trajectory=initial_trajectory,
                         sampled_trajectories=sampled_trajectories, )
            else:
                velocity, steer = (self.parameters.deepc_target_velocity *
                                   (self.iteration / self.acceleration_steps_needed), .0)

            if velocity is None or steer is None:
                velocity, steer = 0.0, 0.0

            actions[..., agent_idx, 0] = torch.tensor(velocity, device=device)
            actions[..., agent_idx, 1] = torch.tensor(steer, device=device)

        action_dict = TensorDict({
            "action": actions
        }, batch_size=batch_size, device=device)

        agents_dict = TensorDict({
            "action": actions
        }, batch_size=batch_size + (n_agents,), device=device)

        action_dict.set("agents", agents_dict)

        self.last_action_dict = action_dict

        self.iteration += 1

        return action_dict

    def finalize(self):
        if not self.parameters.deepc_evaluate_performance:
            return
        for _, _, _, _, _, _, evaluation in self.deepc_planners:
            evaluation.save()

    @classmethod
    def from_env(cls, env, parameters):
        return cls(env, parameters)

    @classmethod
    def from_params(cls, parameters, n_agents):
        scenario = ScenarioRoadTraffic()

        env = VmasEnv(
            scenario=scenario,
            num_envs=1,
            continuous_actions=True,
            max_steps=parameters.max_steps,
            device=parameters.device,
            n_agents=n_agents,
        )

        return cls.from_env(env, parameters)


class PurePursuitDecisionMakingModule():

    def __init__(self, parameters, env, agent_idx=None):
        super().__init__()

        self.parameters = parameters
        self.agent_idx = agent_idx
        self.env = env

        self.surface_friction_func = self.env.base_env.scenario_name.get_surface_friction

        self.pp_planners = []

        for agent_idx in [agent_idx] if agent_idx is not None else range(self.parameters.n_agents):
            reference_trajectory_generator = MapBasedTrajectoryGenerator(agent_idx, env, parameters)

            planner = PurePursuitPlanner(parameters)

            self.pp_planners.append(
                (agent_idx, reference_trajectory_generator, planner))

    def policy(self, tensordict, override_target_vel=None):
        batch_size = tensordict.batch_size
        n_agents = self.parameters.n_agents
        device = tensordict.device

        actions = torch.zeros(batch_size + (n_agents, 2), device=device)

        for agent_idx, reference_trajectory_generator, planner in self.pp_planners:
            vehicle_state = DPCVehicleState.from_tensordict(tensordict, agent_idx, surface_friction_func=self.surface_friction_func)
            ref_trajectory, nearest_idx = reference_trajectory_generator.get_reference_trajectory(vehicle_state,
                                                                                                  align=False,
                                                                                                  normalize=False,
                                                                                                  override_prediction_horizon=50,
                                                                                                  return_nearest_point_idx=True)

            if override_target_vel is not None:
                ref_trajectory[2, :] = override_target_vel

            velocity, steer, lookahead_point = planner.plan(vehicle_state, ref_trajectory, nearest_idx)

            self.env.base_env.scenario_name.store_decision_module_info(agent_idx,
                                                                       reference_trajectory=ref_trajectory,
                                                                       pp_lookahead_point=lookahead_point)

            if self.agent_idx is not None:
                return velocity, steer

            actions[..., agent_idx, 0] = torch.tensor(velocity, device=self.parameters.device)
            actions[..., agent_idx, 1] = torch.tensor(steer, device=self.parameters.device)

        action_dict = TensorDict({
            "action": actions
        }, batch_size=batch_size, device=device)

        agents_dict = TensorDict({
            "action": actions
        }, batch_size=batch_size + (n_agents,), device=device)

        action_dict.set("agents", agents_dict)

        return action_dict

    @classmethod
    def from_env(cls, env, parameters):
        return cls(env, parameters)

    @classmethod
    def from_params(cls, parameters, n_agents):
        scenario = ScenarioRoadTraffic()

        env = VmasEnv(
            scenario=scenario,
            num_envs=1,
            continuous_actions=True,
            max_steps=parameters.max_steps,
            device=parameters.device,
            n_agents=n_agents,
        )

        return cls.from_env(env, parameters)
