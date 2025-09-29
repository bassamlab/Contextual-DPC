import os
import numpy as np
import gymnasium as gym
import time
import matplotlib.pyplot as plt
import pandas as pd
from copy import deepcopy
from f1tenth_gym.envs import F110Env

from controllers.base.dpc import dpc_data
from controllers.vehicle.configs import vehicle_dpc_config
from controllers.vehicle.vehicle_dpc import VehicleDPC
from controllers.vehicle.kinematic_mpc import KineamticMPCPlanner
from controllers.data_processing import read_data, make_input_output_matrices
from scenarios.vehicle.sao_paolo import SaoPaolo
from utils.visualize import render_waypoints, render_local_plan, render_mpc_sol

#TODO create a generalized script that has decomposed the running of experiments in various steps
#this generalized script should be able to perform all tasks: data collectoin, deepc, dpc_pred by usign run configurations
#With functions overides the specific implementatoins can be created
#This way it is more clear which code builds further on other codes and the integration of the data_processing module will be better difined

def main():
    # Configuration
    MEASUREMENT_NOISE = True
    position_std = 0.05
    velocity_std = 0.05
    heading_std = 0.01

    # leverage
    # 50 ->
    # 100 -> 10,000.0
    # 250 -> 100,000.0 # 500 -> 1,000,000.0 # 1000 -> 100,000.0

    RENDER_MODE = "human_fast"
    #RENDER_MODE = None
    NUMBERS_OF_TRAJECTORIES = [25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 991,
                               25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 991, 0]
    LAMBDA_G = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
                0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0]
    SAMPLING = ['contextual', 'contextual', 'contextual', 'contextual', 'contextual', 'contextual', 'contextual',
                'contextual', 'contextual', 'contextual', 'contextual', 'contextual',
                'leverage', 'leverage', 'leverage', 'leverage', 'leverage', 'leverage', 'leverage',
                'leverage', 'leverage', 'leverage', 'leverage', 'leverage' 'mpc']
    #NUMBERS_OF_TRAJECTORIES = [25, 50, 100, 200, 300, 400, 491,#500, 600, 700, 800, 900, 991,
    #                           25, 50, 100, 200, 300, 400, 491, 0]#500, 600, 700, 800, 900, 991, 0]
    #LAMBDA_G = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, #0.1, 0.1, 0.1, 0.1, 0.1,
    #            0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0]#0.1, 0.1, 0.1, 0.1, 0.1, 0]
    #SAMPLING = ['contextual', 'contextual', 'contextual', 'contextual', 'contextual', 'contextual', 'contextual',
                #'contextual', 'contextual', 'contextual', 'contextual', 'contextual',
    #            'leverage', 'leverage', 'leverage', 'leverage', 'leverage', 'leverage', 'leverage', 'mpc']
                #'leverage', 'leverage', 'leverage', 'leverage', 'leverage' 'mpc']
    NUMBERS_OF_TRAJECTORIES = [100, 50, 400, 500]
    LAMBDA_G = [1.1, 1.1, 1.1, 1.1]
    #SAMPLING = ['leverage', 'leverage', 'leverage']
    SAMPLING = ['contextual', 'contextual', 'leverage', 'leverage']
    #NUMBERS_OF_TRAJECTORIES = [0]
    #LAMBDA_G = [0]
    #SAMPLING = ['contextual', 'leverage']
    #SAMPLING = ['mpc']



    assert len(NUMBERS_OF_TRAJECTORIES) == len(LAMBDA_G), "Vectors must have the same length."

    results = {
        "config": [],
        "prediction_errors": [],
        "tracking_errors": [],
        "computation_times": [],
        "trajectories": [],
        "summary": []
    }

    for num_traj, lambda_g, sampling in zip(NUMBERS_OF_TRAJECTORIES, LAMBDA_G, SAMPLING):
        numbers_filenames = [int(''.join(filter(str.isdigit, f))) for f in os.listdir('data/vehicle')
                     if f.startswith('inputs_outputs') and f.endswith('.csv')]
        data = read_data(f'data/vehicle/inputs_outputs{max(numbers_filenames)}.csv')

        plt.plot(data[:,2], data[:, 3])
        plt.show()

        #config = deepc_config_speed()
        config = vehicle_dpc_config()

        # filename = 'inputs_outputs31.csv'
        # data_matrix = dp.read_data('data/' + filename)

        #training_size = floor(0.5 * len(data_matrix))
        #training_size = len(data_matrix)
        #training_size = 500

        #training_input_matrix, training_output_matrix = make_input_output_matrices(data_matrix[:training_size, :],
        #                                                                           config.INITIALIZATION_HORIZON,
        #                                                                           config.PREDICTION_HORIZON)
        #print(training_input_matrix.shape)

        #data = dpc_data(training_input_matrix, training_output_matrix)

        # Track and environment setup
        track = SaoPaolo()

        # Initial conditions
        initial_poses = np.array([[
            track.raceline.xs[0],
            track.raceline.ys[0],
            track.raceline.yaws[0],
        ]])
        # Configure planner
        config.NUM_TRAJ = num_traj
        config.LAMBDA_G = lambda_g
        config.SAMPLING = sampling
        config.LAMBDA_SIGMA = 100





        if sampling == "mpc":
            planner = KineamticMPCPlanner(track=track, debug=False)
        else:
            #planner = DeePCPlanner(track=track, debug=False, data=deepcopy(data), config=config)
            planner = VehicleDPC(track=track, debug=False, data=deepcopy(data), config=config)
        #planner.config.dlk = track.raceline.ss[1] - track.raceline.ss[0]  # Waypoint spacing

        env = None
        env: F110Env = gym.make(
            "f1tenth_gym:f1tenth-v0",
            config={
                "map": track,
                "num_agents": 1,
                "control_input": "accl",
                "observation_config": {"type": "dynamic_state"},
            },
            render_mode=RENDER_MODE,
        )

        if RENDER_MODE in {"human_fast", "human"}:
            env.unwrapped.add_render_callback(lambda scene, **kwargs: render_waypoints(planner, scene))
            env.unwrapped.add_render_callback(lambda scene, **kwargs: render_local_plan(planner, scene))
            env.unwrapped.add_render_callback(lambda scene, **kwargs: render_mpc_sol(planner, scene))

        obs, _ = env.reset(options={"poses": initial_poses})
        done = False
        env.render()

        laptime, i = 0.0, 0
        tracking_error, prediction_error, computation_time, trajectory = [], [], [], []
        position_error, speed_error, yaw_error = [], [], []
        measurement = [[], []]
        reference = [[], []]
        mpc_pred_x = mpc_pred_y = mpc_ref_x = mpc_ref_y = mpc_ref_v = mpc_ref_yaw = None

        while not done and laptime < 120:
            if i % 10 == 0:
                if all(v is not None for v in [mpc_pred_x, mpc_pred_y, mpc_ref_x, mpc_ref_y]):
                    mpc_meas_x = obs["agent_0"]["pose_x"]
                    mpc_meas_y = obs["agent_0"]["pose_y"]
                    mpc_meas_v = obs["agent_0"]["linear_vel_x"]
                    mpc_meas_yaw = obs["agent_0"]["pose_theta"]
                    if mpc_meas_yaw > np.pi:
                        mpc_meas_yaw = (-2 * np.pi) + mpc_meas_yaw
                    elif mpc_meas_yaw < -np.pi:
                        mpc_meas_yaw = (2 * np.pi) + mpc_meas_yaw
                    measurement[0].append(mpc_meas_x)
                    measurement[1].append(mpc_meas_y)
                    reference[0].append(mpc_ref_x)
                    reference[1].append(mpc_ref_y)

                    tracking_error.append(config.Q_K[0,0]*(mpc_ref_x[1] - mpc_meas_x) ** 2 +
                                          config.Q_K[1,1]*(mpc_ref_y[1] - mpc_meas_y) ** 2 +
                                          config.Q_K[2,2]*(mpc_ref_v[1] - mpc_meas_v) ** 2 +
                                          config.Q_K[3,3]*(mpc_ref_yaw[1] - mpc_meas_yaw) ** 2)
                    position_error.append(config.Q_K[0,0]*(mpc_ref_x[1] - mpc_meas_x) ** 2 +
                                          config.Q_K[1,1]*(mpc_ref_y[1] - mpc_meas_y) ** 2)
                    speed_error.append(config.Q_K[2,2]*(mpc_ref_v[1] - mpc_meas_v) ** 2)
                    yaw_error.append(config.Q_K[3,3]*(mpc_ref_yaw[1] - mpc_meas_yaw) ** 2)

                start_time = time.time()
                steerv, accl, mpc_ref_x, mpc_ref_y, mpc_ref_v, mpc_ref_yaw = planner.plan(obs["agent_0"])
                computation_time.append(time.time() - start_time)

            true_obs, timestep, terminated, truncated, _ = env.step(np.array([[steerv, accl]]))
            obs = deepcopy(true_obs)
            if MEASUREMENT_NOISE:
                obs["agent_0"]["pose_x"] += np.random.normal(0.0, position_std)
                obs["agent_0"]["pose_y"] += np.random.normal(0.0, position_std)
                obs["agent_0"]["linear_vel_x"] += np.random.normal(0.0, velocity_std)
                obs["agent_0"]["pose_theta"] += np.random.normal(0.0, heading_std)

            trajectory.append((obs["agent_0"]["pose_x"], obs["agent_0"]["pose_y"]))
            done = terminated or truncated
            laptime += timestep
            env.render()
            i += 1

        # Store results
        results["config"].append({"lambda_g": lambda_g, "num_traj": num_traj})
        results["prediction_errors"].append(prediction_error)
        results["tracking_errors"].append(tracking_error)
        results["computation_times"].append(computation_time)
        results["trajectories"].append(trajectory)
        results["summary"].append({
            "lambda_g": lambda_g,
            "num_traj": num_traj,
            "median_prediction_error": np.median(prediction_error[1:]),
            "median_tracking_error": np.median(tracking_error[1:]),
            "median_computation_time": np.median(computation_time[1:]),
            "max_computation_time": np.max(computation_time[1:])
        })

        #plt.plot(measurement[0], measurement[1])
        #plt.plot(reference[0], reference[1])
        #plt.show()

        # Print summary statistics
        print(f"Sigma g: {lambda_g}, Number of Trajectories: {num_traj}")
        print(f"Sim elapsed time: {laptime:.2f}")
        print(f"Median prediction error: {np.median(prediction_error[1:]):.4f}")
        print(f"Median tracking error: {np.median(tracking_error[1:]):.4f}")
        print(f"Median position error: {np.median(position_error[1:]):.4f}")
        print(f"Median speed error: {np.median(speed_error[1:]):.4f}")
        print(f"Median yaw error: {np.median(yaw_error[1:]):.4f}")
        print(
            f"Median computation time: {np.median(computation_time[1:]):.4f}, "
            f"Max: {np.max(computation_time[1:]):.4f}"
        )
        print()

    # Save summary results to a CSV
    save_summary_to_csv(results["summary"], "summary_results.csv")
    # Ensure the results directory exists
    results_dir = "results_control"
    os.makedirs(results_dir, exist_ok=True)

    # Save detailed results to the results folder
    np.save(os.path.join(results_dir, "detailed_results.npy"), results)
    print(f"Detailed results saved to '{results_dir}/detailed_results.npy'")

    # Save summary results to a CSV
    save_summary_to_csv(results["summary"], os.path.join(results_dir, "summary_results.csv"))

    # Generate visualizations
    plot_trajectories(results["trajectories"], track)
    plot_results_with_annotations(results, SAMPLING)


def save_summary_to_csv(summary, filename):
    """Save summary results to a CSV file."""
    df = pd.DataFrame(summary)
    df.to_csv(filename, index=False)
    print(f"Summary results saved to {filename}")

def plot_trajectories(trajectories, track):
    """Save and plot an example trajectory."""
    plt.figure(figsize=(10, 6))
    i = 0
    for vehicle_trajectory in trajectories:
        vehicle_trajectory = np.array(vehicle_trajectory)
        if i==2:
            plt.plot(vehicle_trajectory[:, 0], vehicle_trajectory[:, 1], label="Cont. Sampl., $n_{s}=100$", color="tab:orange")
        #elif i==13:
        #    plt.plot(vehicle_trajectory[:10000, 0], vehicle_trajectory[:10000, 1], label="No Sampling", color="tab:purple", linestyle="-")

        i = i+1
    plt.plot(track.raceline.xs, track.raceline.ys, label="Reference Trajectory", color="black", linewidth=0.75, linestyle="dashed")
    plt.legend(fontsize=18, loc='upper right')
    plt.xlabel("$x$ Position", fontsize=18)
    plt.ylabel("$y$ Position", fontsize=18)
    plt.tight_layout()
    plt.savefig("example_trajectory.svg")
    plt.close()
    print("Example trajectory plot saved to example_trajectory.svg")


def plot_results_with_annotations(results, sampling):
    """Generate comparison plots for mean tracking error and contextual sampling computation times."""
    configs = results["config"]
    tracking_errors = [np.median(errs) for errs in results["tracking_errors"]]
    computation_times = results["computation_times"]

    contextual_data = []
    leverage_data = []
    mpc_data = []
    contextual_computation_times = []
    mpc_computation_times = []

    for i, config in enumerate(configs):
        if "contextual" in sampling[i]:
            contextual_data.append((config["num_traj"], tracking_errors[i]))
            contextual_computation_times.append(computation_times[i])
        elif "leverage" in sampling[i]:
            leverage_data.append((config["num_traj"], tracking_errors[i]))
        elif "mpc" in sampling[i]:
            mpc_data.append((config["num_traj"], tracking_errors[i]))
            mpc_computation_times.append(computation_times[i])

    # Sort data by number of trajectories
    contextual_data = sorted(contextual_data, key=lambda x: x[0])
    leverage_data = sorted(leverage_data, key=lambda x: x[0])
    mpc_data = sorted(mpc_data, key=lambda x: x[0])
    contextual_computation_times = [np.array(times) for times in contextual_computation_times]
    mpc_computation_times = [np.array(times) for times in mpc_computation_times]

    # Extract x and y values for tracking error plot
    contextual_x, contextual_y = zip(*contextual_data)
    leverage_x, leverage_y = zip(*leverage_data)
    #mpc_x, mpc_y = zip(*mpc_data)

    # Plot mean tracking error comparison
    plt.figure(figsize=(10, 6))
    plt.plot(contextual_x, contextual_y, marker="o", label="Contextual Sampling", color="tab:orange")
    plt.plot(leverage_x, leverage_y, marker="x", label="Leverage Score Sampling", color="tab:blue")
    plt.xlabel("Number of Trajectories", fontsize=18)
    plt.ylabel("Median Tracking Error", fontsize=18)
    plt.grid()
    plt.legend(fontsize=18)
    plt.tight_layout()
    plt.savefig("mean_tracking_error_comparison.svg")
    print("Mean tracking error comparison plot saved as 'mean_tracking_error_comparison.png'")
    plt.close()

    # Plot min, mean, and max computation time for contextual sampling
    contextual_x = [data[0] for data in contextual_data]
    min_times = [np.min(times) for times in contextual_computation_times]
    median_times = [np.median(times) for times in contextual_computation_times]
    max_times = [np.max(times) for times in contextual_computation_times]

    plt.figure(figsize=(10, 6))
    #plt.plot(contextual_x, min_times, marker="o", label="Min Computation Time", color="green")
    plt.plot(contextual_x, median_times, marker="o", label="Median Computation Time", color="blue")
    plt.plot(contextual_x, max_times, marker="x", label="Max Computation Time", color="red")
    plt.xlabel("Number of Trajectories", fontsize=18)
    plt.ylabel("Computation Time (s)", fontsize=18)
    plt.grid()
    plt.legend(fontsize=18)
    plt.tight_layout()
    plt.savefig("contextual_sampling_computation_times.svg")
    print("Contextual sampling computation time plot saved as 'contextual_sampling_computation_times.png'")
    plt.close()

if __name__ == "__main__":
    main()