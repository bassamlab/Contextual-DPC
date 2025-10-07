import numpy as np
from experiments.base_experiment import BaseDroneExperiment
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from pybullet import applyExternalForce, getEulerFromQuaternion, getQuaternionFromEuler, LINK_FRAME
from controllers.drone.drone_position_controller import DronePositionController
from controllers.drone.drone_attitude_controller import DroneAttitudeController
from pathlib import Path

class CollectPEData(BaseDroneExperiment):
    """
    Experiment using DSLPIDControl for drone(s) with random spherical reference path.
    Goal is the collect Persitingly Exciting Data.
    """

    # Configurable parameters for noise/wind, can be moved to config if desired
    NOISE = False
    WIND = True
    position_noise = 0.0005
    orientation_noise = 0.002
    velocity_noise = 0.005
    wind_std = 0.01
    DataDir = "data/drone"
    columns = [
        "timestamp", "drone_index",
        "target_roll", "target_pitch", "target_yaw", "target_thrust",
        "pos_x", "pos_y", "pos_z"
    ]

    def __init__(self, cfg):
        super().__init__(cfg)
        self.data_rows = []

    def setup_waypoints(self):
        """
        Generate random spherical reference path for each drone.
        """
        num_drones = self.cfg.experiments.num_drones
        control_freq_hz = self.cfg.experiments.control_freq_hz
        duration_sec = self.cfg.experiments.duration_sec
        self.NUM_WP = int(control_freq_hz * duration_sec)
        self.TARGET_POS = []
        for j in range(num_drones):
            # For demonstration: use same path for all drones. You can randomize per drone if desired.
            path = self.random_spherical_path(duration_sec, control_freq_hz, seed=1234)
            self.TARGET_POS.append(path)
        self.wp_counters = np.array([int((i*self.NUM_WP/6)%self.NUM_WP) for i in range(num_drones)])

    def setup_data_and_planner(self):
        """
        Function is not necessary as this function is used to generate data
        """


    def step_control(self, i, obs, action):
        """
        Main control loop step for DSLPID.
        """
        num_drones = self.cfg.experiments.num_drones
        control_freq_hz = self.cfg.experiments.control_freq_hz
        planner_freq_hz = getattr(self.cfg, "planner_freq_hz", 25)  #todo explore this way of retrieving data
        ctrl_timestep = self.env.CTRL_TIMESTEP
        for j in range(num_drones):
            if i % (control_freq_hz // planner_freq_hz) == 0:
                target_rpy = np.zeros((num_drones, 3))
                target_thrust = np.zeros((num_drones,))
                # Use position controller for initialization, or direct reference position
                target_rpy[j], target_thrust[j] = self.position_ctrl[j].computeRPYandThrust(
                    control_timestep=ctrl_timestep,
                    cur_pos=obs[j][0:3],
                    cur_quat=obs[j][3:7],
                    cur_vel=obs[j][10:13],
                    target_pos=self.TARGET_POS[j][self.wp_counters[j], :],
                    target_rpy=self.INIT_RPYS[j, :]
                )
                action[j, :] = self.attitude_ctrl[j].computeRPM(
                    control_timestep=ctrl_timestep,
                    cur_quat=obs[j][3:7],
                    thrust=target_thrust[j],
                    target_rpy=target_rpy[j],
                )

        # Add noise if enabled
        if self.NOISE:
            for j in range(num_drones):
                obs[j][0:3] += np.random.normal(0, self.position_noise, 3)
                current_euler = getEulerFromQuaternion(obs[j][3:7])
                noisy_euler = current_euler + np.random.normal(0, self.orientation_noise, 3)
                obs[j][3:7] = getQuaternionFromEuler(noisy_euler)
                obs[j][10:13] += np.random.normal(0, self.velocity_noise, 3)
        # Add wind if enabled
        if self.WIND:
            for j in range(num_drones):
                drone_uid = self.env.DRONE_IDS[j]
                Fx = np.random.normal(0, self.wind_std)
                Fy = np.random.normal(0, self.wind_std)
                applyExternalForce(
                    objectUniqueId=drone_uid,
                    linkIndex=-1,
                    forceObj=[Fx, Fy, 0.0],
                    posObj=[0, 0, 0],
                    flags=LINK_FRAME,
                    physicsClientId=self.PYB_CLIENT
                )
        # Update waypoint counters and save output data
        for j in range(num_drones):
            self.wp_counters[j] = self.wp_counters[j] + 1 if self.wp_counters[j] < (self.NUM_WP-1) else 0
            if i % (control_freq_hz // planner_freq_hz) == 0:
                timestamp = i * ctrl_timestep
                drone_index = j
                input_row = list(map(float, target_rpy[j])) + [float(target_thrust[j])]
                output_row = list(map(float, obs[j][0:3]))
                row = [timestamp, drone_index] + input_row + output_row
                self.data_rows.append(row)
                print(f"[DEBUG] Step {i}, Drone {j}: row={row}")

    def end_experiment(self) -> None:
        super().end_experiment()
        folder = Path(self.DataDir)
        folder.mkdir(parents=True, exist_ok=True)
        base_filename = "inputs_outputs"
        extension = ".csv"
        existing_files = list(folder.glob(f"{base_filename}*{extension}"))
        if existing_files:
            existing_numbers = [
                int(f.stem[len(base_filename):]) for f in existing_files
                if f.stem[len(base_filename):].isdigit()
            ]
            counter = max(existing_numbers) + 1
        else:
            counter = 1
        filename = folder / f"{base_filename}{counter}{extension}"

        array = np.array(self.data_rows)
        if self.verbose:
            print(f"[DEBUG] Final array shape: {array.shape}, dtype: {array.dtype}")
            print(f"[DEBUG] First array row: {array[0] if len(array) > 0 else 'EMPTY'}")

        with open(filename, "w") as f:
            # Write the header
            f.write(",".join(self.columns) + "\n")
            # Write the data
            np.savetxt(f, array, delimiter=",")
        if self.verbose:
            print(f"[DEBUG] Saved inputs/outputs with headers to {filename}")

    @staticmethod
    def random_spherical_path(duration_sec, ctrl_freq, center=(0.0, -0.3, 0.6), radius=0.10, surf_speed=1.5, tau=1.0, sigma=0.2, z_min=0.1, z_max=None, seed=None):
        """
        Returns ref_pos [N,3] on the sphere centered at `center` with radius `radius`.
        """
        rng = np.random.default_rng(seed)
        dt = 1.0/ctrl_freq
        N  = int(duration_sec*ctrl_freq)
        n = np.array([0.0, 0.0, 1.0])
        w = np.zeros(3)
        omega = surf_speed / max(1e-9, radius)
        def tangent(a, n): return a - np.dot(a, n) * n
        pos = np.zeros((N, 3))
        for i in range(N):
            dw = (-w/tau)*dt + sigma*np.sqrt(dt)*rng.standard_normal(3)
            w = w + dw
            tdir = tangent(w, n)
            nt = np.linalg.norm(tdir)
            if nt < 1e-9:
                rand = rng.standard_normal(3)
                tdir = tangent(rand, n)
                nt = np.linalg.norm(tdir)
            v_tan = (omega/nt) * tdir
            if z_min is not None or z_max is not None:
                p = center + radius * n
                corr = np.zeros(3)
                if (z_min is not None) and (p[2] < z_min):
                    corr += tangent(np.array([0,0,1.0]), n)
                if (z_max is not None) and (p[2] > z_max):
                    corr += tangent(np.array([0,0,-1.0]), n)
                if np.linalg.norm(corr) > 1e-12:
                    corr = corr / (np.linalg.norm(corr) + 1e-12)
                    v_tan = 0.9*v_tan + 0.1*omega*corr
            n = n + dt * v_tan
            n = n / (np.linalg.norm(n) + 1e-12)
            pos[i] = center + radius * n
        return pos

