from dataclasses import dataclass
import numpy as np
from gym_pybullet_drones.utils.enums import DroneModel, Physics


@dataclass
class PybulletDroneConfig:
    # General settings
    duration_sec: int = 20
    seed: int = 0
    colab: bool = False
    output_folder: str = 'result/drone'

    # Drone setup
    drone_model: DroneModel = DroneModel("cf2x")
    num_drones: int = 1
    physics: Physics = Physics("pyb_gnd_drag_dw")
    initial_position = np.array([[0, 0, 1]])
    initial_orientation = np.array([[0, 0, 0]])
    obstacles: bool = False

    # Frequencies
    sim_freq_hz: int = 250
    control_freq_hz: int = 250
    planner_freq_hz: int = 25

    # Planner
    planner: str = "dpc"

    # Display and logging
    gui: bool = True
    user_debug_gui: bool = False
    record_vision: bool = False
    plot: bool = True
    plot_ref: bool = True
    logging: bool = True

    # Noise
    sensor_noise: bool = False
    wind_noise: bool = True
    position_noise_std: float = 0.0005
    orientation_noise_std: float = 0.002
    velocity_noise_std: float = 0.005
    wind_noise_std: float = 0.01
