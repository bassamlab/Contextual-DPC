from dataclasses import dataclass
import numpy as np
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from scenario.vehicle.sao_paolo import SaoPaolo


@dataclass
class RoboRacerConfig:
    # General settings
    duration_sec: int = 60
    seed: int = 0
    output_folder: str = 'result/vehicle'

    # Vehicle setup
    render_mode = None #"human"
    num_agents: int = 1
    track = SaoPaolo()
    initial_position = np.array([[
        track.raceline.xs[0],
        track.raceline.ys[0],
        track.raceline.yaws[0],
    ]])
    obstacles: bool = False

    # Frequencies
    sim_freq_hz: int = None
    control_freq_hz: int = None
    planner_freq_hz: int = 10

    # Planner
    planner_type: str = "dpc"

    # Display and logging
    plot: bool = False
    plot_ref: bool = True
    logging: bool = False

    # Noise
    sensor_noise: bool = True
    position_noise_std = 0.05
    velocity_noise_std = 0.05
    heading_noise_std = 0.01
