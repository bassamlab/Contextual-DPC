import argparse
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import str2bool

from experiments.drone.new_exp import CircularTrajectoryExperiment

def parse_args():
    parser = argparse.ArgumentParser(description='Drone experiment')
    parser.add_argument('--drone', default=DroneModel("cf2x"), type=DroneModel, help='Drone model', choices=DroneModel)
    parser.add_argument('--num_drones', default=1, type=int, help='Number of drones')
    parser.add_argument('--physics', default=Physics("pyb"), type=Physics, help='Physics updates', choices=Physics)
    parser.add_argument('--gui', default=True, type=str2bool, help='Use PyBullet GUI')
    parser.add_argument('--record_video', default=False, type=str2bool, help='Record video')
    parser.add_argument('--plot', default=True, type=str2bool, help='Plot results')
    parser.add_argument('--user_debug_gui', default=False, type=str2bool, help='Debug GUI')
    parser.add_argument('--obstacles', default=False, type=str2bool, help='Add obstacles')
    parser.add_argument('--simulation_freq_hz', default=250, type=int, help='Simulation frequency')
    parser.add_argument('--control_freq_hz', default=250, type=int, help='Control frequency')
    parser.add_argument('--duration_sec', default=60, type=int, help='Duration (s)')
    parser.add_argument('--output_folder', default='results/drone', type=str, help='Output folder')
    parser.add_argument('--colab', default=False, type=bool, help='Colab notebook mode')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    experiment = CircularTrajectoryExperiment(args)
    experiment.run()