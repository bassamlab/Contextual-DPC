import numpy as np
from .PathFunction import PathFunction

class DroneCircularPath(PathFunction):
    def __init__(self, radius=0.3, period=1):
        self.radius = radius
        self.period = period

    def get_waypoints(self, num_wp, drone_idx, num_drones, init_xyz, cfg):
        waypoints = np.zeros((num_wp, 3))
        for i in range(num_wp):
            t = (i / num_wp) * 2 * np.pi
            phase_shift = 2 * np.pi * drone_idx / num_drones
            waypoints[i, 0] = self.radius * np.sin(t + phase_shift) + init_xyz[0]
            waypoints[i, 1] = self.radius * np.sin(t + phase_shift) * np.cos(t + phase_shift) + init_xyz[1]
            waypoints[i, 2] = init_xyz[2] + 0.2 * np.sin(2 * (t + phase_shift))
        return waypoints