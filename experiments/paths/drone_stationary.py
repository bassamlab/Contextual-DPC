import numpy as np
from .PathFunction import PathFunction

class DroneStationaryPath(PathFunction):
    def get_waypoints(self, num_wp, drone_idx, num_drones, init_xyz, cfg):
        waypoints = np.zeros((num_wp, 3))
        waypoints[:, 2] = init_xyz[2]
        return waypoints