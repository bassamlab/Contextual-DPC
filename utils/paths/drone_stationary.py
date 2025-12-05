import numpy as np
from .PathFunction import PathFunction

class DroneStationaryPath(PathFunction):
    def get_waypoints(self, num_wp, drone_idx, num_drones, cfg):
        waypoints = np.zeros((num_wp, 3))
        waypoints[:, 2] = np.zeros(3)
        return waypoints