import numpy as np

class PathFunction:
    def get_waypoints(self, num_wp, drone_idx, num_drones, init_xyz, cfg):
        """
        Should be overridden to return a (num_wp, 3) np.ndarray of waypoints for the given drone.
        """
        raise NotImplementedError