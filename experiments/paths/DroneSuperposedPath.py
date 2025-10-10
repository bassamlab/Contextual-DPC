from .PathFunction import PathFunction
from .random_sine_superposition import DroneRandomSineSuperpositionPath
from .random_spherical import DroneRandomSphericalPath

class DroneSuperposedPath(PathFunction):
    def __init__(
        self,
        sine_params,
        spherical_params,
        sine_scale=1.0,
        spherical_scale=1.0,
    ):
        # Instantiate sub-paths once, ready to call get_waypoints later
        self.sine_path = DroneRandomSineSuperpositionPath(**sine_params)
        self.spherical_path = DroneRandomSphericalPath(**spherical_params)
        self.sine_scale = sine_scale
        self.spherical_scale = spherical_scale

    def get_waypoints(self, num_wp, drone_idx, num_drones, init_xyz, cfg):
        # Use the sub-path objects
        sine_wps = self.sine_path.get_waypoints(num_wp, drone_idx, num_drones, init_xyz, cfg)
        spherical_wps = self.spherical_path.get_waypoints(num_wp, drone_idx, num_drones, init_xyz, cfg)
        # Superimpose (elementwise addition after scaling)
        return self.sine_scale * sine_wps + self.spherical_scale * spherical_wps