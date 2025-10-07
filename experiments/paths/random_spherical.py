import numpy as np
from .PathFunction import PathFunction

class DroneRandomSphericalPath(PathFunction):
    def __init__(self, center=(0.0, -0.3, 0.6), radius=0.10, surf_speed=1.5, tau=1.0, sigma=0.2, z_min=0.1, z_max=None, seed=None):
        self.center = center
        self.radius = radius
        self.surf_speed = surf_speed
        self.tau = tau
        self.sigma = sigma
        self.z_min = z_min
        self.z_max = z_max
        self.seed = seed

    def get_waypoints(self, num_wp, drone_idx, num_drones, init_xyz, cfg):
        # Use init_xyz as center if you want to customize per drone
        duration_sec = cfg.experiments.duration_sec  # assumes control_freq_hz = 1.0 for duration, adjust as needed!
        ctrl_freq = cfg.experiments.control_freq_hz
        return self.random_spherical_path(duration_sec, ctrl_freq, center=self.center, radius=self.radius, 
                                          surf_speed=self.surf_speed, tau=self.tau, sigma=self.sigma,
                                          z_min=self.z_min, z_max=self.z_max, seed=self.seed)

    @staticmethod
    def random_spherical_path(duration_sec, ctrl_freq, center=(0.0, -0.3, 0.6), radius=0.10, surf_speed=1.5, tau=1.0, sigma=0.2, z_min=0.1, z_max=None, seed=None):
        center = np.array(center, dtype=float)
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