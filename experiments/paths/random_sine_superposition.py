import numpy as np
from .PathFunction import PathFunction

class DroneRandomSineSuperpositionPath(PathFunction):
    def __init__(
        self,
        center=(0.0, 0.0, 0.6),
        R_xy=(0.6, 0.6),
        R_z=0.15,
        base_period=8.0,
        num_harmonics=5,
        harm_gain=0.18,
        harm_decay=2.0,
        detune_xy_range=(0.01, 0.04),
        rotate_xy_deg=20.0,
        z_period_mult=0.45,
        z_harmonics=2,
        z_slowdown=0.6,
        target_speed=0.7,
        seed=None,
    ):
        self.center = center
        self.R_xy = R_xy
        self.R_z = R_z
        self.base_period = base_period
        self.num_harmonics = num_harmonics
        self.harm_gain = harm_gain
        self.harm_decay = harm_decay
        self.detune_xy_range = detune_xy_range
        self.rotate_xy_deg = rotate_xy_deg
        self.z_period_mult = z_period_mult
        self.z_harmonics = z_harmonics
        self.z_slowdown = z_slowdown
        self.target_speed = target_speed
        self.seed = seed

    def get_waypoints(self, num_wp, drone_idx, num_drones, init_xyz, cfg):
        duration_sec = cfg.experiments.duration_sec
        ctrl_freq = cfg.experiments.control_freq_hz
        return self.random_sine_superposition_path(
            duration_sec=duration_sec,
            ctrl_freq=ctrl_freq,
            center=self.center,
            R_xy=self.R_xy,
            R_z=self.R_z,
            base_period=self.base_period,
            num_harmonics=self.num_harmonics,
            harm_gain=self.harm_gain,
            harm_decay=self.harm_decay,
            detune_xy_range=self.detune_xy_range,
            rotate_xy_deg=self.rotate_xy_deg,
            z_period_mult=self.z_period_mult,
            z_harmonics=self.z_harmonics,
            z_slowdown=self.z_slowdown,
            target_speed=self.target_speed,
            seed=self.seed,
        )

    @staticmethod
    def random_sine_superposition_path(
        duration_sec,
        ctrl_freq,
        center=(0.0, 0.0, 0.6),
        R_xy=(0.6, 0.6),
        R_z=0.15,
        base_period=8.0,
        num_harmonics=5,
        harm_gain=0.18,
        harm_decay=2.0,
        detune_xy_range=(0.01, 0.04),
        rotate_xy_deg=20.0,
        z_period_mult=0.45,
        z_harmonics=2,
        z_slowdown=0.6,
        target_speed=0.7,
        seed=None,
    ):
        rng = np.random.default_rng(seed)
        dt = 1.0 / ctrl_freq
        N = int(duration_sec * ctrl_freq)
        t = np.arange(N) * dt

        w0 = 2 * np.pi / base_period
        detx = rng.uniform(*detune_xy_range) * (1 if rng.random() < 0.5 else -1)
        dety = rng.uniform(*detune_xy_range) * (1 if rng.random() < 0.5 else -1)
        wx, wy = w0 * (1.0 + detx), w0 * (1.0 + dety)

        th = np.deg2rad(rotate_xy_deg)
        Rrot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])

        phx = rng.uniform(0, 2 * np.pi)
        phy = phx - np.pi / 2 + rng.uniform(-0.25, 0.25)
        x = np.cos(wx * t + phx)
        y = np.sin(wy * t + phy)

        for k in range(2, num_harmonics + 1):
            amp_kx = harm_gain / (k ** harm_decay)
            amp_ky = harm_gain / (k ** harm_decay)
            x += amp_kx * np.cos(k * wx * t + rng.uniform(0, 2 * np.pi))
            y += amp_ky * np.sin(k * wy * t + rng.uniform(0, 2 * np.pi))

        xy = np.vstack([x, y]).T @ Rrot.T
        xy[:, 0] *= R_xy[0]
        xy[:, 1] *= R_xy[1]

        wz = w0 * z_period_mult * (1.0 + rng.uniform(-0.05, 0.05))
        z = R_z * np.sin(wz * t + rng.uniform(0, 2 * np.pi))
        for kz in range(2, z_harmonics + 1):
            z += (R_z * 0.35 / (kz ** 2)) * np.sin(kz * wz * t + rng.uniform(0, 2 * np.pi))
        z *= z_slowdown

        x = center[0] + xy[:, 0]
        y = center[1] + xy[:, 1]
        z = center[2] + z

        vx = np.gradient(x, dt)
        vy = np.gradient(y, dt)
        vz = np.gradient(z, dt)
        v_rms = np.sqrt(np.mean(vx ** 2 + vy ** 2 + vz ** 2)) + 1e-12
        if target_speed is not None:
            s = target_speed / v_rms
            x = center[0] + (x - center[0]) * s
            y = center[1] + (y - center[1]) * s
            z = center[2] + (z - center[2]) * s

        return np.stack([x, y, z], axis=1)