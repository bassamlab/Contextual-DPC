import hashlib
import math
import numpy as np
from .PathFunction import PathFunction

# Simple 1D Perlin noise implementation with per-seed permutation & gradients.
class Perlin1D:
    def __init__(self, seed: int):
        # Build a permutation table and gradient table using a deterministic RNG for the seed
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        perm = rng.integers(0, 256, size=256, dtype=np.int32)
        # duplicate the permutation table for easy wrap-around
        self.perm = np.empty(512, dtype=np.int32)
        self.perm[:256] = perm
        self.perm[256:] = perm
        # gradients in 1D are simply scalars in [-1, 1]
        self.grads = rng.uniform(-1.0, 1.0, size=256)

    @staticmethod
    def _fade(t: float) -> float:
        # classic Perlin fade
        return t * t * t * (t * (t * 6 - 15) + 10)

    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        return a + t * (b - a)

    def noise(self, x: float) -> float:
        # 1D Perlin noise at coordinate x, returns approx in [-1,1]
        xi = math.floor(x)
        xf = x - xi
        xi &= 255
        g0 = self.grads[self.perm[xi]]
        g1 = self.grads[self.perm[xi + 1]]
        # dot products for 1D are just gradient * distance
        d0 = g0 * xf
        d1 = g1 * (xf - 1.0)
        u = self._fade(xf)
        return self._lerp(d0, d1, u) * 1.5  # small scale factor to increase dynamic range


class DronePerlinSphericalPath(PathFunction):
    """
    Generates a continuous spherical-radial path using 1D Perlin noise.

    Behavior summary:
    - The path is produced in spherical coordinates (r, theta, phi).
    - Each of r, theta, phi is sampled from its own Perlin noise instance.
    - The Perlin-domain "position" for each variable is advanced by a time-varying speed (omega),
      and those omegas themselves are derived (sampled) from separate Perlin noise instances.
    - A single user-provided seed is SHA-256 hashed and chunks of that hash are used to seed
      all Perlin generators and to create different random offsets. This ensures one seed
      deterministically defines all internal randomness.
    - theta and phi are mapped into [0, 2*pi]; radius in [0, max_radius].
    """

    def __init__(
        self,
        center=(0.0, -0.3, 0.6),
        max_radius=0.10,
        omega_r_range=(0.01, 1.0),
        omega_theta_range=(0.01, 1.0),
        omega_phi_range=(0.01, 1.0),
        omega_speed_noise_freq=0.2,
        initial_positions_scale=10.0,
        seed=None,
        z_min=None,
        z_max=None,
    ):
        """
        Parameters:
        - center: Cartesian center around which spherical coordinates are applied.
        - max_radius: maximal radial distance from center.
        - omega_*_range: tuple(min, max) specifying allowed speed through the Perlin domain
                         for radius/theta/phi. These bounds are used to map the
                         speed-perlin outputs into actual omegas.
        - omega_speed_noise_freq: frequency scaling for the perlin noise that defines omegas.
        - initial_positions_scale: random offset scale for the initial perlin domain positions.
        - seed: can be int or str; it's hashed to produce internal seeds.
        - z_min, z_max: optional z bounds to clamp final points (simple clamp).
        """
        self.center = tuple(float(c) for c in center)
        self.max_radius = float(max_radius)
        self.omega_r_range = tuple(float(x) for x in omega_r_range)
        self.omega_theta_range = tuple(float(x) for x in omega_theta_range)
        self.omega_phi_range = tuple(float(x) for x in omega_phi_range)
        self.omega_speed_noise_freq = float(omega_speed_noise_freq)
        self.initial_positions_scale = float(initial_positions_scale)
        self.seed = seed
        self.z_min = None if z_min is None else float(z_min)
        self.z_max = None if z_max is None else float(z_max)

    def get_waypoints(self, num_wp, drone_idx, num_drones, cfg):
        ctrl_freq = cfg.experiment.control_freq_hz
        return self.perlin_spherical_path(
            num_wp,
            ctrl_freq,
            center=self.center,
            max_radius=self.max_radius,
            omega_r_range=self.omega_r_range,
            omega_theta_range=self.omega_theta_range,
            omega_phi_range=self.omega_phi_range,
            omega_speed_noise_freq=self.omega_speed_noise_freq,
            initial_positions_scale=self.initial_positions_scale,
            seed=self.seed,
            z_min=self.z_min,
            z_max=self.z_max,
        )

    @staticmethod
    def _hash_seed_chunks(seed) -> bytes:
        s = str(seed).encode("utf-8")
        h = hashlib.sha256(s).digest()  # 32 bytes
        return h

    @staticmethod
    def _chunk_to_int(b: bytes) -> int:
        return int.from_bytes(b, byteorder="big", signed=False)

    @staticmethod
    def perlin_spherical_path(
        num_wp,
        ctrl_freq,
        center=(0.0, -0.3, 0.6),
        max_radius=0.10,
        omega_r_range=(0.01, 1.0),
        omega_theta_range=(0.01, 1.0),
        omega_phi_range=(0.01, 1.0),
        omega_speed_noise_freq=0.2,
        initial_positions_scale=10.0,
        seed=None,
        z_min=None,
        z_max=None,
    ):
        """
        Core implementation:
        - Build perlin generators using hash-derived seeds.
        - Maintain three "domain positions" pos_r, pos_theta, pos_phi which are advanced each timestep
          by their current omega (obtained by evaluating a dedicated speed-noise perlin).
        - Sample main perlin at those domain positions and map to ranges.
        """
        center = np.array(center, dtype=float)
        dt = 1.0 / float(ctrl_freq)
        N = int(num_wp)

        # Hash the provided seed and split into many integers to seed Perlin instances
        h = DronePerlinSphericalPath._hash_seed_chunks(seed if seed is not None else 0)
        # Split the 32-byte hash into 8 chunks of 4 bytes each -> 8 seeds
        chunks = [h[i * 4 : (i + 1) * 4] for i in range(8)]
        seeds = [DronePerlinSphericalPath._chunk_to_int(c) for c in chunks]

        # Create perlin generators:
        # main noises for r, theta, phi
        perlin_r = Perlin1D(seeds[0])
        perlin_theta = Perlin1D(seeds[1])
        perlin_phi = Perlin1D(seeds[2])
        # speed noises for omega values
        perlin_omega_r = Perlin1D(seeds[3])
        perlin_omega_theta = Perlin1D(seeds[4])
        perlin_omega_phi = Perlin1D(seeds[5])
        # small extra offsets to decorrelate
        perlin_offsets = Perlin1D(seeds[6])

        # initial positions in perlin domain (randomized by chunks)
        rng_for_init = np.random.default_rng(seeds[7] & 0xFFFFFFFF)
        pos_r = rng_for_init.uniform(0, initial_positions_scale)
        pos_theta = rng_for_init.uniform(0, initial_positions_scale)
        pos_phi = rng_for_init.uniform(0, initial_positions_scale)
        offset_r = rng_for_init.uniform(0, 1000.0)
        offset_theta = rng_for_init.uniform(0, 1000.0)
        offset_phi = rng_for_init.uniform(0, 1000.0)

        # helper to map perlin output (-~1..1) to a range [a,b]
        def map_to_range(v, a, b):
            # v approximately in [-1.5,1.5] (we used a 1.5 scale inside Perlin1D)
            # normalize by 1.5 to [-1,1], then to [0,1], then to [a,b]
            v = max(-1.5, min(1.5, v))
            vn = (v / 1.5 + 1.0) * 0.5
            return a + vn * (b - a)

        pos = np.zeros((N, 3), dtype=float)

        # iterate and generate points
        for i in range(N):
            t = i * dt

            # Determine omegas by sampling the speed-perlin at scaled time.
            # We map the perlin output to the specified omega ranges.
            # Using omega_speed_noise_freq decorrelates their time evolution.
            s_r = perlin_omega_r.noise(t * omega_speed_noise_freq + offset_r)
            s_th = perlin_omega_theta.noise(t * omega_speed_noise_freq + offset_theta)
            s_ph = perlin_omega_phi.noise(t * omega_speed_noise_freq + offset_phi)

            omega_r = map_to_range(s_r, omega_r_range[0], omega_r_range[1])
            omega_theta = map_to_range(s_th, omega_theta_range[0], omega_theta_range[1])
            omega_phi = map_to_range(s_ph, omega_phi_range[0], omega_phi_range[1])

            # Advance the perlin-domain positions by the current omega scaled by dt
            pos_r += omega_r * dt
            pos_theta += omega_theta * dt
            pos_phi += omega_phi * dt

            # Sample main perlin noises at the advanced positions (optionally add small offsets)
            nr = perlin_r.noise(pos_r + perlin_offsets.noise(t * 0.01 + 0.1))
            ntheta = perlin_theta.noise(pos_theta + perlin_offsets.noise(t * 0.01 + 0.2))
            nphi = perlin_phi.noise(pos_phi + perlin_offsets.noise(t * 0.01 + 0.3))

            # Map to target ranges: radius [0, max_radius], angles [0, 2*pi]
            r_val = map_to_range(nr, 0.0, float(max_radius))
            theta_val = map_to_range(ntheta, 0.0, 2.0 * math.pi)
            phi_val = map_to_range(nphi, 0.0, 2.0 * math.pi)  # user requested 0..2pi for angles

            # Convert spherical (r, theta, phi) to Cartesian (x,y,z).
            # Using convention:
            # x = r * sin(phi) * cos(theta)
            # y = r * sin(phi) * sin(theta)
            # z = r * cos(phi)
            sin_phi = math.sin(phi_val)
            cos_phi = math.cos(phi_val)
            x = center[0] + r_val * sin_phi * math.cos(theta_val)
            y = center[1] + r_val * sin_phi * math.sin(theta_val)
            z = center[2] + r_val * cos_phi

            # Simple z clamping if requested (keeps x,y unchanged)
            if z_min is not None and z < z_min:
                z = z_min
            if z_max is not None and z > z_max:
                z = z_max

            pos[i, 0] = x
            pos[i, 1] = y
            pos[i, 2] = z

        return pos