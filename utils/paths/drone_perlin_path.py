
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
        # 1D Perlin noise at coordinate x, returns approx in [-1.5,1.5] (we scale slightly)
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


class DronePerlinPath(PathFunction):
    """
    Generates a continuous path using Perlin noise.

    New option added: noise_mode = 'spherical' (default) or 'cartesian'.
    - 'spherical' : noise drives (r, theta, phi) as in the previous implementation.
    - 'cartesian' : noise drives x,y,z components directly (useful to compare bias/artifacts
                    between spherical and cartesian-driven noise).

    A single user-provided seed is SHA-256 hashed and chunks of that hash are used to seed
    all Perlin generators. This ensures one seed deterministically defines all internal randomness.
    """
    # todo make speed of the function depended on input frequency
    def __init__(
        self,
        center=(0.0, -0.3, 0.6),
        max_radius=0.10,
        omega_min=0.1,
        omega_max=0.5,
        omega_r_range=None,
        omega_theta_range=None,
        omega_phi_range=None,
        omega_speed_noise_freq=0.2,
        initial_positions_scale=10.0,
        seed=None,
        z_min=None,
        z_max=None,
        noise_mode="spherical",  # NEW: 'spherical' or 'cartesian'
    ):
        self.center = tuple(float(c) for c in center)
        self.max_radius = float(max_radius)
        # loading default values of omega
        if omega_r_range is None: omega_r_range = (omega_min, omega_max)
        if omega_theta_range is None: omega_theta_range = (omega_min, omega_max)
        if omega_phi_range is None: omega_phi_range = (omega_min, omega_max)
        # saving values for omega
        self.omega_r_range = tuple(float(x) for x in omega_r_range)
        self.omega_theta_range = tuple(float(x) for x in omega_theta_range)
        self.omega_phi_range = tuple(float(x) for x in omega_phi_range)
        # Noise frequency
        self.omega_speed_noise_freq = float(omega_speed_noise_freq)
        self.initial_positions_scale = float(initial_positions_scale)
        self.seed = seed
        self.z_min = None if z_min is None else float(z_min)
        self.z_max = None if z_max is None else float(z_max)
        if noise_mode not in ("spherical", "cartesian"):
            raise ValueError("noise_mode must be 'spherical' or 'cartesian'")
        self.noise_mode = noise_mode

    def get_waypoints(self, num_wp, drone_idx, num_drones, cfg):
        ctrl_freq = cfg.experiment.control_freq_hz
        return self.perlin_path(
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
            noise_mode=self.noise_mode,
            drone_idx=drone_idx,
            num_drones=num_drones,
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
    def perlin_path(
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
        noise_mode="spherical",
        drone_idx=0,
        num_drones=1,
    ):
        """
        If noise_mode == 'spherical' : identical behavior to previous spherical implementation.
        If noise_mode == 'cartesian' : perlin noise drives x,y,z directly; result is clamped
                                       to lie within a sphere of radius max_radius (so it's
                                       comparable to the spherical output).
        drone_idx / num_drones are used to offset initial Perlin positions so different drones
        get decorrelated paths when desired.
        """
        center = np.array(center, dtype=float)
        dt = 1.0 / float(ctrl_freq)
        N = int(num_wp)

        # Hash the provided seed and split into many integers to seed Perlin instances
        h = DronePerlinPath._hash_seed_chunks(seed if seed is not None else 0)
        # Split the 32-byte hash into 8 chunks of 4 bytes each -> 8 seeds
        chunks = [h[i * 4 : (i + 1) * 4] for i in range(8)]
        seeds = [DronePerlinPath._chunk_to_int(c) for c in chunks]

        # Create perlin generators:
        # For spherical: main noises for r, theta, phi
        # For cartesian: main noises for x, y, z
        perlin_a = Perlin1D(seeds[0])
        perlin_b = Perlin1D(seeds[1])
        perlin_c = Perlin1D(seeds[2])
        # speed noises for omega values
        perlin_omega_a = Perlin1D(seeds[3])
        perlin_omega_b = Perlin1D(seeds[4])
        perlin_omega_c = Perlin1D(seeds[5])
        # small extra offsets to decorrelate
        perlin_offsets = Perlin1D(seeds[6])

        # initial positions in perlin domain (randomized by chunks)
        rng_for_init = np.random.default_rng(seeds[7] & 0xFFFFFFFF)
        pos_a = rng_for_init.uniform(0, initial_positions_scale)
        pos_b = rng_for_init.uniform(0, initial_positions_scale)
        pos_c = rng_for_init.uniform(0, initial_positions_scale)

        # add a small drone-dependent offset so different drones get different trajectories
        # without changing the top-level seed -> helps comparison while keeping reproducible behavior
        if num_drones > 1:
            drone_offset_scale = initial_positions_scale * 0.1
            pos_a += (drone_idx / max(1, num_drones)) * drone_offset_scale
            pos_b += ((drone_idx + 7) / max(1, num_drones)) * drone_offset_scale
            pos_c += ((drone_idx + 13) / max(1, num_drones)) * drone_offset_scale

        offset_a = rng_for_init.uniform(0, 1000.0)
        offset_b = rng_for_init.uniform(0, 1000.0)
        offset_c = rng_for_init.uniform(0, 1000.0)

        # helper to map perlin output (-~1..1) to a range [a,b]
        def map_to_range(v, a, b):
            v = max(-1.5, min(1.5, v))
            vn = (v / 1.5 + 1.0) * 0.5
            return a + vn * (b - a)

        # helper to map perlin output to signed range [-m, m]
        def map_to_signed(v, m):
            v = max(-1.5, min(1.5, v))
            vn = v / 1.5  # now in [-1, 1]
            return vn * m

        pos_out = np.zeros((N, 3), dtype=float)

        for i in range(N):
            t = i * dt

            # Determine omegas by sampling the speed-perlin at scaled time.
            s_a = perlin_omega_a.noise(t * omega_speed_noise_freq + offset_a)
            s_b = perlin_omega_b.noise(t * omega_speed_noise_freq + offset_b)
            s_c = perlin_omega_c.noise(t * omega_speed_noise_freq + offset_c)

            # Map the speed noises to actual omega ranges.
            # For spherical mode: a->r, b->theta, c->phi
            # For cartesian mode: a->x, b->y, c->z (omega ranges reused from spherical params)
            omega_a = map_to_range(s_a, omega_r_range[0], omega_r_range[1])
            omega_b = map_to_range(s_b, omega_theta_range[0], omega_theta_range[1])
            omega_c = map_to_range(s_c, omega_phi_range[0], omega_phi_range[1])

            # Advance the perlin-domain positions by the current omega scaled by dt
            pos_a += omega_a * dt
            pos_b += omega_b * dt
            pos_c += omega_c * dt

            # Sample main perlin noises at the advanced positions (optionally add small offsets)
            na = perlin_a.noise(pos_a + perlin_offsets.noise(t * 0.01 + 0.1))
            nb = perlin_b.noise(pos_b + perlin_offsets.noise(t * 0.01 + 0.2))
            nc = perlin_c.noise(pos_c + perlin_offsets.noise(t * 0.01 + 0.3))

            if noise_mode == "spherical":
                # Map to target ranges: radius [0, max_radius], angles [0, 2*pi]
                r_val = map_to_range(na, 0.0, float(max_radius))
                theta_val = map_to_range(nb, 0.0, 2.0 * math.pi)
                phi_val = map_to_range(nc, 0.0, 2.0 * math.pi)  # as requested, both angles 0..2pi

                # Convert spherical (r, theta, phi) to Cartesian (x,y,z).
                sin_phi = math.sin(phi_val)
                cos_phi = math.cos(phi_val)
                x = center[0] + r_val * sin_phi * math.cos(theta_val)
                y = center[1] + r_val * sin_phi * math.sin(theta_val)
                z = center[2] + r_val * cos_phi

            else:  # cartesian mode
                # Map perlin outputs directly to signed offsets in each axis
                ox = map_to_signed(na, float(max_radius))
                oy = map_to_signed(nb, float(max_radius))
                oz = map_to_signed(nc, float(max_radius))

                point = np.array([center[0] + ox, center[1] + oy, center[2] + oz], dtype=float)

                # Ensure point remains within sphere of radius max_radius around center by clamping magnitude.
                rel = point - center
                norm_rel = np.linalg.norm(rel)
                if norm_rel > 1e-12 and norm_rel > float(max_radius):
                    rel = rel * (float(max_radius) / norm_rel)
                    point = center + rel

                x, y, z = point.tolist()

            # Simple z clamping if requested (keeps x,y unchanged)
            if z_min is not None and z < z_min:
                z = z_min
            if z_max is not None and z > z_max:
                z = z_max

            pos_out[i, 0] = x
            pos_out[i, 1] = y
            pos_out[i, 2] = z

        return pos_out