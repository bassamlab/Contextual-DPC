import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.control.BaseControl import BaseControl
from gym_pybullet_drones.utils.enums import DroneModel


class DroneAttitudeController(BaseControl):
    """PID control class for Crazyflies.

    Based on work conducted at UTIAS' DSL. Contributors: SiQi Zhou, James Xu,
    Tracy Du, Mario Vukosavljev, Calvin Ngan, and Jingyuan Hou.

    """

    ################################################################################

    def __init__(self, drone_model: DroneModel, g: float = 9.8):
        """Initialize the controller with model-specific parameters.

        Args:
            drone_model (DroneModel): The drone model as defined in assets.
            g (float): Gravitational acceleration (default 9.8).
        """
        super().__init__(drone_model=drone_model, g=g)
        self._validate_drone_model()
        self._init_pid_gains()
        self._init_pwm_params()
        self._init_mixer_matrix()
        self.reset()

    def _validate_drone_model(self):
        """Check for supported drone model types."""
        if self.DRONE_MODEL not in [DroneModel.CF2X, DroneModel.CF2P]:
            raise ValueError(
                "DroneAttitudeController requires DroneModel.CF2X or DroneModel.CF2P"
            )

    def _init_pid_gains(self):
        """Initialize PID coefficients for force and torque."""
        self.P_COEFF_FOR = np.array([0.4, 0.4, 1.25])
        self.I_COEFF_FOR = np.array([0.05, 0.05, 0.05])
        self.D_COEFF_FOR = np.array([0.2, 0.2, 0.5])
        self.P_COEFF_TOR = np.array([70000.0, 70000.0, 60000.0])
        self.I_COEFF_TOR = np.array([0.0, 0.0, 500.0])
        self.D_COEFF_TOR = np.array([20000.0, 20000.0, 12000.0])

    def _init_pwm_params(self):
        """Initialize PWM to RPM scaling and limits."""
        self.PWM2RPM_SCALE = 0.2685
        self.PWM2RPM_CONST = 4070.3
        self.MIN_PWM = 20000
        self.MAX_PWM = 65535

    def _init_mixer_matrix(self):
        """Initialize the mixer matrix based on drone model."""
        if self.DRONE_MODEL == DroneModel.CF2X:
            self.MIXER_MATRIX = np.array(
                [
                    [-0.5, -0.5, -1],
                    [-0.5, 0.5, 1],
                    [0.5, 0.5, -1],
                    [0.5, -0.5, 1],
                ]
            )
        elif self.DRONE_MODEL == DroneModel.CF2P:
            self.MIXER_MATRIX = np.array(
                [[0, -1, -1], [+1, 0, 1], [0, 1, -1], [-1, 0, 1]]
            )

    ################################################################################

    def reset(self):
        """Resets the control classes.

        The previous step's and integral errors for both position and attitude are set to zero.

        """
        super().reset()
        # Store the last roll, pitch, and yaw ###################
        self.last_rpy = np.zeros(3)
        # Initialized PID control variables #####################
        self.last_pos_e = np.zeros(3)
        self.integral_pos_e = np.zeros(3)
        self.last_rpy_e = np.zeros(3)
        self.integral_rpy_e = np.zeros(3)

    ################################################################################

    def computeRPM(
        self,
        control_timestep: float,
        thrust: np.ndarray,
        cur_quat: np.ndarray,
        target_rpy: np.ndarray,
        target_rpy_rates: np.ndarray = np.zeros(3),
    ) -> np.ndarray:
        """Computes the PID control action (as RPMs) for a single drone.

        Parameters
        ----------
        control_timestep : float
            The time step at which control is computed.
        thrust: float
            Desired total thrust along the drone z-axis.
        cur_quat : ndarray
            (4,1)-shaped array of floats containing the current orientation as a quaternion.
        target_rpy : ndarray, optional
            (3,1)-shaped array of floats containing the desired orientation as roll, pitch, yaw.
        target_rpy_rates : ndarray, optional
            (3,1)-shaped array of floats containing the desired roll, pitch, and yaw rates.

        Returns
        -------
        ndarray
            (4,1)-shaped array of integers containing the RPMs to apply to each of the 4 motors.

        """
        self.control_counter += 1
        rpm = self._dslPIDAttitudeControl(
            control_timestep, thrust, cur_quat, target_rpy, target_rpy_rates
        )
        return rpm

    ################################################################################

    def _dslPIDAttitudeControl(
        self,
        control_timestep: float,
        thrust: float,
        cur_quat: np.ndarray,
        target_euler: np.ndarray,
        target_rpy_rates: np.ndarray,
    ) -> np.ndarray:
        """DSL's CF2.x PID attitude control.

        Parameters
        ----------
        control_timestep : float
            The time step at which control is computed.
        thrust : float
            The target thrust along the drone z-axis.
        cur_quat : ndarray
            (4,1)-shaped array of floats containing the current orientation as a quaternion.
        target_euler : ndarray
            (3,1)-shaped array of floats containing the computed target Euler angles.
        target_rpy_rates : ndarray
            (3,1)-shaped array of floats containing the desired roll, pitch, and yaw rates.

        Returns
        -------
        ndarray
            (4,1)-shaped array of integers containing the RPMs to apply to each of the 4 motors.

        """
        # Convertions between quaternion and euler angles and position
        cur_rotation = np.array(p.getMatrixFromQuaternion(cur_quat)).reshape(3, 3)
        cur_rpy = np.array(p.getEulerFromQuaternion(cur_quat))
        target_quat = (Rotation.from_euler("XYZ", target_euler, degrees=False)).as_quat()
        w, x, y, z = target_quat
        target_rotation = (Rotation.from_quat([w, x, y, z])).as_matrix()

        #computing error matrices
        rot_matrix_e = np.dot(
            (target_rotation.transpose()), cur_rotation) - np.dot(cur_rotation.transpose(), target_rotation)
        rot_e = np.array([rot_matrix_e[2, 1], rot_matrix_e[0, 2], rot_matrix_e[1, 0]])
        rpy_rates_e = target_rpy_rates - (cur_rpy - self.last_rpy) / control_timestep

        # Update last known rpy and intergral error for PID
        self.last_rpy = cur_rpy
        self.integral_rpy_e = self.integral_rpy_e - rot_e * control_timestep
        self.integral_rpy_e = np.clip(self.integral_rpy_e, -1500.0, 1500.0)
        self.integral_rpy_e[0:2] = np.clip(self.integral_rpy_e[0:2], -1.0, 1.0)

        # PID target torques ####################################
        target_torques = (
            -np.multiply(self.P_COEFF_TOR, rot_e)
            + np.multiply(self.D_COEFF_TOR, rpy_rates_e)
            + np.multiply(self.I_COEFF_TOR, self.integral_rpy_e)
        )

        #computing output torques
        target_torques = np.clip(target_torques, -3200, 3200)
        pwm = thrust + np.dot(self.MIXER_MATRIX, target_torques)
        pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)
        return self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST

    ################################################################################

    def _one23DInterface(self, thrust):
        """Utility function interfacing 1, 2, or 3D thrust input use cases.

        Parameters
        ----------
        thrust : ndarray
            Array of floats of length 1, 2, or 4 containing a desired thrust input.

        Returns
        -------
        ndarray
            (4,1)-shaped array of integers containing the PWM (not RPMs) to apply to each of the
             4 motors.

        """
        DIM = len(np.array(thrust))
        pwm = np.clip(
            (
                np.sqrt(np.array(thrust) / (self.KF * (4 / DIM)))
                - self.PWM2RPM_CONST
            )
            / self.PWM2RPM_SCALE,
            self.MIN_PWM,
            self.MAX_PWM,
        )
        if DIM in [1, 4]:
            return np.repeat(pwm, 4 / DIM)
        elif DIM == 2:
            return np.hstack([pwm, np.flip(pwm)])
        else:
            print("[ERROR] in DSLPIDControl._one23DInterface()")
            exit()
