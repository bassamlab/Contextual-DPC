# General
from copy import deepcopy
from typing import Optional, Tuple
import os  # ADD THIS

import cvxpy
import numpy as np

# controller
from controller.base.predictive_controller import PredictiveControllerWeights
from controller.base.dpc import DPC, DPCInitialCondition
from dataset.data_processing.matrix_ops import (
    get_nparray_from_matrix,
)
from dataset.alignment import get_align_fcn, get_unalign_fcn

# plot imports
import matplotlib
matplotlib.use('Agg')  # MOVE THIS BEFORE importing pyplot
import matplotlib.pyplot as plt

from dataset.normalization import get_normalize_trajectory_fcn, get_denormalize_trajectory_fcn
from dataset.trajectory_dataset import TrajectoryDataset
# logging imports (type hint only; the simulation logger needs pandas, which the lab runtime lacks)
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from experiment.vehicle.vehicle_data_logger import CustomVehicleLogger as DataLogger
import logging
topic = 'vehicle_dpc' # topic for logger

class VehicleDPC:
    def __init__(self, data: TrajectoryDataset, cfg,
                 data_logger: Optional['DataLogger'] = None
                 ):
        self.cfg = cfg
        self.ctrl = self.cfg.controller
        self.debug_save_dir = "/tmp/dpc_debug"
        if os.path.exists(self.debug_save_dir):
            import shutil
            shutil.rmtree(self.debug_save_dir)
        os.makedirs(self.debug_save_dir, exist_ok=True)

        self.align = cfg.dataset.alignment.enabled
        alignment_method = cfg.dataset.alignment.method
        self.align_fcn = get_align_fcn(alignment_method)
        self.unalign_fcn = get_unalign_fcn(alignment_method)

        self.normalize = cfg.dataset.normalization.enabled
        normalization_method = cfg.dataset.normalization.method
        self.normalize_fcn = get_normalize_trajectory_fcn(normalization_method)
        self.denormalize_fcn = get_denormalize_trajectory_fcn(normalization_method)

        self.log = logging.getLogger(topic)
        self.data_logger = data_logger
        self.total_loops = 0
        self.ref_time_s = 0.0
        self.ref_path = None
        self.predicted_x = None
        self.predicted_y = None
        self.waypoints = None

        # existing (aligned/normalized)
        if self.ctrl.debug_plot.enabled:
            self._debug_fig, self._debug_ax = plt.subplots(figsize=(8, 6))
            self._debug_artists = {}
            ax = self._debug_ax
            ax.set_title("Vehicle DPC debug (XY) - aligned/normalized")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.axis("equal")
            ax.grid(True)

            (self._debug_artists["init"],) = ax.plot([], [], "o", label="init (Y0)")
            (self._debug_artists["ref"],) = ax.plot([], [], label="ref")
            (self._debug_artists["pred"],) = ax.plot([], [], label="pred")
            self._debug_artists["past"] = []
            self._debug_artists["fut"] = []
            self._debug_artists["yaw_ref"] = []
            self._debug_artists["yaw_pred"] = []
            ax.legend(loc="best")
        else:
            self._debug_fig = self._debug_ax = self._debug_artists = None
            self._debug_fig_raw = self._debug_ax_raw = self._debug_artists_raw = None


        # Building weight matrices
        self.output_dim = self.ctrl.num_outputs
        self.q_k = np.array(self.ctrl.q_k)
        self.q_fk = np.array(self.ctrl.q_fk)
        self.r_k = np.array(self.ctrl.r_k)
        self.r_dk = np.array(self.ctrl.r_dk)

        self.dpc_weights = PredictiveControllerWeights(
            q_k=self.q_k,
            q_fk=self.q_fk,
            r_k=self.r_k,
            r_dk=self.r_dk,
        )

        #data_matrix = DPCdata(
        #    input_matrix=data["input_matrix"],
        #    output_matrix=data["output_matrix"],
        #)


        # ---- bounds for constraints (always derived from controller config) ----
        u_min = np.asarray(self.ctrl.u_min, dtype=float)  # [accl, delta]
        u_max = np.asarray(self.ctrl.u_max, dtype=float)
        y_min = np.asarray(self.ctrl.y_min, dtype=float)  # [x, y, v, yaw] (or longer if you extend outputs)
        y_max = np.asarray(self.ctrl.y_max, dtype=float)

        # delta rate bound: env acts on steering *velocity*, but DPC uses steering *angle* (delta)
        action_dt = float(getattr(getattr(self.ctrl, "action_interface", {}), "dt", 0.1))
        steerv_max = float(getattr(getattr(self.ctrl, "action_interface", {}), "steerv_max", 3.141592653589793))
        max_delta_step = steerv_max * action_dt  # |delta_k - delta_{k-1}| per control step

        if self.normalize:
            stats = data['normalization_stats']
            self.input_mean = stats["input_mean"]
            self.input_std = stats["input_std"]
            self.output_mean = stats["output_mean"]
            self.output_std = stats["output_std"]
            # normalize bounds into the same units as normalized inputs/outputs
            self.u_min = (u_min - self.input_mean[: self.ctrl.num_inputs]) / self.input_std[: self.ctrl.num_inputs]
            self.u_max = (u_max - self.input_mean[: self.ctrl.num_inputs]) / self.input_std[: self.ctrl.num_inputs]
            self.y_min = (y_min[: self.output_dim] - self.output_mean[: self.output_dim]) / self.output_std[
                : self.output_dim]
            self.y_max = (y_max[: self.output_dim] - self.output_mean[: self.output_dim]) / self.output_std[
                : self.output_dim]
            self.max_delta_step = max_delta_step / float(self.input_std[1])  # delta is input index 1
        else:
            self.u_min = u_min
            self.u_max = u_max
            self.y_min = y_min[: self.output_dim]
            self.y_max = y_max[: self.output_dim]
            self.max_delta_step = max_delta_step

        # Pass the logger into the DPC implementation so it logs to the run-scoped file
        self.dpc = DPC(
            model=data,
            config=self.cfg,
            output_dim=self.output_dim,
            weights=self.dpc_weights,
            constraint_callback=self.vehicle_constraints,
            data_logger=self.data_logger,
        )
        self.log.debug("VehicleDPC created and DPC instance initialized")

    @staticmethod
    def pad_reference_trajectory(reference_trajectory: np.ndarray, num_outputs: int) -> np.ndarray:
        T = reference_trajectory.shape[1]
        if reference_trajectory.shape[0] > num_outputs:
            raise ValueError(f"Reference trajectory has too many rows: {reference_trajectory.shape[0]} > {num_outputs}")
        if reference_trajectory.shape[0] < num_outputs:
            pad = np.zeros((num_outputs - reference_trajectory.shape[0], T))
            reference_trajectory = np.vstack([reference_trajectory, pad])
        return reference_trajectory

    def plan(
        self,
        initial_inputs: np.ndarray,
        initial_outputs: np.ndarray,
        reference_trajectory: np.ndarray,
        ctrl_step: Optional[int] = None,
        sim_time: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Added optional sim_step and sim_time which will be forwarded to DPC.solve_dpc_problem and included in logs.
        """
        reference_trajectory = self.pad_reference_trajectory(reference_trajectory, self.output_dim)
        self.ref_path = deepcopy(reference_trajectory)

        initial_inputs = np.array(initial_inputs)
        initial_outputs = np.array(initial_outputs)
        self.log.debug("Plan called", extra={
            "initial_inputs_shape": getattr(initial_inputs, "shape", None),
            "initial_outputs_shape": getattr(initial_outputs, "shape", None),
            "reference_shape": getattr(reference_trajectory, "shape", None),
            "sim_step": ctrl_step, "sim_time": sim_time,
        })

        x0 = deepcopy(initial_outputs[:, -1])
        if self.align:
            u0 = deepcopy(initial_inputs[:, -1])
            initial_outputs = self.align_fcn(initial_outputs, x0)
            reference_trajectory = self.align_fcn(reference_trajectory, x0)
            self.log.debug("Aligned initial inputs/outputs/reference", extra={"u0_shape": getattr(u0, "shape", None), "x0_shape": getattr(x0, "shape", None)})

        if self.normalize:
            initial_inputs = self.normalize_fcn(initial_inputs, self.input_mean, self.input_std, self.ctrl.num_inputs)
            initial_outputs = self.normalize_fcn(initial_outputs, self.output_mean, self.output_std, self.output_dim)
            reference_trajectory = self.normalize_fcn(reference_trajectory, self.output_mean, self.output_std, self.output_dim)
            self.log.debug("Normalized initial inputs/outputs/reference")

        # call solver (DPC) and forward sim metadata
        self.log.debug(
            "Calling DPC.solve_dpc_problem",
            extra={"reference_shape": getattr(reference_trajectory, "shape", None), "sim_step": ctrl_step,
                   "sim_time": sim_time})

        # build intial state
        initial_condition = DPCInitialCondition(initial_inputs, initial_outputs)

        # Call the solver directly and let unexpected exceptions propagate so real bugs aren't swallowed.
        result = self.dpc.solve(
            reference_trajectory, initial_condition, sim_step=ctrl_step, sim_time=sim_time
        )

        # Handle solver signalling failure via None (or tuple containing None) with a fallback.
        if result is None or (isinstance(result, tuple) and any(r is None for r in result)):
            msg = "DPC solver returned None (failed to find a solution). Using fallback: repeat last known input/output over the horizon."
            if getattr(self.ctrl, "debug", False):
                self.log.warning(msg, extra={"sim_step": ctrl_step, "sim_time": sim_time})
            horizon = getattr(self.ctrl, "prediction_horizon", initial_inputs.shape[1])
            last_u = initial_inputs[:, -1]
            last_y = initial_outputs[:, -1]
            inputs = np.tile(last_u.reshape(-1, 1), (1, horizon))
            outputs = np.tile(last_y.reshape(-1, 1), (1, horizon))
            trajectory_weights = np.zeros((self.output_dim, horizon))
            output_matrix_past = None
            output_matrix_future = None
            self.log.debug(
                "Fallback generated",
                extra={"horizon": horizon, "last_u": last_u.tolist() if hasattr(last_u, "tolist") else None,
                       "sim_step": ctrl_step}
            )
        else:
            (inputs, outputs, trajectory_weights, output_matrix_past, output_matrix_future, meta) = result

        if self.ctrl.debug_plot.enabled and self.ctrl.debug_plot.raw:

            # forward sim metadata to plotting for filename and logging
            self.debug_plot(reference_trajectory, initial_inputs, initial_outputs,
                            inputs, outputs, self.output_dim, output_matrix_past, output_matrix_future,
                            sim_step=ctrl_step, sim_time=sim_time)

        #input, output handling based on settings
        #todo notably we do not denormalize self, figure out if this affects the result
        if self.normalize:
            initial_inputs = self.denormalize_fcn(initial_inputs, self.input_mean, self.input_std, self.ctrl.num_inputs)
            initial_outputs = self.denormalize_fcn(initial_outputs, self.output_mean, self.output_std, self.output_dim)
            inputs = self.denormalize_fcn(inputs, self.input_mean, self.input_std, self.ctrl.num_inputs)
            outputs = self.denormalize_fcn(outputs, self.output_mean, self.output_std, self.output_dim)
            reference_trajectory = self.denormalize_fcn(reference_trajectory, self.output_mean, self.output_std, self.output_dim)
        if self.align:
            initial_outputs = self.unalign_fcn(initial_outputs, x0)
            outputs = self.unalign_fcn(outputs, x0)
            reference_trajectory = self.unalign_fcn(reference_trajectory, x0)

        accl = get_nparray_from_matrix(inputs[0, :])
        steer = get_nparray_from_matrix(inputs[1, :])

        x = get_nparray_from_matrix(outputs[0, :])
        y = get_nparray_from_matrix(outputs[1, :])
        v = get_nparray_from_matrix(outputs[2, :])
        yaw = get_nparray_from_matrix(outputs[3, :])

        self.predicted_x = x
        self.predicted_y = y

        try:
            self.log.info("Planner returned prediction heads", extra={
                "accl": accl[:5].tolist() if hasattr(accl, "__len__") else None,
                "steer": steer[:5].tolist() if hasattr(steer, "__len__") else None,
                "sim_step": ctrl_step,
                "sim_time": sim_time,
            })
        except Exception:
            self.log.warning("Failed to log prediction head")

        #debug plot
        if self.ctrl.debug_plot.enabled and not self.ctrl.debug_plot.raw:

            # forward sim metadata to plotting for filename and logging
            self.debug_plot(self.ref_path, initial_inputs, initial_outputs,
                            inputs, outputs, self.output_dim,
                            sim_step=ctrl_step, sim_time=sim_time)
        return accl, steer, x, y, v,yaw, meta

    def deques_to_padded_array(deques, pad_value=0.0):
        horizon = max((len(dq) for dq in deques), default=0)
        if horizon == 0:
            horizon = 3
        out = []
        for dq in deques:
            lst = list(dq)
            if len(lst) < horizon:
                lst = ([pad_value] * (horizon - len(lst))) + lst
            out.append(lst)
        return np.array(out)

    def vehicle_constraints(self, inputs, outputs):
        """
        Constraints in the SAME coordinate system as `inputs/outputs` entering the solver
        """
        constraints = []

        # inputs = [accl, delta]
        accl = inputs[0, :]
        delta = inputs[1, :]

        # 1) steering angle rate constraint in "delta per control step"
        constraints += [cvxpy.abs(cvxpy.diff(delta)) <= self.max_delta_step]

        # 2) input bounds
        constraints += [accl >= self.u_min[0], accl <= self.u_max[0]]
        constraints += [delta >= self.u_min[1], delta <= self.u_max[1]]

        # 3) output bounds (x,y,v,yaw) according to y_min/y_max
        for k in range(self.output_dim):
            constraints += [outputs[k, :] >= self.y_min[k], outputs[k, :] <= self.y_max[k]]

        return constraints

    def debug_plot(
            self,
            reference_trajectory,
            initial_inputs,
            initial_outputs,
            inputs,
            outputs,
            num_outputs,
            output_matrix_past=None,
            output_matrix_future=None,
            max_point_labels=20,
            annotate_points=True,
            sim_step: Optional[int] = None,
            sim_time: Optional[float] = None,
    ):
        """
        Simple live XY debug plot for vehicle DPC.
        """
        if self._debug_fig is None:
            return

        ax = self._debug_ax
        artists = self._debug_artists

        # --- convert to arrays ---
        ref = np.asarray(reference_trajectory)
        ini = np.asarray(initial_outputs)
        out = np.asarray(outputs)

        # assume shape (num_outputs, T)
        ini_xy = ini[0:2, :].T
        out_xy = out[0:2, :].T
        ref_xy = ref[0:2, :].T

        # --- update main trajectories ---
        artists["init"].set_data(ini_xy[:, 0], ini_xy[:, 1])
        artists["ref"].set_data(ref_xy[:, 0], ref_xy[:, 1])
        artists["pred"].set_data(out_xy[:, 0], out_xy[:, 1])

        # --- clear old sample lines ---
        for ln in artists["past"]:
            ln.remove()
        for ln in artists["fut"]:
            ln.remove()
        artists["past"].clear()
        artists["fut"].clear()

        # --- plot sample matrices if provided ---
        if output_matrix_past is not None:
            mat = np.asarray(output_matrix_past)
            T = mat.shape[0] // num_outputs
            x = mat[0::num_outputs, :]
            y = mat[1::num_outputs, :]
            for k in range(x.shape[1]):
                ln, = ax.plot(x[:, k], y[:, k], color="gray", alpha=0.25)
                artists["past"].append(ln)

        if output_matrix_future is not None:
            mat = np.asarray(output_matrix_future)
            T = mat.shape[0] // num_outputs
            x = mat[0::num_outputs, :]
            y = mat[1::num_outputs, :]
            for k in range(x.shape[1]):
                ln, = ax.plot(x[:, k], y[:, k], color="skyblue", alpha=0.25)
                artists["fut"].append(ln)

        # --- yaw arrays (assumes [x,y,*,yaw] layout) ---
        ref_yaw = np.asarray(ref[3, :]).reshape(-1)
        pred_yaw = np.asarray(out[3, :]).reshape(-1)

        # --- remove old quivers (if any) ---
        for a in artists.get("yaw_ref", []):
            a.remove()
        for a in artists.get("yaw_pred", []):
            a.remove()
        artists["yaw_ref"] = []
        artists["yaw_pred"] = []

        # --- draw new yaw arrows ---
        # pick stride so you don’t clutter (e.g., ~20 arrows max)
        ref_stride = max(1, int(np.ceil(len(ref_yaw) / 20)))
        pred_stride = max(1, int(np.ceil(len(pred_yaw) / 20)))

        # arrow length: tie it to axis scale so it looks reasonable
        # (use a fraction of current view width)
        x0, x1 = ax.get_xlim()
        L = 0.03 * max(1e-9, (x1 - x0))

        artists["yaw_ref"] = self._yaw_quiver(
            ax, ref_xy, ref_yaw, stride=ref_stride, L=L,
            alpha=0.8, linewidth=0.8
        )
        artists["yaw_pred"] = self._yaw_quiver(
            ax, out_xy, pred_yaw, stride=pred_stride, L=L,
            alpha=0.8, linewidth=0.8
        )

        # --- title ---
        title = "Vehicle DPC debug"
        if sim_step is not None:
            title += f" | step={sim_step}"
        if sim_time is not None:
            title += f" | t={sim_time:.2f}s"
        ax.set_title(title)

        #ax.relim()
        #ax.autoscale_view()
        lim = 20.0
        ax.set_xlim(ini_xy[-1,0]-lim, ini_xy[-1,0]+lim)
        ax.set_ylim(ini_xy[-1,1]-lim, ini_xy[-1,1]+lim)
        ax.set_aspect("equal", adjustable="box")

        # --- SAVE INSTEAD OF SHOW ---
        if self.debug_save_dir:
            # Save with step number (overwrite same file for latest)
            filepath = os.path.join(self.debug_save_dir, "latest_debug.png")

            # Also save a numbered version (keep last 10)
            if sim_step is not None:
                numbered_file = os.path.join(self.debug_save_dir, f"debug_step_{sim_step:05d}.png")
                self._debug_fig.savefig(numbered_file, dpi=100, bbox_inches='tight')

                # Keep only last 10 numbered files
                import glob
                debug_files = sorted(glob.glob(os.path.join(self.debug_save_dir, "debug_step_*.png")))
                if len(debug_files) > 1000:
                    for old_file in debug_files[:-1000]:
                        os.remove(old_file)

            # Always save the latest
            self._debug_fig.savefig(filepath, dpi=100, bbox_inches='tight')
            self.log.debug(f"Saved debug plot to {filepath}")

        # Clear the figure for next plot
        self._debug_fig.canvas.draw()

        # --- block or not ---
        #if bool(getattr(self.ctrl.debug_plot, "blocking", False)):
        #    plt.show()
        #else:
        #    plt.show(block=False)
        #    plt.pause(0.1)

    def _debug_plot_update_raw(
            self,
            reference_trajectory: np.ndarray,
            initial_outputs: np.ndarray,
            outputs: np.ndarray,
            num_outputs: int,
    ) -> None:
        if self._debug_fig_raw is None:
            return

        ax = self._debug_ax_raw
        artists = self._debug_artists_raw

        ref = np.asarray(reference_trajectory)
        ini = np.asarray(initial_outputs)
        out = np.asarray(outputs)

        ini_xy = ini[0:2, :].T
        out_xy = out[0:2, :].T
        ref_xy = ref[0:2, :].T

        artists["init"].set_data(ini_xy[:, 0], ini_xy[:, 1])
        artists["ref"].set_data(ref_xy[:, 0], ref_xy[:, 1])
        artists["pred"].set_data(out_xy[:, 0], out_xy[:, 1])

        # clear old sample lines if you ever add them for raw too
        for ln in artists["past"]:
            ln.remove()
        for ln in artists["fut"]:
            ln.remove()
        artists["past"].clear()
        artists["fut"].clear()

        ax.relim()
        ax.autoscale_view()
        self._debug_fig_raw.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)

    def _yaw_quiver(self, ax, pts: np.ndarray, yaws: np.ndarray,
                    stride: int = 1, L: float = 0.1,
                    alpha: float = 0.8, linewidth: float = 0.8):
        """
        Draw yaw arrows for points pts (Nx2) with headings yaws (N,).
        Returns a list of created matplotlib artists (so caller can .remove()).

        Args:
          ax: matplotlib Axes
          pts: (N,2) array of [x,y]
          yaws: (N,) array of yaw angles (radians)
          stride: draw every `stride`-th arrow
          L: arrow length in data units (will be scaled by current axis width if you choose)
          alpha, linewidth: passed to quiver
        """
        import numpy as np

        pts = np.asarray(pts, dtype=float)
        yaws = np.asarray(yaws, dtype=float).reshape(-1)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("pts must be shape (N,2)")
        if pts.shape[0] != yaws.shape[0]:
            # allow broadcasting if needed (but prefer explicit)
            minlen = min(pts.shape[0], yaws.shape[0])
            pts = pts[:minlen]
            yaws = yaws[:minlen]

        if stride <= 0:
            stride = 1
        xs = pts[::stride, 0]
        ys = pts[::stride, 1]
        angs = yaws[::stride]

        # vector components of arrows
        U = np.cos(angs) * L
        V = np.sin(angs) * L

        # create quiver: set scale_units='xy' and scale=1 so (U,V) are in data units
        q = ax.quiver(xs, ys, U, V,
                      angles='xy', scale_units='xy', scale=1,
                      width=linewidth * 0.002, alpha=alpha, color='k')

        return [q]