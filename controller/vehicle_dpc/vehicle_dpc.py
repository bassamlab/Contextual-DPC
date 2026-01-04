# General
from copy import deepcopy
from typing import Optional, Tuple
import os

import cvxpy
import numpy as np

# controller
from controller.base.dpc import DPC, DPCdata, DPCWeights
from controller.data_processing.matrix_ops import (
    normalize_inputs,
    normalize_outputs,
    denormalize_inputs,
    denormalize_outputs,
    get_nparray_from_matrix,
)
from controller.vehicle_dpc.vehicle_data_processing import (
    align_vehicle_outputs,
    unalign_vehicle_outputs,
    align_vehicle_inputs,
    unalign_vehicle_inputs,
)

# plot imports
from matplotlib import cm
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

# logging imports
from experiment.vehicle.vehicle_data_logger import CustomVehicleLogger as DataLogger
import logging
topic = 'vehicle_dpc' # topic for logger

class VehicleDPC:
    def __init__(self, data: np.ndarray, cfg,
                 data_logger: Optional[DataLogger] = None
                 ):
        self.cfg = cfg
        self.ctrl = self.cfg.controller
        self.log = logging.getLogger(topic)
        self.data_logger = data_logger
        self.data_logger.add_tracked_stat('[VehicleDPC]_solver_result') #adding tracking variables to datalogger
        self.total_loops = 0
        self.ref_time_s = 0.0
        self.ref_path = None
        self.predicted_x = None
        self.predicted_y = None
        self.waypoints = None

        # Building weight matrices
        if self.ctrl.control_affine:
            self.output_dim = self.ctrl.num_outputs + self.ctrl.num_inputs
            self.q_k = np.diag(np.concatenate((np.diag(np.array(self.ctrl.q_k)), np.diag(np.array(self.ctrl.r_k)))))
            self.q_fk = np.diag(np.concatenate((np.diag(np.array(self.ctrl.q_fk)), np.diag(np.array(self.ctrl.r_k)))))
            self.r_k = np.array(self.ctrl.r_dk)
            self.r_dk = np.zeros_like(self.ctrl.r_dk)
        else:
            self.output_dim = self.ctrl.num_outputs
            self.q_k = np.array(self.ctrl.q_k)
            self.q_fk = np.array(self.ctrl.q_fk)
            self.r_k = np.array(self.ctrl.r_k)
            self.r_dk = np.array(self.ctrl.r_dk)

        self.dpc_weights = DPCWeights(
            q_k=self.q_k,
            q_fk=self.q_fk,
            r_k=self.r_k,
            r_dk=self.r_dk,
        )

        data_matrix = DPCdata(
            input_matrix=data["input_matrix"],
            output_matrix=data["output_matrix"],
        )

        # Loading normalization stats
        if 'normalization_stats' in data:
            stats = data['normalization_stats']
            self.input_mean = stats["input_mean"]
            self.input_std = stats["input_std"]
            self.output_mean = stats["output_mean"]
            self.output_std = stats["output_std"]

        # ---- bounds for constraints (always derived from controller config) ----
        u_min = np.asarray(self.ctrl.u_min, dtype=float)  # [accl, delta]
        u_max = np.asarray(self.ctrl.u_max, dtype=float)
        y_min = np.asarray(self.ctrl.y_min, dtype=float)  # [x, y, v, yaw] (or longer if you extend outputs)
        y_max = np.asarray(self.ctrl.y_max, dtype=float)

        # delta rate bound: env acts on steering *velocity*, but DPC uses steering *angle* (delta)
        action_dt = float(getattr(getattr(self.ctrl, "action_interface", {}), "dt", 0.1))
        steerv_max = float(getattr(getattr(self.ctrl, "action_interface", {}), "steerv_max", 3.141592653589793))
        max_delta_step = steerv_max * action_dt  # |delta_k - delta_{k-1}| per control step

        if self.ctrl.normalization:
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
            data=data_matrix,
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
        VehicleDPC_plan_log = {} #creating empty log for data_logger()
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

        if self.ctrl.alignment:
            u0 = initial_inputs[:, -1].copy()
            x0 = initial_outputs[:, -1].copy()
            initial_inputs = align_vehicle_inputs(initial_inputs, u0, x0)
            initial_outputs = align_vehicle_outputs(initial_outputs, x0)
            reference_trajectory = align_vehicle_outputs(reference_trajectory, x0)
            self.log.debug("Aligned initial inputs/outputs/reference", extra={"u0_shape": getattr(u0, "shape", None), "x0_shape": getattr(x0, "shape", None)})

        if self.ctrl.normalization:
            initial_inputs = normalize_inputs(initial_inputs, self.input_mean, self.input_std, self.ctrl.num_inputs)
            initial_outputs = normalize_outputs(initial_outputs, self.output_mean, self.output_std, self.output_dim)
            reference_trajectory = normalize_outputs(reference_trajectory, self.output_mean, self.output_std, self.output_dim)
            self.log.debug("Normalized initial inputs/outputs/reference")

        # call solver (DPC) and forward sim metadata
        self.log.debug(
            "Calling DPC.solve_dpc_problem",
            extra={"reference_shape": getattr(reference_trajectory, "shape", None), "sim_step": ctrl_step,
                   "sim_time": sim_time})

        # Call the solver directly and let unexpected exceptions propagate so real bugs aren't swallowed.
        result = self.dpc.solve_dpc_problem(
            reference_trajectory, initial_inputs, initial_outputs, sim_step=ctrl_step, sim_time=sim_time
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
            (inputs, outputs, trajectory_weights, output_matrix_past, output_matrix_future) = result

        #debug plot
        if self.ctrl.debug_plot:
            try:
                # forward sim metadata to plotting for filename and logging
                self.debug_plot(reference_trajectory, initial_inputs, initial_outputs,
                                inputs, outputs, self.output_dim, output_matrix_past, output_matrix_future,
                                sim_step=ctrl_step, sim_time=sim_time)
            except Exception:
                self.log.debug("debug_plot raised an exception; continuing without plot")

        #input, output handling based on settings
        #todo notably we do not denormalize self, figure out if this affects the result
        if self.ctrl.normalization:
            inputs = denormalize_inputs(inputs, self.input_mean, self.input_std, self.ctrl.num_inputs)
            outputs = denormalize_outputs(outputs, self.output_mean, self.output_std, self.output_dim)
        if self.ctrl.alignment:
            inputs = unalign_vehicle_inputs(inputs, u0, x0)
            outputs = unalign_vehicle_outputs(outputs, x0)
        if self.ctrl.control_affine:
            accl = get_nparray_from_matrix(outputs[4, :])
            steer = get_nparray_from_matrix(outputs[5, :])
        else:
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

        self.data_logger.stats_log(VehicleDPC_plan_log) #saving the logged results
        return accl, steer, x, y, v,yaw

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

    def vehicle_constraints(self, initial_incremental_inputs, initial_extended_outputs, inputs, outputs):
        """
        Constraints in the SAME coordinate system as `inputs/outputs` entering the solver:
          - if normalization=True -> bounds already normalized in __init__
          - else -> physical bounds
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
        Here comes are short explenetation
        """
        # Convert to arrays
        ref = np.array(reference_trajectory)
        ini = np.array(initial_outputs)
        out = np.array(outputs)

        # Helper for saving
        def _save_fig(fig_obj):
            try:
                output_root = getattr(self.data_logger, "OUTPUT_FOLDER", None)
                if not output_root:
                    # If no data_logger path, fallback to current working directory
                    output_root = os.getcwd()
                    try:
                        self.log.debug("data_logger has no OUTPUT_FOLDER; falling back to cwd",
                                          extra={"cwd": output_root})
                    except Exception:
                        pass
                subdir = os.path.join(output_root, "trajectory_debug")
                os.makedirs(subdir, exist_ok=True)
                if sim_step is not None:
                    fname = f"trajectory_debug_step_{sim_step}.png"
                elif sim_time is not None:
                    try:
                        fname = f"trajectory_debug_time_{float(sim_time):.3f}.png"
                    except Exception:
                        fname = f"trajectory_debug_time_{sim_time}.png"
                else:
                    fname = "trajectory_debug.png"
                fullpath = os.path.join(subdir, fname)
                fig_obj.savefig(fullpath, dpi=200)
                plt.close(fig_obj)
                try:
                    self.log.info("Saved debug plot",
                                     extra={"path": fullpath, "sim_step": sim_step, "sim_time": sim_time})
                except Exception:
                    pass
            except Exception:
                # If saving fails, log but don't raise
                try:
                    self.log.warning("Failed to save debug plot")
                except Exception:
                    pass

        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")

        # compute T_ini and T_out
        T_ini = ini.shape[1]
        T_out = out.shape[1]

        # Colormaps for initial vs predicted/out
        cmap = cm.get_cmap("plasma", max(4, T_ini + T_out))
        colors_ini = cmap(np.linspace(0.0, 0.45, max(1, T_ini)))
        colors_out = cmap(np.linspace(0.55, 1.0, max(1, T_out)))
        colors_ref = cmap(np.linspace(0.0, 0.25, max(1, T_out)))

        # --- plotting initial trajectory, predicted output, reference trajectory ---
        _plot_path(ax, ini, colors_ini)
        _plot_path(ax, out, colors_out)
        _plot_path(ax, ref, colors_ref)

        # --- plotting sample matrices ----
        _plot_matrix_paths(ax, output_matrix_past, 'gray', num_outputs)
        _plot_matrix_paths(ax, output_matrix_future, 'skyblue', num_outputs)

        # Annotations for points: sparsify to avoid overlap
        if annotate_points:
            def sparse_indices(length, max_labels_allowed):
                if length <= max_labels_allowed:
                    return list(range(length))
                step = max(1, int(np.ceil(length / max_labels_allowed)))
                return list(range(0, length, step))

            if T_ini > 0:
                idxs = sparse_indices(T_ini, max_point_labels // 2)
                for i in idxs:
                    x, y, z = ini[:, i]
                    ax.text(x, y, z + 0.02, f"I{i}", color="black", fontsize=8)

            if T_out > 0:
                idxs = sparse_indices(T_out, max_point_labels)
                for i in idxs:
                    x, y, z = out[:, i]
                    ax.text(x, y, z + 0.02, f"P{i}", color="black", fontsize=8)

            if T_ini > 0:
                s = ini[:, 0]
                ax.scatter(s[0], s[1], s[2], color="green", s=60, marker="o", label="Start")
                ax.text(s[0], s[1], s[2] + 0.04, "Start", color="green", fontsize=9)

            if T_out > 0:
                e = out[:, -1]
                ax.scatter(e[0], e[1], e[2], color="red", s=60, marker="s", label="Predicted End")
                ax.text(e[0], e[1], e[2] + 0.04, "Pred End", color="red", fontsize=9)

        # Labels, title, legend
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("Trajectory: initial -> predicted (with sample matrices)")

        # Build legend elements explicitly to avoid duplicates and ensure good labels
        try:
            rep_color = colors_out[len(colors_out) // 2]
        except Exception:
            rep_color = cm.viridis(0.8)

        legend_elements = [
            Line2D([0], [0], color="black", lw=1.2, linestyle="--", label="Reference Path"),
            Line2D([0], [0], color="green", marker="o", linestyle="None", label="Start"),
            Line2D([0], [0], color="red", marker="s", linestyle="None", label="Predicted End"),
            Line2D([0], [0], color="gray", lw=2, label="Past Samples"),
            Line2D([0], [0], color="skyblue", lw=2, label="Future Samples"),
            Line2D([0], [0], color=rep_color, lw=3, label="Predicted Trajectory"),
        ]
        ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(0.0, 1.0))

        plt.tight_layout()
        # save and close instead of plt.show()
        _save_fig(fig)

def _plot_path(ax, path, colors):
    rep_color = colors[len(colors) // 2]
    ax.plot(path[0, :], path[1, :], path[2, :],
            color=rep_color, linewidth=2.0, alpha=0.9, label="Predicted Trajectory")

    # scatter predicted points
    ax.scatter(path[0, :], path[1, :], path[2, :],
        color=colors, s=40, marker="o", alpha=0.95, edgecolor="k", linewidth=0.2)

def _plot_matrix_paths(ax, matrix, color, dim):
    # Plot samples from output_matrix_past (if provided) as thin polylines that follow the whole sample trajectory
    T = int(matrix.shape[0] // dim)

    for i in range(matrix.shape[1]):
        try:
            traj = matrix[:, i].reshape(T, dim)
        except Exception:
            # skip malformed column
            continue
        # plot entire polyline (trajectory over time)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                color=color, alpha=0.35, linewidth=0.8,
                label="_nolegend_" if i > 0 else "Past Samples")
        ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], color=color, s=10, alpha=0.6)
        ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color=color, s=10, alpha=0.6)