from pathlib import Path
from typing import Optional, Union
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from experiment_logging.experiment_log import ExperimentLog


class LogReplayer:
    """Replays a saved ExperimentLog for offline analysis and visualization."""

    def __init__(self, log: ExperimentLog):
        self._log = log
        self._dpc = log.dpc
        self._num_outputs = log.context.get("num_outputs", 4)  # fallback to 4

        self._debug_fig = None
        self._debug_ax = None
        self._debug_artists = None

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "LogReplayer":
        return cls(ExperimentLog.load(path))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _ensure_dpc(self) -> None:
        if self._dpc is None:
            raise ValueError("No DPC steps in this log.")

    def _num_steps(self) -> int:
        self._ensure_dpc()
        return len(self._dpc["time"])

    def _get_step(self, step: int) -> dict:
        """Extract all arrays for a single DPC step by index."""
        self._ensure_dpc()

        def _get(key):
            val = self._dpc.get(key)
            return val[step] if val is not None else None

        return {
            "t":                    self._dpc["time"][step],
            "initial_inputs":       _get("initial_inputs"),
            "initial_outputs":      _get("initial_outputs"),
            "reference_trajectory": _get("reference_trajectory"),
            "future_inputs":        _get("future_inputs"),
            "future_outputs":       _get("future_outputs"),
            "output_slack_past":    _get("output_slack_past"),
            "output_slack_future":  _get("output_slack_future"),
            "output_matrix_past":   _get("output_matrix_past"),
            "output_matrix_future": _get("output_matrix_future"),
        }

    # ------------------------------------------------------------------
    # Plot setup (mirrors online debug plot init)
    # ------------------------------------------------------------------

    def _setup_figure(self):
        if self._debug_fig is not None:
            return

        fig, ax = plt.subplots(figsize=(10, 8))
        self._debug_fig = fig
        self._debug_ax = ax

        init_line,  = ax.plot([], [], "g.-",  label="initial outputs")
        ref_line,   = ax.plot([], [], "b.-",  label="reference")
        pred_line,  = ax.plot([], [], "r.-",  label="predicted outputs")
        init_ws_line, = ax.plot([], [], "g--", alpha=0.9, label="initial outputs (+slack)")
        pred_ws_line, = ax.plot([], [], "r--", alpha=0.9, label="predicted outputs (+slack)")

        ax.legend()
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="box")

        self._debug_artists = {
            "init": init_line,
            "ref":  ref_line,
            "pred": pred_line,
            "init_ws": init_ws_line,
            "pred_ws": pred_ws_line,
            "past": [],
            "fut":  [],
            "yaw_ref":  [],
            "yaw_pred": [],
        }

    # ------------------------------------------------------------------
    # Single step plot (mirrors online debug_plot)
    # ------------------------------------------------------------------

    def plot_step(self, step: int) -> None:
        self._ensure_dpc()
        self._setup_figure()

        n = self._num_steps()
        if not (0 <= step < n):
            raise IndexError(f"step={step} out of range [0, {n})")

        self._render_step(self._get_step(step), sim_step=step)

        plt.tight_layout()
        plt.show()

    def _render_step(self, s: dict, sim_step: Optional[int] = None) -> None:
        ax = self._debug_ax
        artists = self._debug_artists
        num_outputs = self._num_outputs

        ref = np.asarray(s["reference_trajectory"])   # (num_outputs, T)
        ini = np.asarray(s["initial_outputs"])        # (num_outputs, T)
        out = np.asarray(s["future_outputs"])         # (num_outputs, T)
        ini_slack = s.get("output_slack_past")
        out_slack = s.get("output_slack_future")

        def _reshape_output_block(v):
            if v is None:
                return None
            a = np.asarray(v)
            if a.ndim == 2 and a.shape[0] == num_outputs:
                return a
            flat = a.reshape(-1, order="F")
            if flat.size % num_outputs != 0:
                return None
            return flat.reshape((num_outputs, flat.size // num_outputs), order="F")

        ini_slack = _reshape_output_block(ini_slack)
        out_slack = _reshape_output_block(out_slack)

        ini_xy = ini[0:2, :].T
        out_xy = out[0:2, :].T
        ref_xy = ref[0:2, :].T

        artists["init"].set_data(ini_xy[:, 0], ini_xy[:, 1])
        artists["ref"].set_data(ref_xy[:, 0], ref_xy[:, 1])
        artists["pred"].set_data(out_xy[:, 0], out_xy[:, 1])

        if ini_slack is not None and ini_slack.shape == ini.shape:
            ini_ws = ini + ini_slack
            ini_ws_xy = ini_ws[0:2, :].T
            artists["init_ws"].set_data(ini_ws_xy[:, 0], ini_ws_xy[:, 1])
        else:
            artists["init_ws"].set_data([], [])

        if out_slack is not None and out_slack.shape == out.shape:
            out_ws = out + out_slack
            out_ws_xy = out_ws[0:2, :].T
            artists["pred_ws"].set_data(out_ws_xy[:, 0], out_ws_xy[:, 1])
        else:
            artists["pred_ws"].set_data([], [])

        # --- clear old sample lines ---
        for ln in artists["past"]:
            ln.remove()
        for ln in artists["fut"]:
            ln.remove()
        artists["past"].clear()
        artists["fut"].clear()

        if s["output_matrix_past"] is not None:
            mat = np.asarray(s["output_matrix_past"])
            x = mat[0::num_outputs, :]
            y = mat[1::num_outputs, :]
            for k in range(x.shape[1]):
                ln, = ax.plot(x[:, k], y[:, k], color="gray", alpha=0.25)
                artists["past"].append(ln)

        if s["output_matrix_future"] is not None:
            mat = np.asarray(s["output_matrix_future"])
            x = mat[0::num_outputs, :]
            y = mat[1::num_outputs, :]
            for k in range(x.shape[1]):
                ln, = ax.plot(x[:, k], y[:, k], color="skyblue", alpha=0.25)
                artists["fut"].append(ln)

        # --- yaw ---
        for a in artists.get("yaw_ref", []):
            a.remove()
        for a in artists.get("yaw_pred", []):
            a.remove()
        artists["yaw_ref"] = []
        artists["yaw_pred"] = []

        ref_yaw  = ref[3, :].reshape(-1)
        pred_yaw = out[3, :].reshape(-1)
        x0, x1  = ax.get_xlim()
        L = 0.03 * max(1e-9, x1 - x0)

        ref_stride  = max(1, int(np.ceil(len(ref_yaw)  / 20)))
        pred_stride = max(1, int(np.ceil(len(pred_yaw) / 20)))

        artists["yaw_ref"]  = self._yaw_quiver(ax, ref_xy,  ref_yaw,  stride=ref_stride,  L=L)
        artists["yaw_pred"] = self._yaw_quiver(ax, out_xy, pred_yaw, stride=pred_stride, L=L)

        # --- axis limits & title ---
        lim = 2.0
        ax.set_xlim(ini_xy[-1, 0] - lim, ini_xy[-1, 0] + lim)
        ax.set_ylim(ini_xy[-1, 1] - lim, ini_xy[-1, 1] + lim)

        title = "Vehicle DPC replay"
        if sim_step is not None:
            title += f" | step={sim_step}"
        title += f" | t={s['t']:.2f}s"
        ax.set_title(title)

    @staticmethod
    def _yaw_quiver(ax, xy, yaw, stride=1, L=0.5, alpha=0.8, linewidth=0.8):
        artists = []
        for i in range(0, len(yaw), stride):
            dx = L * np.cos(yaw[i])
            dy = L * np.sin(yaw[i])
            q = ax.annotate(
                "", xy=(xy[i, 0] + dx, xy[i, 1] + dy), xytext=(xy[i, 0], xy[i, 1]),
                arrowprops=dict(arrowstyle="->", color="black", lw=linewidth, alpha=alpha),
            )
            artists.append(q)
        return artists

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------

    def animate(self, output_path: Optional[Union[str, Path]] = None, fps: int = 10) -> None:
        self._ensure_dpc()
        self._setup_figure()

        n = self._num_steps()

        def _update(frame):
            self._render_step(self._get_step(frame), sim_step=frame)
            return []

        ani = animation.FuncAnimation(
            self._debug_fig, _update, frames=n, interval=1000 // fps, blit=False
        )

        if output_path is not None:
            ani.save(str(output_path), writer="ffmpeg", fps=fps)
        else:
            plt.tight_layout()
            plt.show()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Replay a saved DPC experiment log.")
    parser.add_argument("path", type=str, help="Path to the .npz log file")
    parser.add_argument("--step", type=int, default=None, help="Plot a single step index")
    parser.add_argument("--animate", action="store_true", help="Animate all steps")
    parser.add_argument("--output", type=str, default=None, help="Save animation to file (mp4 or gif)")
    parser.add_argument("--fps", type=int, default=10, help="Animation frames per second")
    args = parser.parse_args()

    replayer = LogReplayer.from_file(args.path)
    print(f"Loaded log with {replayer._num_steps()} DPC steps.")

    if args.step is not None:
        replayer.plot_step(args.step)
    elif args.animate or args.output:
        replayer.animate(output_path=args.output, fps=args.fps)
    else:
        # default: animate interactively
        replayer.animate()
