import argparse
import numpy as np
import matplotlib.pyplot as plt

from experiment_logging.experiment_log import ExperimentLog
from evaluation.evaluator import Evaluator

def compute_cte(points, raceline):
    a = raceline[:-1, 1:3]
    b = raceline[1:, 1:3]
    ab = b - a
    ab_len2 = np.sum(ab * ab, axis=1)

    ap = points[:, None, :] - a[None, :, :]

    t = np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :]
    t = np.clip(t, 0.0, 1.0)

    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    diff = points[:, None, :] - proj
    dist2 = np.sum(diff * diff, axis=2)

    seg_idx = np.argmin(dist2, axis=1)

    err = np.sqrt(dist2[np.arange(len(points)), seg_idx])

    s0 = raceline[seg_idx, 0]
    s1 = raceline[seg_idx + 1, 0]
    progress = s0 + t[np.arange(len(points)), seg_idx] * (s1 - s0)

    return err, progress

class VehicleEvaluator(Evaluator):

    def _split_laps(self, progress: np.ndarray):
        """Split indices into laps based on progress reset."""
        lap_starts = [0]

        for i in range(1, len(progress)):
            if progress[i] < progress[i - 1]:
                lap_starts.append(i)

        lap_starts.append(len(progress))

        laps = []
        for i in range(len(lap_starts) - 1):
            laps.append(slice(lap_starts[i], lap_starts[i + 1]))

        return laps

    def tracking_error_statistics(self, log, bins=200):
        exp = log.experiment
        context = log.context

        pos = exp["state"][:, :2]
        raceline = context["raceline"]
        raceline = np.asarray(raceline).T

        err, progress = compute_cte(pos, raceline)

        # use logged progress only to split laps robustly
        lap_progress = exp["progress"]
        laps = self._split_laps(lap_progress)

        print(f"Identified {len(laps)} laps in log")

        if len(laps) <= 2:
            raise RuntimeError("Not enough completed laps for statistics")

        laps = laps[1:-1]

        print(f"Using {len(laps)} laps for statistics (ignored first and last)")

        track_length = np.max(raceline[:, 0])
        bins_edges = np.linspace(0, track_length, bins + 1)
        bins_center = 0.5 * (bins_edges[:-1] + bins_edges[1:])

        errors_per_bin = [[] for _ in range(bins)]

        for lap in laps:
            p_lap = progress[lap]  # interpolated raceline progress
            e_lap = err[lap]

            inds = np.digitize(p_lap, bins_edges) - 1

            lap_max = np.full(bins, -np.inf)

            for i, b in enumerate(inds):
                if 0 <= b < bins:
                    lap_max[b] = max(lap_max[b], e_lap[i])

            for b in range(bins):
                if lap_max[b] > -np.inf:
                    errors_per_bin[b].append(lap_max[b])

        mean_err = np.array([
            np.mean(v) if len(v) else np.nan for v in errors_per_bin
        ])

        max_err = np.array([
            np.max(v) if len(v) else np.nan for v in errors_per_bin
        ])

        return bins_center, mean_err, max_err

    def plot_tracking_error_vs_progress(self, log, save=None):

        p, mean_err, max_err = self.tracking_error_statistics(log)

        plt.figure(figsize=(8, 4))

        plt.plot(p, mean_err, label="mean error")
        plt.plot(p, max_err, label="max error", alpha=0.7)

        plt.xlabel("Track progress [m]")
        plt.ylabel("Position tracking error [m]")
        plt.title("Tracking error vs progress (mean/max over laps)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        if save is not None:
            plt.savefig(save, dpi=150)
            print(f"Saved plot to {save}")
        else:
            plt.show()


# --------------------------------------------------
# CLI
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Vehicle log evaluator")

    parser.add_argument("log", type=str, help="Path to experiment_log.npz")

    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save the plot instead of showing it",
    )

    args = parser.parse_args()

    log = ExperimentLog.load(args.log)

    class DummyCfg:
        discard_first = 0
        reference_alignment = "next"

    evaluator = VehicleEvaluator(DummyCfg())

    evaluator.plot_tracking_error_vs_progress(log, save=args.save)


if __name__ == "__main__":
    main()