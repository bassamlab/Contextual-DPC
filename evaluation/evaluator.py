from typing import Any, Dict
import numpy as np


class Evaluator:
    def __init__(self, cfg) -> None:
        """
        cfg: Hydra DictConfig or a plain object with fields:
          - discard_first: int
          - reference_alignment: str in {"next", "same"}
        """
        self.cfg = cfg
        if getattr(cfg, "reference_alignment", "next") not in ("next", "same"):
            raise ValueError(f"Unknown reference_alignment={cfg.reference_alignment!r}")

    def evaluate(self, log) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        log = log.experiment

        T = int(log["state"].shape[0])
        results["num_steps"] = T

        discard_first = int(getattr(self.cfg, "discard_first", 0))
        discard_first = max(0, discard_first)

        # input energy (works without reference)
        if T > 0:
            results["valid_steps"] = int(max(0, T - discard_first))
            results["input_energy"] = float(np.sum(log["input"][discard_first:] ** 2))
        else:
            results["valid_steps"] = 0
            results["input_energy"] = 0.0

        # defaults for weighted metrics
        results["tracking_cost_weighted"] = None
        results["input_cost_weighted"] = None
        results["input_rate_cost_weighted"] = None
        results["total_cost_weighted"] = None

        # tracking metrics (only if reference exists)
        if getattr(log, "reference", None) is None:
            results["tracking_rmse"] = None
            results["tracking_mae"] = None
            return results

        x = log["state"]
        r = log["reference"]
        u = log["input"]
        alignment = getattr(self.cfg, "reference_alignment", "next")

        if alignment == "next":
            # reference[k] corresponds to state[k+1]
            x_cmp = x[discard_first + 1:]
            r_cmp = r[discard_first: -1]
            u_cmp = u[discard_first: -1]
        else:
            x_cmp = x[discard_first:]
            r_cmp = r[discard_first:]
            u_cmp = u[discard_first:]

        n = min(int(x_cmp.shape[0]), int(r_cmp.shape[0]), int(u_cmp.shape[0]))
        if n <= 0:
            results["tracking_rmse"] = None
            results["tracking_mae"] = None
            return results

        x_cmp = x_cmp[:n]
        r_cmp = r_cmp[:n]
        u_cmp = u_cmp[:n]

        e = x_cmp - r_cmp
        results["tracking_rmse"] = float(np.sqrt(np.mean(e ** 2)))
        results["tracking_mae"] = float(np.mean(np.abs(e)))

        # ----- weighted metrics (optional, only if context provides matrices) -----
        context = getattr(log, "context", None) or {}
        cost = context.get("cost", None)
        if not isinstance(cost, dict):
            return results

        q_k = cost.get("q_k", None)
        r_k = cost.get("r_k", None)
        r_dk = cost.get("r_dk", None)

        # tracking weighted cost: sum_k e_k^T Q e_k
        if q_k is not None:
            q_k = np.asarray(q_k, dtype=float)
            if q_k.ndim == 2 and q_k.shape[0] == q_k.shape[1] and q_k.shape[0] == e.shape[1]:
                results["tracking_cost_weighted"] = float(np.sum(np.einsum("bi,ij,bj->b", e, q_k, e)))

        # input weighted cost: sum_k u_k^T r_k u_k
        if r_k is not None:
            r_k = np.asarray(r_k, dtype=float)
            if r_k.ndim == 2 and r_k.shape[0] == r_k.shape[1] and r_k.shape[0] == u_cmp.shape[1]:
                results["input_cost_weighted"] = float(np.sum(np.einsum("bi,ij,bj->b", u_cmp, r_k, u_cmp)))

        # input-rate weighted cost: sum_k (Δu_k)^T r_dk (Δu_k)
        if r_dk is not None:
            r_dk = np.asarray(r_dk, dtype=float)
            if r_dk.ndim == 2 and r_dk.shape[0] == r_dk.shape[1] and r_dk.shape[0] == u_cmp.shape[1]:
                if u_cmp.shape[0] <= 1:
                    results["input_rate_cost_weighted"] = 0.0
                else:
                    du = np.diff(u_cmp, axis=0)
                    results["input_rate_cost_weighted"] = float(np.sum(np.einsum("bi,ij,bj->b", du, r_dk, du)))

        # total cost (sum available parts)
        total = 0.0
        any_part = False
        for k in ("tracking_cost_weighted", "input_cost_weighted", "input_rate_cost_weighted"):
            v = results[k]
            if v is not None:
                total += float(v)
                any_part = True
        if any_part:
            results["total_cost_weighted"] = float(total)

        return results