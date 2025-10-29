"""
Various spread / distribution functions to convert normalized distances -> scores.
Provide get_spread_func(name, **params) to obtain a callable.
All functions accept an np.ndarray of normalized distances and return same-shaped scores.
"""
from typing import Callable, Dict, Any
import numpy as np
from numpy.typing import NDArray


def gaussian(x: NDArray[np.float64], sigma: float = 1.0) -> NDArray[np.float64]:
    # Standard gaussian-like decay: exp(-0.5*(x/sigma)^2)
    s = float(sigma) if sigma > 0 else 1.0
    return np.exp(-0.5 * (x / s) ** 2)


def laplace(x: NDArray[np.float64], b: float = 1.0) -> NDArray[np.float64]:
    # Laplace / double-exponential: exp(-|x|/b)
    b_ = float(b) if b > 0 else 1.0
    return np.exp(-np.abs(x) / b_)


def exponential(x: NDArray[np.float64], lam: float = 1.0) -> NDArray[np.float64]:
    # Exponential decay: exp(-lam * x) for x >= 0
    lam_ = float(lam) if lam > 0 else 1.0
    # ensure non-negative input (x is normalized distances, but guard anyway)
    xx = np.maximum(x, 0.0)
    return np.exp(-lam_ * xx)


def inverse_linear(x: NDArray[np.float64], eps: float = 1e-6) -> NDArray[np.float64]:
    # 1 / (1 + x)
    return 1.0 / (1.0 + x + float(eps))


def softmax_temperature(x: NDArray[np.float64], temperature: float = 1.0) -> NDArray[np.float64]:
    # convert distances to negative affinities and apply softmax-like scaling;
    # note: this returns unnormalized scores (use them as weights/probs afterwards)
    temp = float(temperature) if temperature > 0 else 1.0
    affinities = -x / temp
    # subtract max for numeric stability
    affinities = affinities - np.max(affinities)
    return np.exp(affinities)


def identity(x: NDArray[np.float64]) -> NDArray[np.float64]:
    # direct pass-through (useful for custom scoring or debugging)
    return x


_SPREAD_REGISTRY: Dict[str, Callable[..., Any]] = {
    "gaussian": gaussian,
    "laplace": laplace,
    "exponential": exponential,
    "inverse_linear": inverse_linear,
    "softmax": softmax_temperature,
    "identity": identity,
}


def get_spread_func(name: str, **params) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """
    Return a callable spread_func(x: np.ndarray) -> np.ndarray for given name.
    If name not found, falls back to gaussian.
    params are bound via a closure so the returned callable takes a single ndarray arg.
    """
    key = (name or "gaussian").lower()
    if key not in _SPREAD_REGISTRY:
        # fallback to gaussian
        base = gaussian
    else:
        base = _SPREAD_REGISTRY[key]

    def _bound(x):
        return base(x, **(params or {}))

    return _bound