from typing import Callable, Dict, Any, Optional
import numpy as np
from numpy.typing import NDArray

"""
Various spread / distribution functions to convert normalized distances -> scores.

Usage:
- Choose a spread via get_spread_func(name, scale=..., reference_score=...).
- Pass normalized distances x (same shape NDArray) to the returned callable.

Notes:
- reference_score must be strictly between 0 and 1 (exclusive).
- scale should be positive; but functions guard against non-positive scale.
"""

def _validate_reference_score(reference_score: float) -> None:
    if not (0.0 < reference_score < 1.0):
        raise ValueError("reference_score must be in (0, 1) (exclusive).")


def gaussian(
    x: NDArray[np.float64],
    scale: float = 1.0,
    reference_score: float = 0.5,
    sigma: Optional[float] = None,
) -> NDArray[np.float64]:
    """
    Gaussian-like kernel: exp(-0.5 * (x/sigma)^2)

    External control:
      - scale: the distance at which the function should equal reference_score.
      - reference_score: the desired value at x == scale (0 < reference_score < 1).

    If `sigma` is provided explicitly, it takes precedence.
    Otherwise sigma is computed so that f(x=scale) = reference_score:
      sigma = scale / sqrt(-2 * ln(reference_score))
    """
    _validate_reference_score(reference_score)
    if sigma is None:
        s = float(scale) if scale > 0.0 else 1.0
        # solve: exp(-0.5 * (scale/sigma)^2) == reference_score
        sigma = s / np.sqrt(-2.0 * np.log(reference_score))
    sigma = float(sigma) if sigma > 0.0 else 1.0
    return np.exp(-0.5 * (x / sigma) ** 2)


def laplace(
    x: NDArray[np.float64],
    scale: float = 1.0,
    reference_score: float = 0.5,
    b: Optional[float] = None,
) -> NDArray[np.float64]:
    """
    Laplace (double-exponential): exp(-|x|/b)

    If `b` provided, use it. Otherwise compute b so that f(scale)=reference_score:
      b = scale / -ln(reference_score)
    """
    _validate_reference_score(reference_score)
    if b is None:
        s = float(scale) if scale > 0.0 else 1.0
        b = s / (-np.log(reference_score))
    b_ = float(b) if b > 0 else 1.0
    return np.exp(-np.abs(x) / b_)


def exponential(
    x: NDArray[np.float64],
    scale: float = 1.0,
    reference_score: float = 0.5,
    lam: Optional[float] = None,
) -> NDArray[np.float64]:
    """
    Exponential decay: exp(-lam * x)

    If lam provided, use it. Otherwise compute lam so that f(scale)=reference_score:
      lam = -ln(reference_score) / scale
    """
    _validate_reference_score(reference_score)
    if lam is None:
        s = float(scale) if scale > 0.0 else 1.0
        lam = -np.log(reference_score) / s
    lam_ = float(lam) if lam > 0 else 1.0
    xx = np.maximum(x, 0.0)
    return np.exp(-lam_ * xx)


def inverse_linear(
    x: NDArray[np.float64],
    scale: float = 1.0,
    reference_score: float = 0.5,
    s_param: Optional[float] = None,
    eps: float = 1e-12,
) -> NDArray[np.float64]:
    """
    Inverse linear-style: 1 / (1 + x / s_param)

    If s_param provided, use it. Otherwise compute s_param so that:
      1 / (1 + scale / s_param) = reference_score
      -> s_param = scale / (1 / reference_score - 1)
    """
    _validate_reference_score(reference_score)
    if s_param is None:
        s = float(scale) if scale > 0.0 else 1.0
        denom = (1.0 / reference_score) - 1.0
        # avoid division by zero when reference_score == 1.0 (already guarded)
        s_param = s / denom if denom != 0.0 else s
    s_param = float(s_param) if s_param > 0 else 1.0
    return 1.0 / (1.0 + (x / s_param) + float(eps))


def softmax_temperature(
    x: NDArray[np.float64],
    scale: float = 1.0,
    reference_score: float = 0.5,
    temperature: Optional[float] = None,
) -> NDArray[np.float64]:
    """
    Convert distances to unnormalized affinities using a softmax-like temperature:
      affinities = exp(-x / temperature)

    If temperature provided, use it. Otherwise choose temperature so that:
      exp(-scale / temperature) == reference_score
      -> temperature = -scale / ln(reference_score)

    Note: returned values are unnormalized exponentials (use as weights).
    """
    _validate_reference_score(reference_score)
    if temperature is None:
        s = float(scale) if scale > 0.0 else 1.0
        temperature = -s / np.log(reference_score)
    temp = float(temperature) if temperature > 0 else 1.0
    affinities = -x / temp
    # subtract max for numeric stability
    affinities = affinities - np.max(affinities)
    return np.exp(affinities)


def identity(
    x: NDArray[np.float64],
    scale: Optional[float] = None,
    reference_score: Optional[float] = None,
) -> NDArray[np.float64]:
    """
    Identity-like behavior.

    Historically this returned x directly (useful for debugging). If a scale is
    provided, we instead return a linear decay mapped to [1, 0] with the default
    formula:
      f(x) = max(0, 1 - x / scale)
    so that f(scale) == 0. If you explicitly want the original identity (x),
    call identity(x, scale=None).

    Note: identity is not a typical "decay kernel" but is kept for completeness.
    """
    if scale is None:
        return x
    s = float(scale) if scale > 0.0 else 1.0
    return np.maximum(0.0, 1.0 - (x / s))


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

    Common binding parameters:
      - scale: float (the reference distance at which the function equals reference_score)
      - reference_score: float in (0,1) (value at x == scale)
    Function-specific internal params (if provided) override computed ones:
      - gaussian: sigma
      - laplace: b
      - exponential: lam
      - inverse_linear: s_param
      - softmax: temperature
      - identity: (scale is used to return linear decay)

    If name not found, falls back to gaussian.
    """
    key = (name or "gaussian").lower()
    base = _SPREAD_REGISTRY.get(key, gaussian)

    def _bound(x: NDArray[np.float64]) -> NDArray[np.float64]:
        # Pass through params dict to the underlying function. Underlying
        # function will handle precedence between explicit internals and scale.
        return base(x, **(params or {}))

    return _bound