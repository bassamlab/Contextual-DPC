from .drone_circular import DroneCircularPath
from .drone_stationary import DroneStationaryPath
from .PathFunction import PathFunction
from .random_spherical import DroneRandomSphericalPath
from .random_sine_superposition import DroneRandomSineSuperpositionPath
from .DroneSuperposedPath import DroneSuperposedPath
from .drone_perlin_path import DronePerlinPath

__all__ = [
    "DroneCircularPath",
    "DroneStationaryPath",
    "PathFunction",
    "DroneRandomSphericalPath",
    "DroneRandomSineSuperpositionPath",
    'DroneSuperposedPath',
    'DronePerlinPath'
]

import inspect

# Build a strict registry keyed by the exact class name.
_REGISTRY = {
    cls.__name__: cls
    for _name, cls in globals().items()
    if inspect.isclass(cls)
    and cls is not PathFunction
    and issubclass(cls, PathFunction)
}


def select_path(name: str, **kwargs):
    cls = _REGISTRY[name]  # let KeyError propagate if name not found
    return cls(**kwargs)