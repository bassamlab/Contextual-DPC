# sim/factory.py
from __future__ import annotations
from typing import Any, Optional
from .vehicle_simulation import VehicleSimulation

def make_vehicle_simulation(cfg: Any, *, track: Optional[Any] = None) -> VehicleSimulation:
    backend = cfg.system.simulation.backend

    if backend == "f1tenth":
        from .f1tenth_simulation import F1TenthSimulation  # local import by design
        # track creation stays where it is today (base experiment) or pass it in
        return F1TenthSimulation(cfg=cfg)

    if backend == "f1tenth_multibody":
        from .f1tenth_multibody_simulation import F1TenthMultibodySimulation  # local import by design
        return F1TenthMultibodySimulation(cfg=cfg)

    raise ValueError(f"Unknown simulation backend: {backend}")