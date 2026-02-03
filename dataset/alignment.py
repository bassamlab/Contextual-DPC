from dataset.data_processing.matrix_ops import align_vehicle_data, align_drone_data
from dataset.data_processing.vehicle_data_processing import align_vehicle_outputs, unalign_vehicle_outputs
from dataset.data_processing.drone_data_processing import align_drone_outputs, unalign_drone_outputs

_TRAJECTORY_ALIGN_FCNS = {
    "pose": align_vehicle_outputs,
    "position": align_drone_outputs,
}

_TRAJECTORY_UNALIGN_FCNS = {
    "pose": unalign_vehicle_outputs,
    "position": unalign_drone_outputs,
}

_MATRIX_ALIGN_FCNS = {
    "pose": align_vehicle_data,
    "position": align_drone_data,
}

def get_align_fcn(name: str):
    try:
        return _TRAJECTORY_ALIGN_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")

def get_unalign_fcn(name: str):
    try:
        return _TRAJECTORY_UNALIGN_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")

def get_matrix_align_fcn(name: str):
    try:
        return _MATRIX_ALIGN_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")