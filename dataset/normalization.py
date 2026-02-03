from dataset.data_processing.matrix_ops import normalize_data, normalize_trajectory, denormalize_trajectory

_MATRIX_NORMALIZATION_FCNS = {
    "z_score": normalize_data,
}

_TRAJECTORY_NORMALIZATION_FCNS = {
    "z_score": normalize_trajectory,
}

_TRAJECTORY_DENORMALIZATION_FCNS = {
    "z_score": denormalize_trajectory,
}

def get_matrix_normalize_fcn(name: str):
    try:
        return _MATRIX_NORMALIZATION_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")

def get_trajectory_normalize_fcn(name: str):
    try:
        return _TRAJECTORY_NORMALIZATION_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")

def get_trajectory_denormalize_fcn(name: str):
    try:
        return _TRAJECTORY_DENORMALIZATION_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")