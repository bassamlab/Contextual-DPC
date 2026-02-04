
def append(dataset, input_trajectory, output_trajectory, meta=None):
    dataset.drop(0)
    dataset.append(input_trajectory, output_trajectory)

def reservoir(dataset, input_trajectory, output_trajectory, meta=None):
    rng = meta["rng"]
    t = meta["num_seen_trajectories"]
    K = dataset.input_matrix.shape[1]

    if rng.random() < K / t:
        idx = int(rng.integers(0, K))
        dataset.drop(idx)
        dataset.append(input_trajectory, output_trajectory)

_UPDATE_FCNS = {
    "append": append,
    "reservoir": reservoir,
}

def get_update_fcn(name: str):
    try:
        return _UPDATE_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")