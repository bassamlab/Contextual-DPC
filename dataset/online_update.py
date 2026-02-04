
def append(dataset, input_trajectory, output_trajectory):
    dataset.drop(0)
    dataset.append(input_trajectory, output_trajectory)

_UPDATE_FCNS = {
    "append": append,
}

def get_update_fcn(name: str):
    try:
        return _UPDATE_FCNS[name]
    except KeyError:
        raise ValueError(f"Unknown alignment method: {name}")