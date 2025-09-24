import numpy as np

def figure_8():
    #### Initialize the simulation #############################
    R = .3
    INIT_XYZ = [0, 0, 1]
    num_wp = 250

    # Create a list of per-drone waypoint trajectories
    waypoints = np.zeros((num_wp, 3))

    for i in range(num_wp):
        t = (i / num_wp) * 2 * np.pi  # time parameter

        # 3D figure-8
        waypoints[i, 0] = R * np.sin(t) + INIT_XYZ[0]  # X
        waypoints[i, 1] = R * np.sin(t) * np.cos(t) + INIT_XYZ[1]  # Y
        waypoints[i, 2] = INIT_XYZ[2] + 0.2 * np.sin(2 * t)  # Z wiggle

    return waypoints