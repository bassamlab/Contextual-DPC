import numpy as np
from f1tenth_gym.envs.track import Track

def Scenario1():

    # create environment
    # create sinusoidal reference line with custom velocity profile
    xs = np.linspace(0, 100, 200)
    ys = np.linspace(0, 100, 200)
    velxs = np.linspace(3, 3, 200)

    # create track from custom reference line
    return Track.from_refline(x=xs, y=ys, velx=velxs)
