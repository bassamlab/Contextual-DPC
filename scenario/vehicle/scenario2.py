import numpy as np
from f1tenth_gym.envs.track import Track

def Scenario2():

    # create environment
    # create sinusoidal reference line with custom velocity profile
    xs = np.linspace(0, 100, 200)
    ys = np.cos(xs / 4.0) * 5.0 #+ 0.1*(np.random.rand(200) - np.random.rand(200))
    ys[-1] = 200
    #velxs = np.linspace(2.0, 2.0, 200)
    velxs = 3.0 * (1 + (np.abs(np.cos(xs / 2.0))))

    # create track from custom reference line
    return Track.from_refline(x=xs, y=ys, velx=velxs)
