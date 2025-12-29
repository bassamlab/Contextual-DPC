import numpy as np
from f1tenth_gym.envs.track import Track

def Scenario3():

    # create environment
    # create sinusoidal reference line with custom velocity profile
    data = np.loadtxt("../planning/Spielberg_raceline.csv", delimiter=";")
    print(data[:,0])
    print(data[:,1])
    print(data[:,2])
    xs = data[:,0]
    ys = data[:,1]
    #velxs = np.linspace(2.0, 2.0, 200)
    velxs = data[:,2]

    # create track from custom reference line
    return Track.from_refline(x=xs, y=ys, velx=velxs)
