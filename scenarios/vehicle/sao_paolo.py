import numpy as np
from f1tenth_gym.envs.track import Track

def SaoPaolo():

    # create environment
    # create sinusoidal reference line with custom velocity profile
    data = np.loadtxt("scenarios/vehicle/SaoPaulo_raceline.csv", delimiter=";")
    print(data.shape)
    xs = data[:,1]
    ys = data[:,2]
    #velxs = np.linspace(2.0, 2.0, 200)
    velxs = data[:,5]

    # create track from custom reference line
    return Track.from_refline(x=xs, y=ys, velx=velxs)
