gpu = True # make sure this matches other 3 files
if gpu:
    import cupy as np
else:
    import numpy as np
import sys
import time
sys.path.append('../src/')
from SpectralAdvectionDiffusion import *
from matplotlib import pyplot as plt

## parameters ##
timestepper = 'SBDF'
# timestepper = 'RK3' # supposedly the more stable one

# Plotting parameters
plotting = 0

# General MFS parameters
wind_only = False
Ns_ratio = 3/6

# grid setup
dx = None
Lx = 12
Ly = 8
Lz = 8
stop_time = 12
nsteps_per_second = None
D = None
gamma = 1
c = 0

# initial conditions for C
source_location = np.array([2,4,4])
source_spread = 0.5 # seems like stability also depends on source spread.
source_type = 'puff'
n_copies = 10

# obstacle parameters
obstacle = True
shape_params = np.array([8,4,4,2,0]) # example parameters for sphere
# shape_params = np.array([8,4,4,2,1]) # example parameters for silo

# wind MFS parameters
uinf = None # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-.8 # only gonna work if r > 1.0
rs_wind_int = shape_params[3]+.2
Nb_wind = 328
Ns_wind_int_ratio = 0/6
z0 = 0.01
z_msr = 2.4

# concentration MFS parameters
rs_conc = shape_params[3]-.8
rs_conc_int = shape_params[3]-.5
Nb_conc = 144
Ns_conc_int_ratio = 0/6
sigma = 1. # this is for interior solution, not source spread
threshold = 1e-06

# boundary parameters
boundary_threshold = 1

dx = .5
uinf = np.array([1,0,0])
D = 1/8

##
starting_nsteps = 10
##

nstep_thresh = 1
unstable_ratio = 2
def binarysearch(starting_nsteps, highest_unstable_nsteps=0):
    nsteps_old = .1
    lowest_stable_nsteps = starting_nsteps

    stab_ratio = unstable_ratio+1
    while (stab_ratio > unstable_ratio) or np.isnan(stab_ratio): # get correct number for lowest_stable_nsteps
        lowest_stable_nsteps *= 2
        nsteps_per_second = lowest_stable_nsteps+0
        print(f'testing stability of nsteps = {nsteps_per_second}')
        h = simulate(
        gpu,
        timestepper,
        dx,
        Lx,
        Ly,
        Lz,
        stop_time,
        nsteps_per_second,
        D,
        gamma,
        c,

        # initial conditions for C
        n_copies,

        # obstacle parameters
        obstacle,
        shape_params,

        # wind MFS parameters
        uinf,
        rs_wind,
        rs_wind_int,
        Nb_wind,
        Ns_wind_int_ratio,
        z0,
        z_msr,

        # concentration MFS parameters
        rs_conc,
        rs_conc_int,
        Nb_conc,
        Ns_ratio, # affects both concentration and wind source points. Investigate this.
        Ns_conc_int_ratio, # only affects concentration interior as of now
        sigma,
        threshold,

        # boundary parameters
        boundary_threshold,

        wind_only
        )
        h.run(source_location, source_spread, source_type, plotting)
        stab_ratio = np.max(h.C) / np.max(h.C_initial)
        print(f'nsteps, stab ratio (initial search): {nsteps_per_second}, {stab_ratio}')

    print(f'lowest STABLE nsteps: {lowest_stable_nsteps}')
    nsteps_per_second = lowest_stable_nsteps/2
    while np.abs(highest_unstable_nsteps - lowest_stable_nsteps) > nstep_thresh:
        print(f'testing on middle point: {nsteps_per_second}')
        print(f'current highest unstable: {highest_unstable_nsteps}')
        print(f'current lowest stable: {lowest_stable_nsteps}')
        h = simulate(
        gpu,
        timestepper,
        dx,
        Lx,
        Ly,
        Lz,
        stop_time,
        nsteps_per_second,
        D,
        gamma,
        c,

        # initial conditions for C
        n_copies,

        # obstacle parameters
        obstacle,
        shape_params,

        # wind MFS parameters
        uinf,
        rs_wind,
        rs_wind_int,
        Nb_wind,
        Ns_wind_int_ratio,
        z0,
        z_msr,

        # concentration MFS parameters
        rs_conc,
        rs_conc_int,
        Nb_conc,
        Ns_ratio, # affects both concentration and wind source points. Investigate this.
        Ns_conc_int_ratio, # only affects concentration interior as of now
        sigma,
        threshold,

        # boundary parameters
        boundary_threshold,

        wind_only
        )
        h.run(source_location, source_spread, source_type, plotting)

        stab_ratio = np.max(h.C) / np.max(h.C_initial)
        if np.isnan(stab_ratio):
            stab_ratio = 2
        nsteps_old = nsteps_per_second + 0

        if stab_ratio >= unstable_ratio: # unstable
            print(f'simulation UNSTABLE at nsteps = {nsteps_per_second}')
            highest_unstable_nsteps = nsteps_old
            nsteps_per_second = (nsteps_old + lowest_stable_nsteps) / 2 # increase the steps/second
        if stab_ratio < unstable_ratio: # stable
            print(f'simulation STABLE at nsteps = {nsteps_per_second}')
            lowest_stable_nsteps = nsteps_old
            nsteps_per_second = (nsteps_old + highest_unstable_nsteps)/2

    print(f'lowest stable, highest unstable: ')
    print(f'{lowest_stable_nsteps}, {highest_unstable_nsteps}')

binarysearch(starting_nsteps=starting_nsteps)

print(f'dx, uinf, D')
print(dx, uinf[0], D)
print(timestepper)