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
import pandas as pd
import Ofpp

## parameters ##
uinf = np.array([6,0,0])
stop_time = 10 # for cfd comp
# stop_time = 4 # for leakage comp
timestepper = 'RK3' # supposedly the more stable one

# Plotting parameters
plotting = None # defined below

# General MFS parameters
wind_only = False

## grid setup
dx = 0.00000 # these are placeholder values
Lx = 16 # for leakage tests
Ly = 8
Lz = 8
stop_time = stop_time
nsteps_per_second = 0.00000
D = 0.00000
gamma = 1
c = 0

# initial conditions for C
source_location = np.array([2,Ly/2,2])
source_spread = .5 # seems like stability also depends on source spread.
source_type = 'puff'
n_copies = 10

# obstacle parameters
obstacle = False
shape_params = np.array([12,Ly/2,4,2,1])

# wind MFS parameters
uinf = uinf # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-.8
rs_wind_int = shape_params[3]+.2
Nb_wind = 328
Ns_wind_ratio = 3/6
Ns_wind_int_ratio = 3/6
z0 = 0.00
z_msr = 2.4

# parameters that control getting the CFD windfield data
## currently doesn't work if obstacle = false
interpolate_wind_from_data = 0 # if this is 0, use potential flow
wind_data_points_pathstr = 'C:/Users/sedox/OneDrive/Documents/silo_condensed/system/CellCenters1.csv'
wind_data_values_pathstr = f'C:/Users/sedox/OneDrive/Documents/silo_condensed/{uinf[0]}/U'
wind_data_points = pd.read_csv(wind_data_points_pathstr)
wind_data_points = wind_data_points[['Result_0', 'Result_1', 'Result_2']].to_numpy()
wind_data_points = np.array(wind_data_points) + np.array([shape_params[0], shape_params[1], shape_params[0]*0])
wind_data_values = Ofpp.parse_internal_field(wind_data_values_pathstr)
wind_data_values = np.array(wind_data_values)

# concentration MFS parameters
rs_conc = shape_params[3]-0.8
Nb_conc = 564
Ns_conc_ratio = 3/6
Ns_conc_int_ratio = 3/6
surface_interp_type = 2 # 1 = linear, 2 = quadratic, ...
solve_method = 'lsqr'
svd_thresh = 1e-08
max_dist_thresh = 4*dx

# interior extension for homogeneous concentration solution
sigma = 1. # this is for interior solution, not source spread
Nb_conc_int = 12
threshold = 1e-16
use_deriv_for_int = False
interior_extension_function = np.array([1,.3,.2]) # interior_extension_function[0] = 0 for biharmonic, 1 for gaussian.
rs_conc_int = shape_params[3] # remember to change this based on interior function.
rs_ratio = 0.9 # used for calculating axisymmetric MFS points
use_int = 'axisymmetric'

# boundary parameters
boundary_threshold = 1

# diagnostic parameters
Nb_conc_eval = 1038

dx = .3
uinf = np.array([1,0,0])
D = 0.5

##
starting_nsteps = 20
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
        Ns_wind_ratio,
        Ns_wind_int_ratio,
        z0,
        z_msr,
        interpolate_wind_from_data,
        wind_data_points,
        wind_data_values,

        # concentration MFS parameters
        rs_conc,
        rs_conc_int,
        rs_ratio,
        Nb_conc,
        Ns_conc_ratio, # affects both concentration and wind source points. Investigate this.
        Nb_conc_int,
        Ns_conc_int_ratio, # only affects concentration interior as of now
        sigma,
        threshold,
        use_deriv_for_int,
        interior_extension_function,
        use_int,
        surface_interp_type,
        solve_method,
        svd_thresh,
        max_dist_thresh,

        # boundary parameters
        boundary_threshold,

        # diagnostic parameters
        Nb_conc_eval,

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
        Ns_wind_ratio,
        Ns_wind_int_ratio,
        z0,
        z_msr,
        interpolate_wind_from_data,
        wind_data_points,
        wind_data_values,

        # concentration MFS parameters
        rs_conc,
        rs_conc_int,
        rs_ratio,
        Nb_conc,
        Ns_conc_ratio, # affects both concentration and wind source points. Investigate this.
        Nb_conc_int,
        Ns_conc_int_ratio, # only affects concentration interior as of now
        sigma,
        threshold,
        use_deriv_for_int,
        interior_extension_function,
        use_int,
        surface_interp_type,
        solve_method,
        svd_thresh,
        max_dist_thresh,

        # boundary parameters
        boundary_threshold,

        # diagnostic parameters
        Nb_conc_eval,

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
    print(f'peclet number: {uinf[0]*source_spread/D}')
    print(f'highest stable CFL: {uinf[0]*(1/lowest_stable_nsteps)/h.dx}')

binarysearch(starting_nsteps=starting_nsteps)

print(f'dx, uinf, D')
print(dx, uinf[0], D)
print(timestepper)