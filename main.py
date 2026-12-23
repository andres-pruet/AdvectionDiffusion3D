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

# for snakeviz:
    # run this only once:
    #   python -m cProfile -o output.prof script.py
    # run: 
    #   python -m cProfile -o output.prof main.py
    # open snakeviz: 
    #   snakeviz .\output.prof

## parameters ##
uinf = np.array([6,0,0])
stop_time = 8 # for cfd comp
timestepper = 'RK3' # supposedly the more stable one

# Plotting parameters
plotting = None # defined below

# General MFS parameters
wind_only = False

## grid setup
dx = .5
Lx = 40 # for leakage tests
Ly = 10
Lz = 16
stop_time = stop_time
nsteps_per_second = 25
D = .25
gamma = 1
c = 0

# initial conditions for C
source_location = np.array([4,Ly/2+2,6]) # for probe 17 (far away)
# source_location = np.array([16,Ly/2,2]) # for probe 30 (close)
source_spread = .5 # seems like stability also depends on source spread.
source_type = 'plume'
n_copies = 10

# obstacle parameters
obstacle = True
shape_params = np.array([20,Ly/2,4,2,1])
# mfs_points_params = np.array([.5,3,.6])
mfs_points_params = np.array([1,4,0]) # should do nothing

# wind MFS parameters
uinf = uinf # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-1.2
rs_wind_int = shape_params[3]+.2
Nb_wind = 328
Ns_wind_ratio = 3/6
Ns_wind_int_ratio = 3/6
z0 = 0
z_msr = 2.4

# parameters that control getting the CFD windfield data
## currently doesn't work if obstacle = false
interpolate_wind_from_data = 0 # if this is 0, use potential flow
# wind_data_points_pathstr = 'C:/Users/sedox/OneDrive/Documents/silo_condensed/system/CellCenters1.csv'
# wind_data_values_pathstr = f'C:/Users/sedox/OneDrive/Documents/silo_condensed/{uinf[0]}/U'
# wind_data_points = pd.read_csv(wind_data_points_pathstr)
# wind_data_points = wind_data_points[['Result_0', 'Result_1', 'Result_2']].to_numpy()
# wind_data_points = np.array(wind_data_points) + np.array([shape_params[0], shape_params[1], shape_params[0]*0])
# wind_data_values = Ofpp.parse_internal_field(wind_data_values_pathstr)
# wind_data_values = np.array(wind_data_values)
wind_data_points = 0
wind_data_values = 0

# concentration MFS parameters
boundary_type = 'Neumann' # 'Neumann' or 'Robin'
rs_conc = shape_params[3]-0.8
Nb_conc = 564
Ns_conc_ratio = 3/6
Ns_conc_int_ratio = 0 # should do nothing, if using axisymmetric.

# interpolation to surface parameters
interp_type = 'nufft' # 'polynomial' or 'nufft'
surface_interp_polynomial_order = 2 # 1 = linear, 2 = quadratic, ...
solve_method = 'lsqr' # i don't remember what this was supposed to do
svd_thresh = 1e-08
max_dist_thresh = 4*dx
nufft_eps = 1e-08

# interior extension for homogeneous concentration solution
sigma = None # this is for interior solution, not source spread
Nb_conc_int = 12
threshold = 1e-16
use_deriv_for_int = False
interior_extension_function = np.array([1,.15,.1]) # interior_extension_function[0] = 0 for biharmonic, 1 for gaussian.
rs_conc_int = 1 # should do nothing, if using axisymmetric?
rs_ratio = 0.9 # used for calculating axisymmetric MFS points
use_int = 'axisymmetric'

# boundary parameters
boundary_threshold = .2

# diagnostic parameters
Nb_conc_eval = 1038

plotting = int(nsteps_per_second/5) # 5 per second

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
    mfs_points_params,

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
    boundary_type,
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

    # interpolation to surface parameters
    interp_type,
    surface_interp_polynomial_order,
    solve_method,
    svd_thresh,
    max_dist_thresh,
    nufft_eps,

    # boundary parameters
    boundary_threshold,

    # diagnostic parameters
    Nb_conc_eval,

    wind_only
    )

sim_start_time = time.time()
h.run(source_location, source_spread, source_type, plotting)

print(f'sim runtime: {time.time()-sim_start_time}')
print(f'pts/area: {h.pts_per_area}')
print(f'Ns/Nb: {len(h.source_points)/len(h.surface_points)}')

print(f'norm C: {np.linalg.norm(h.C)}')
print(f'max C initial: {np.max(h.C_initial)}')
print(f'max C: {np.max(h.C)}')
print(f'Umax: {h.Umax}')
