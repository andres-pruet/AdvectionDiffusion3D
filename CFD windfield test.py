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
stop_time = 10 # for cfd comp
timestepper = 'RK3' # supposedly the more stable one

# Plotting parameters
plotting = None # defined below

# General MFS parameters
wind_only = False

# # grid setup
dx = .5
# Lx = 54 # for cfd comp
# Ly = 16
# Lz = 20
Lx = 16 # for leakage tests
Ly = 20
Lz = 16
stop_time = stop_time
nsteps_per_second = 25
D = 2/8
gamma = 1
c = 0

# initial conditions for C
source_location = np.array([4,Ly/2,2])
source_spread = .5 # seems like stability also depends on source spread.
source_type = 'puff'
n_copies = 10

# obstacle parameters
obstacle = True
shape_params = np.array([12,Ly/2,4,2,1])

# wind MFS parameters
uinf = uinf # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-1.2 # only gonna work if r > 1.0
rs_wind_int = shape_params[3]+.2
Nb_wind = 328
Ns_wind_ratio = 3/6
Ns_wind_int_ratio = 3/6
z0 = 0.00
z_msr = 2.4

# parameters that control getting the CFD windfield data
## currently doesn't work if obstacle = False
interpolate_wind_from_data = 2 # if this is 0, use potential flow
wind_data_points_pathstr = 'C:/Users/sedox/OneDrive/Documents/silo_condensed/system/CellCenters1.csv'
wind_data_values_pathstr = f'C:/Users/sedox/OneDrive/Documents/silo_condensed/{uinf[0]}/U'
wind_data_points = pd.read_csv(wind_data_points_pathstr)
wind_data_points = wind_data_points[['Result_0', 'Result_1', 'Result_2']].to_numpy()
print(f'wind data (xmin, xmax, ymin, ymax, zmin, zmax): ({np.min(wind_data_points[:,0])}, {np.max(wind_data_points[:,0])}, {np.min(wind_data_points[:,1])}, {np.max(wind_data_points[:,1])}, {np.min(wind_data_points[:,2])}, {np.max(wind_data_points[:,2])})')
wind_data_points = np.array(wind_data_points) + np.array([shape_params[0], shape_params[1], shape_params[0]*0])
print(f'wind data (xmin, xmax, ymin, ymax, zmin, zmax): ({np.min(wind_data_points[:,0])}, {np.max(wind_data_points[:,0])}, {np.min(wind_data_points[:,1])}, {np.max(wind_data_points[:,1])}, {np.min(wind_data_points[:,2])}, {np.max(wind_data_points[:,2])})')
wind_data_values = Ofpp.parse_internal_field(wind_data_values_pathstr)
wind_data_values = np.array(wind_data_values)

# concentration MFS parameters
rs_conc = shape_params[3]-0.8
Nb_conc = 564
Ns_conc_ratio = 3/6
Ns_conc_int_ratio = 0 # should do nothing, if using axisymmetric.
surface_interp_type = 2 # 1 = linear, 2 = quadratic, ...
solve_method = 'lsqr' # i don't remember what this was supposed to do
svd_thresh = 1e-08
max_dist_thresh = 10*dx

# interior extension for homogeneous concentration solution
sigma = 1. # this is for interior solution, not source spread
Nb_conc_int = 12
threshold = 1e-16
use_deriv_for_int = False
interior_extension_function = np.array([1,.15,.1]) # interior_extension_function[0] = 0 for biharmonic, 1 for gaussian.
rs_conc_int = shape_params[3] # remember to change this based on interior function.
rs_ratio = 0.9 # used for calculating axisymmetric MFS points
use_int = 'axisymmetric'

# boundary parameters
boundary_threshold = 1.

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

sim_start_time = time.time()
h.run(source_location, source_spread, source_type, plotting)

print(f'sim runtime: {time.time()-sim_start_time}')
print(f'pts/area: {h.pts_per_area}')
print(f'Ns/Nb: {len(h.source_points)/len(h.surface_points)}')

print(f'norm C: {np.linalg.norm(h.C)}')
print(f'max C initial: {np.max(h.C_initial)}')
print(f'max C: {np.max(h.C)}')
print(f'Umax: {h.Umax}')
