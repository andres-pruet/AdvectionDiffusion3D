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


# for snakeviz:
    # run this only once:
    #   python -m cProfile -o output.prof script.py
    # run: 
    #   python -m cProfile -o output.prof main.py
    # open snakeviz: 
    #   snakeviz .\output.prof

## parameters ##
uinf = np.array([6,0,0])
# stop_time = 20/uinf[0]
stop_time = .1
timestepper = 'RK3' # supposedly the more stable one
# timestepper = 'SBDF'

# Plotting parameters
plotting = None # defined below

# General MFS parameters
wind_only = False

# grid setup
dx = 1.0
# Lx = 120
Lx = 28
# Ly = 24
Ly = 12
Lz = 12
stop_time = stop_time
nsteps_per_second = 200
D = 1
gamma = 1
c = 0

# initial conditions for C
source_location = np.array([6,Ly/2,4])
source_spread = .5 # seems like stability also depends on source spread.
source_type = 'puff'
n_copies = 10

# obstacle parameters
obstacle = False
shape_params = np.array([14,Ly/2,4,2,1])

# wind MFS parameters
uinf = uinf # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-.8 # only gonna work if r > 1.0
rs_wind_int = shape_params[3]+.2
Nb_wind = 328
Ns_wind_ratio = 3/6
Ns_wind_int_ratio = 3/6
z0 = 0.01
z_msr = 2.4
interpolate_wind_from_data = False
wind_data_points = None
wind_data_values = None

# concentration MFS parameters
rs_conc = shape_params[3]-0.6
Nb_conc = 144
Ns_conc_ratio = 3/6
Ns_conc_int_ratio = 3/6

# interior extension for homogeneous concentration solution
sigma = 1. # this is for interior solution, not source spread
Nb_conc_int = 12
threshold = 1e-16
use_deriv_for_int = False
interior_extension_function = np.array([1,.3,.2]) # interior_extension_function[0] = 0 for biharmonic, 1 for gaussian.
rs_conc_int = shape_params[3] # remember to change this based on interior function.
rs_ratio = 0.9 # used for calculating axisymmetric MFS points
# use_int = 'axisymmetric'
use_int = False

# boundary parameters
boundary_threshold = 1

plotting = int(nsteps_per_second/5) # 1 per second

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

    # boundary parameters
    boundary_threshold,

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
