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
uinf = np.array([6,0,0])
# stop_time = 20/uinf[0]
stop_time = 26/uinf[0]
timestepper = 'RK3' # supposedly the more stable one
# timestepper = 'SBDF'

# Plotting parameters
plotting = None

# General MFS parameters
wind_only = True

# grid setup
dx = .25
# Lx = 120
Lx = 32
# Ly = 24
Ly = 12
Lz = 12
stop_time = stop_time
nsteps_per_second = 200
D = .5
gamma = 1
c = 0

# initial conditions for C
source_location = None
source_spread = 0.5 # seems like stability also depends on source spread.
source_type = 'plume'
n_copies = 10

# obstacle parameters
obstacle = True
shape_params = np.array([20,Ly/2,4,2,1]) 
# shape_params = np.array([16,Ly/2,4,2,1]) # for low windspeed

# wind MFS parameters
uinf = uinf # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-.8 # only gonna work if r > 1.0
rs_wind_int = shape_params[3]+.2
Nb_wind = 328
Ns_wind_ratio = 3/6
Ns_wind_int_ratio = 3/6
z0 = 0.00
z_msr = 2.4

# concentration MFS parameters
rs_conc = shape_params[3]-.8
rs_conc_int = shape_params[3]-.5
Nb_conc = 240
Ns_conc_ratio = 1/6
Ns_conc_int_ratio = 0/6
sigma = 1. # this is for interior solution, not source spread
threshold = 1e-16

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

    # concentration MFS parameters
    rs_conc,
    rs_conc_int,
    Nb_conc,
    Ns_conc_ratio, # affects both concentration and wind source points. Investigate this.
    Ns_conc_int_ratio, # only affects concentration interior as of now
    sigma,
    threshold,

    # boundary parameters
    boundary_threshold,

    wind_only
    )

# source_locations = np.array([
#     [-16,0,2],
#     [-8,0,2],
#     [-4,0,2],
#     [-16,2,2],
#     [-8,2,2],
#     [-4,2,2],
#     [-16,0,4],
#     [-8,0,4],
#     [-4,0,4],
# ]) + np.array([shape_params[0],shape_params[1],shape_params[1]*0])

source_locations = np.array([
    [-8,0,2],
]) + np.array([shape_params[0],shape_params[1],shape_params[1]*0])

# source_locations = np.array([ # for low windspeed
#     [-8,0,2],
#     [-4,0,2],
#     [-8,2,2],
#     [-4,2,2],
#     [-8,0,4],
#     [-4,0,4],
# ]) + np.array([shape_params[0],shape_params[1],shape_params[1]*0])

ts_list = ['']*len(source_locations)

for i,source_location in enumerate(source_locations):

    sim_start_time = time.time()
    h.run(source_location, source_spread, source_type, plotting)
    ts_list[i] = str(h.sim_date)

    print(f'sim runtime: {time.time()-sim_start_time}')

    print(f'max C initial: {np.max(h.C_initial)}')
    print(f'max C: {np.max(h.C)}')
    print(f'source loc: {source_location}')
    print('-'*100)

print('timestamps: ')
print(ts_list)