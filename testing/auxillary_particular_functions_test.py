gpu = False # make sure this matches other 4 files
if gpu:
    import cupy as np
else:
    import numpy as np
import sys
sys.path.append('../src/')
from SpectralAdvectionDiffusion import *
from matplotlib import pyplot as plt

# General MFS parameters
Ns_ratio = 5/6

# grid setup
dx = 1/6
Lx = 12
Ly = 8
Lz = 8
stop_time = 1.0
nsteps_per_second = 150
D = 1
gamma = 1
c = 0

# initial conditions for C
source_location = np.array([2,4,4])
source_spread = 0.5
source_type = 'puff' # 'puff' or 'plume'
n_copies = 10

# obstacle parameters
obstacle = False
# shape_params = np.array([8,4,6,1,0]) # example parameters for sphere
shape_params = np.array([6,4,4,2,1]) # example parameters for silo

# wind MFS parameters
uinf = np.array([10,0,0]) # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-.8 # only gonna work if r > 1.0
rs_wind_int = shape_params[3]+.2
Nb_wind = 328

# concentration MFS parameters
rs_conc = shape_params[3]-.5
rs_conc_int = shape_params[3]-.5
Nb_conc = 144
sigma = .5
threshold = 1e-06

h = simulate(
gpu,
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

# concentration MFS parameters
rs_conc,
rs_conc_int,
Nb_conc,
Ns_ratio, # affects both concentration and wind source points. Investigate this.
sigma,
threshold
)

## test get_x_deriv, get_2nd_x_deriv ##
pi = np.pi
norm = np.linalg.norm

p = 2*pi/Lx
f = np.sin(2*p * (h.X-dx) + h.Y) + np.cos(3*p * (h.X-dx) - h.Z)
df = 2*p * np.cos(2*p * (h.X-dx) + h.Y) - 3*p * np.sin(3*p * (h.X-dx) - h.Z)
ddf = -(2*p)**2 * np.sin(2*p * (h.X-dx) + h.Y) - (3*p)**2 * np.cos(3*p * (h.X-dx) - h.Z)

pafl = np.allclose(df, get_x_deriv(f,h.ik)) and np.allclose(ddf, get_2nd_x_deriv(f,h.ksq)) # Pass Flag
if pafl:
    print('test passed')
else:
    print('test failed: ')
    print(f'error in 1st x derivative: {norm(df - get_x_deriv(f,h.ik))}')
    print(f'error in 2nd x derivative: {norm(ddf - get_2nd_x_deriv(f,h.ksq))}')


## test get_y_deriv, get_2nd_y_deriv ##

p = 2*pi/Ly
f = -np.sin(p * (h.Y-dx) + h.Z) + np.cos(11*p * (h.Y-dx) - h.X)
df = -(p)*np.cos(p * (h.Y-dx) + h.Z) -(11*p)*np.sin(11*p * (h.Y-dx) - h.X)
ddf = (p)**2 * np.sin(p * (h.Y-dx) + h.Z) -(11*p)**2 * np.cos(11*p * (h.Y-dx) - h.X)

pafl = np.allclose(df, get_y_deriv(f,h.il)) and np.allclose(ddf, get_2nd_y_deriv(f,h.lsq)) # Pass Flag
if pafl:
    print('test passed')
else:
    print('test failed: ')
    print(f'error in 1st y derivative: {norm(df - get_x_deriv(f,h.il))}')
    print(f'error in 2nd y derivative: {norm(ddf - get_2nd_x_deriv(f,h.lsq))}')

## test get_y_deriv, get_2nd_y_deriv ##
## this also tests the cheb function ##

f = np.exp(.5*h.Z) - 3*np.log(5*h.Z + 1 + h.X)
df = .5*np.exp(.5*h.Z) - 15/(5*h.Z + 1 + h.X)
ddf = .25*np.exp(.5*h.Z) + 75/((5*h.Z + 1 + h.X)**2)

pafl = np.allclose(df, get_z_deriv(f,h.Dcheb)) and np.allclose(ddf, get_2nd_z_deriv(f,h.Dcheb)) # Pass Flag
if pafl:
    print('test passed')
else:
    print('test failed: ')
    print(f'error in 1st y derivative: {norm(df - get_z_deriv(f,h.Dcheb))}')
    print(f'error in 2nd y derivative: {norm(ddf - get_2nd_z_deriv(f,h.Dcheb))}')

## test get_rhs_1step, get_rhs_2step ##

Cp1 = get_initial(h.X,h.Y,h.Z,Lx,Ly,source_location,source_spread,n_copies)
Cp2 = get_initial(h.X,h.Y,h.Z,Lx,Ly,source_location+np.array([1,0,0]),source_spread,n_copies)
Ux_lag1 = h.Ux+1
Uy_lag1 = h.Uy+1
Uz_lag1 = h.Uz+1
rhs1 = get_rhs_1step(Cp1,h.dt,D,h.Ux,h.Uy,h.Uz,h.Dcheb,h.ik,h.il)
rhs2 = get_rhs_2step(Cp2,Cp1,h.dt,D,Ux_lag1,Uy_lag1,Uz_lag1,h.Ux,h.Uy,h.Uz,gamma,c,h.Dcheb,Cp1/10,Cp1/10,h.ik,h.il,h.ksq,h.lsq)

rhs1_saved = np.load('./testing/testing_data/get_rhs_1step.npy')
rhs2_saved = np.load('./testing/testing_data/get_rhs_2step.npy')
pass_flag1 = np.allclose(rhs1, rhs1_saved)
pass_flag2 = np.allclose(rhs2, rhs2_saved)

if pass_flag1 and pass_flag2:
    print('both tests passed.')
elif not pass_flag1:
    print(f'get_rhs_1step failed: error = {norm(rhs1 - rhs1_saved)}')
if not pass_flag2:
    print(f'get_rhs_2step failed: error = {norm(rhs2 - rhs2_saved)}')

## test ftransform3, btransform3 ##
C = get_initial(h.X,h.Y,h.Z,Lx,Ly,source_location,source_spread,n_copies)
Cf = ftransform3(C)
Cb = btransform3(Cf)

Cf_saved = np.load('./testing/testing_data/ftransform3.npy')
Cb_saved = np.load('./testing/testing_data/btransform3.npy')

pass_flag1 = np.allclose(Cf, Cf_saved)
pass_flag2 = np.allclose(Cb, Cb_saved)

if pass_flag1 and pass_flag2:
    print('both tests passed.')
elif not pass_flag1:
    print(f'ftransform failed: error = {norm(Cf - Cf_saved)}')
if not pass_flag2:
    print(f'btransform failed: error = {norm(Cb - Cb_saved)}')