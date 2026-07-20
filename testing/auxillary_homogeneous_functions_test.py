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
obstacle = True
# shape_params = np.array([8,4,6,1,0]) # example parameters for sphere
shape_params = np.array([6,4,4,2,1]) # example parameters for silo

# wind MFS parameters
uinf = np.array([10,0,0]) # wind in x,y,z direction. Wind in z must be 0.
rs_wind = shape_params[3]-.8 # only gonna work if r > 1.0
rs_wind_int = shape_params[3]+.2
Nb_wind = 100

# concentration MFS parameters
rs_conc = shape_params[3]-.5
rs_conc_int = shape_params[3]-.5
Nb_conc = 60
sigma = .5
threshold = 1e-06

Nx = int(np.round(Lx / dx))
if Nx%2:
    Nx = Nx+1
Ny = int(np.round(Ly / dx))
if Ny%2:
    Ny = Ny+1
Lx = dx*Nx
Ly = dx*Ny
Nz = int(np.round(pi/(np.arcsin(2*dx/Lz))+1)) # this should make the ratio dx/dz close to 1 at the center.
xx = dx*np.arange(1,Nx+1)
yy = dx*np.arange(1,Ny+1)
Dcheb0,zz0 = cheb(Nz-1)
zz = Lz*0.5*(zz0+1)
Dcheb = Dcheb0 / (Lz*0.5)
Y,Z,X = np.meshgrid(yy,zz,xx, indexing='ij')
grid_pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

grid_pts_saved = np.load('./testing/testing_data/grid_pts.npy')
surface_points_saved = np.load('./testing/testing_data/surface_points.npy')
source_points_saved = np.load('./testing/testing_data/source_points.npy')
source_points_int_saved = np.load('./testing/testing_data/source_points_int.npy')
AtA_invAt_saved = np.load('./testing/testing_data/AtA_invAt.npy')
nnv_saved = np.load('./testing/testing_data/nnv.npy')
dim_saved = np.load('./testing/testing_data/dim.npy')
interior_mask_sphere_saved = np.load('./testing/testing_data/interior_mask_sphere.npy')
interior_mask_silo_saved = np.load('./testing/testing_data/interior_mask_silo.npy')
Ux_saved = np.load('./testing/testing_data/Ux.npy')
Uy_saved = np.load('./testing/testing_data/Uy.npy')
Uz_saved = np.load('./testing/testing_data/Uz.npy')
M_saved = np.load('./testing/testing_data/M.npy')
M_int_saved = np.load('./testing/testing_data/M_int.npy')

## test triquad interp ##
x0 = shape_params[:3]
f_grid = np.exp( -norm(grid_pts_saved-x0, axis=1)**2 )
f_true = np.exp(-norm(surface_points_saved-x0, axis=1)**2)
f_interp = triquad_interp(np.reshape(f_grid, dim_saved), nnv_saved, AtA_invAt_saved)

pafl = np.allclose(f_true, f_interp)

if pafl:
    print('test passed')
else:
    print(f'triquad_interp test results: ')
    print(f'relative norm err: {norm(f_true - f_interp)/norm(f_true)}')
    print(f'max abs error: {np.max(np.abs(f_true - f_interp))}')
    print(f'max rel error: {np.max(np.abs(f_true - f_interp)/f_true)}')

## test interior_mask ##
shape_params_sphere = np.array([8,4,6,2.5,0])
shape_params_silo = np.array([6,4,6,1.5,1])
interior_mask_sphere = is_interior_vec(grid_pts, shape_params_sphere)
interior_mask_silo = is_interior_vec(grid_pts, shape_params_silo)
pafl = np.allclose(interior_mask_sphere, interior_mask_sphere_saved) and np.allclose(interior_mask_silo, interior_mask_silo_saved)
if pafl:
    print('test passed')
else:
    print(f'interior_mask test failed at {np.where(interior_mask_sphere != interior_mask_sphere_saved)}, {np.where(interior_mask_silo != interior_mask_silo_saved)}')

## test get_wind_field ##

interior_mask = is_interior_vec(grid_pts, shape_params)
Ux, Uy, Uz = get_wind_field(xx,yy,zz,grid_pts,interior_mask,uinf,shape_params,surface_points_saved, source_points_saved, source_points_int_saved)

pafl = np.allclose(Ux, Ux_saved) and np.allclose(Uy, Uy_saved) and np.allclose(Uz, Uz_saved)
if pafl:
    print('test passed')
else:
    print(f'get_wind_field test failed. Errors in Ux,Uy,Uz: {norm(Ux - Ux_saved)}, {norm(Uy - Uy_saved)}, {norm(Uz - Uz_saved)}')

## test precompute_mfs_matrices ##

dt = 1/nsteps_per_second
alphasq = (gamma+.5)/(dt*(D*(gamma+c/2)))
M, M_int = precompute_mfs_matrices(source_points_saved, source_points_int_saved, surface_points_saved, sigma, alphasq, shape_params)
pafl = np.allclose(M, M_saved) and np.allclose(M_int, M_int_saved)
if pafl:
    print('test passed')
else:
    print(f'get_wind_field test failed. Errors in Ux,Uy,Uz: {norm(M - M_saved)}, {norm(M_int - M_int_saved)}')