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

test_vector_G_mat = np.arange(len(h.source_points))
test_vector_G_mat_int = np.arange(len(h.source_points_int))

grid_pts_saved = np.load('./testing/testing_data/grid_pts.npy')
source_points_saved = np.load('./testing/testing_data/source_points.npy')
source_points_int_saved = np.load('./testing/testing_data/source_points_int.npy')
surface_points_saved = np.load('./testing/testing_data/surface_points.npy')
G_mat_saved = np.load('./testing/testing_data/G_mat.npy')
G_mat_int_saved = np.load('./testing/testing_data/G_mat_int.npy')
AtA_invAt_saved = np.load('./testing/testing_data/AtA_invAt.npy')
MtMinvMt_saved = np.load('./testing/testing_data/MtMinvMt.npy')
MinttMintinvMintt_saved = np.load('./testing/testing_data/MinttMintinvMintt.npy')
BCs_saved = np.load('./testing/testing_data/BCs.npy')
bigM10_saved = np.load('./testing/testing_data/bigM10.npy')
bigM1n_saved = np.load('./testing/testing_data/bigM1n.npy')
SIMat_saved = np.load('./testing/testing_data/SIMat.npy')
interior_mask_saved = np.load('./testing/testing_data/interior_mask.npy')

## test grid_pts ##

pass_flag = np.allclose(h.grid_pts, grid_pts_saved)
if pass_flag:
    print(f'test passed')
else:
    print(f'grid_pts test failed. error: {norm(h.grid_pts - grid_pts_saved)}')

## Test source and surface points. Used for calculating the homogeneous solve. ##

pass_flag = np.allclose(h.source_points , source_points_saved)
if pass_flag:
    print('test passed')
else:
    print(f'source_points test failed. Error: {norm(h.source_points - source_points_saved)}')

pass_flag = np.allclose(h.source_points_int , source_points_int_saved)
if pass_flag:
    print('test passed')
else:
    print(f'source_points_int test failed. Error: {norm(h.source_points_int - source_points_int_saved)}')

pass_flag = np.allclose(h.surface_points , surface_points_saved)
if pass_flag:
    print('test passed')
else:
    print(f'surface_points test failed. Error: {norm(h.surface_points - surface_points_saved)}')

## Test some precomputed matrices. Used for evaluating Ch. ##
# G_mats are too big, so we test the result when multiplied by test vector.

pass_flag = np.allclose(h.G_mat @ test_vector_G_mat , G_mat_saved)
if pass_flag:
    print('test passed')
else:
    print(f'G_mat test failed. Error: {norm(h.G_mat @ test_vector_G_mat - G_mat_saved)}')

pass_flag = np.allclose(h.G_mat_int @ test_vector_G_mat_int , G_mat_int_saved)
if pass_flag:
    print('test passed')
else:
    print(f'G_mat_int test failed. Error: {norm(h.G_mat_int @ test_vector_G_mat_int - G_mat_int_saved)}')

## Test a precomputed matrix. Used for biquadratic interpolation. ##

pass_flag = np.allclose(h.AtA_invAt , AtA_invAt_saved)
if pass_flag:
    print('test passed')
else:
    print(f'AtA_invAt test failed. Error: {norm(h.AtA_invAt - AtA_invAt_saved)}')

## Test some precomputed matrices. Used for least squares solves. ##

pass_flag = np.allclose(h.MtMinvMt , MtMinvMt_saved)
if pass_flag:
    print('test passed')
else:
    print(f'MtMinvMt test failed. Error: {norm(h.MtMinvMt - MtMinvMt_saved)}')

pass_flag = np.allclose(h.MinttMintinvMintt , MinttMintinvMintt_saved)
if pass_flag:
    print('test passed')
else:
    print(f'MinttMintinvMintt test failed. Error: {norm(h.MinttMintinvMintt - MinttMintinvMintt_saved)}')

## Test BCs matrix. Used for the particular solve. ##

pass_flag = np.allclose(h.BCs , BCs_saved)
if pass_flag:
    print('test passed')
else:
    print(f'BCs test failed. Error: {norm(h.BCs - BCs_saved)}')

## Test some precomputed matrices. Used for the particular solve. ##

pass_flag = np.allclose(h.bigM10 , bigM10_saved)
if pass_flag:
    print('test passed')
else:
    print(f'bigM10 test failed. Error: {norm(h.bigM10 - bigM10_saved)}')

pass_flag = np.allclose(h.bigM1n , bigM1n_saved)
if pass_flag:
    print('test passed')
else:
    print(f'bigM1n test failed. Error: {norm(h.bigM1n - bigM1n_saved)}')

## Test SIMat. Used for double-integral equation solving. ##

pass_flag = np.allclose(h.SIMat.toarray() , SIMat_saved)
if pass_flag:
    print('test passed')
else:
    print(f'bigM1n test failed. Error: {norm(h.SIMat.toarray() - SIMat_saved)}')

# Test interior_mask. Used to determine which points are on the interior of the obstacle.

pass_flag = np.allclose(h.interior_mask , interior_mask_saved)
if pass_flag:
    print('test passed')
else:
    print(f'interior_mask test failed. Error: {norm(h.interior_mask - interior_mask_saved)}')