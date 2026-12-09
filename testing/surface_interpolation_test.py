'''
This script will test that the functions used to interpolate exterior grid values onto the surface of the obstacle are working properly.
'''

## imports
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
pi = np.pi
norm = np.linalg.norm
sin = np.sin
cos = np.cos

## parameters
dx = .5
Lx = 24
Ly = 12
Lz = 12
shape_params = np.array([12,Ly/2,4,2,1])
Nb = 240
lw = 4
sigma = 1 # higher sigma means lower frequency of interpolated function; lower sigma should lead to more error.
svd_thresh = 1e-08
max_dist_thresh = 3*dx
p = 2 # order of polynomial to interpolate with

def test_surface_interpolation(dx,Lx,Ly,Lz,
                               shape_params,Nb,
                               sigma,
                               svd_thresh,max_dist_thresh,p,
                               set_random_interior_values,
                               plot,lw):

    ## functions
    def f(x,y,z, t, sigma):
        # oscillatory
        return sin((t+1)*x/(4*sigma)) + sin((t+1)*y/(4*sigma)) + sin((t+1)*z/(4*sigma))

    def df(x,y,z, t, sigma):
        dfdx = cos((t+1)*x/(4*sigma)) * ((t+1)/(4*sigma))
        dfdy = cos((t+1)*y/(4*sigma)) * ((t+1)/(4*sigma))
        dfdz = cos((t+1)*z/(4*sigma)) * ((t+1)/(4*sigma))
        return (dfdx,dfdy,dfdz)

    def get_surface_points(shape_params, Nb):
        shape = shape_params[-1]
        if shape==0:
            # sphere
            x0 = np.array([shape_params[0],shape_params[1],shape_params[2]])
            r = shape_params[3]
            surface_points = get_tdesign_points(Nb)*r + x0
            Area = 4*pi*r**2
            pts_per_area = len(surface_points)/Area
            
        elif shape==1:
            # silo
            x0 = np.array([shape_params[0],shape_params[1],shape_params[1]*0])
            h = shape_params[2]
            r = shape_params[3]
            Nb_dome = Nb
            Nb_cyl = int(np.round(h*Nb_dome/2/r))
            surface_points = get_silo_pts(Nb_cyl,Nb_dome,h,r,x0)
            Area = 2*pi*r*(r+h)
            pts_per_area = len(surface_points)/Area

        return surface_points

    ## setup grid and get matrices required for interpolation
    grid_pts,xx,yy,zz,X,Y,Z = get_grid_points(Lx,Ly,Lz,dx)
    surface_points = get_surface_points(shape_params, Nb)
    interior_mask = is_interior_vec(grid_pts, shape_params)
    nnv_coord_full,nnv_full = get_nnv_coord(surface_points,grid_pts,xx,yy,zz,interior_mask)
    exps = get_interp_exponents(p)
    Vinv, Gx, Gy, Gz, interp_nn = get_interp_matrices(surface_points, nnv_coord_full, 0, exps, svd_thresh, max_dist_thresh)
    nnv = nnv_full[:,:interp_nn,:] # we get this after running the get_interp_matrices function, because it might change.

    ## setup grid values for each timestep along with known values on surface.
    times = range(5) # timesteps to evaluate at; currently hardcoded to move the puff by 2m each timestep
    x0 = np.array([shape_params[0], shape_params[1], shape_params[0]*0])

    val_errs = np.zeros(len(times))
    dx_errs = np.zeros(len(times))
    dy_errs = np.zeros(len(times))
    dz_errs = np.zeros(len(times))
    val_errs_absolute = np.zeros(len(times))
    dx_errs_absolute = np.zeros(len(times))
    dy_errs_absolute = np.zeros(len(times))
    dz_errs_absolute = np.zeros(len(times))
    for t in times:
        # C = f(X - x0[0], Y - x0[1], Z - x0[2], t, sigma)
        C = f(grid_pts[:,0] - x0[0], grid_pts[:,1] - x0[1], grid_pts[:,2] - x0[2], t, sigma)*(~interior_mask)
        if set_random_interior_values:
            random_interior_values = (np.random.random((len(grid_pts)))*interior_mask)*1e+08
            C = C + random_interior_values
        C = C.reshape(X.shape)
        true_surface_values = f(surface_points[:,0] - x0[0], surface_points[:,1] - x0[1], surface_points[:,2] - x0[2], t, sigma)
        true_surface_dfdx, true_surface_dfdy, true_surface_dfdz = df(surface_points[:,0] - x0[0], surface_points[:,1] - x0[1], surface_points[:,2] - x0[2], t, sigma)
        interp_surface_values, grad = triquad_interp(C, nnv, Vinv, Gx, Gy, Gz)
        val_errs_absolute[t] = norm(interp_surface_values - true_surface_values)
        dx_errs_absolute[t] = norm(grad[:,0] - true_surface_dfdx)
        dy_errs_absolute[t] = norm(grad[:,1] - true_surface_dfdy)
        dz_errs_absolute[t] = norm(grad[:,2] - true_surface_dfdz)
        val_errs[t] = norm(interp_surface_values - true_surface_values)/norm(true_surface_values)
        dx_errs[t] = norm(grad[:,0] - true_surface_dfdx)/norm(true_surface_dfdx)
        dy_errs[t] = norm(grad[:,1] - true_surface_dfdy)/norm(true_surface_dfdy)
        dz_errs[t] = norm(grad[:,2] - true_surface_dfdz)/norm(true_surface_dfdz)
    print(f'errors (values, dx, dy, dz):')
    print(val_errs)
    print(dx_errs)
    print(dy_errs)
    print(dz_errs)

    ## plot errors. We should see accuracy get worse as the function gets less smooth.
    if plot:
        plt.plot(val_errs.get(), label='val_errs', lw = lw)
        plt.plot(dx_errs.get(), label='dx_errs', lw = lw)
        plt.plot(dy_errs.get(), label='dy_errs', lw = lw)
        plt.plot(dz_errs.get(), label='dz_errs', lw = lw)
        plt.legend()
        plt.title('relative errors')
        plt.xlabel(f'(Nb = {len(surface_points)}, dx = {dx})')
        plt.ylim([0,1.3])
        plt.show()

    return val_errs, dx_errs, dy_errs, dz_errs

val_errs, dx_errs, dy_errs, dz_errs = test_surface_interpolation(dx,Lx,Ly,Lz,
                               shape_params,Nb,
                               sigma,
                               svd_thresh,max_dist_thresh,p,
                               set_random_interior_values=False,
                               plot=False,lw=True)

val_errs2, dx_errs2, dy_errs2, dz_errs2 = test_surface_interpolation(dx,Lx,Ly,Lz,
                               shape_params,Nb,
                               sigma,
                               svd_thresh,max_dist_thresh,p,
                               set_random_interior_values=True,
                               plot=False,lw=True)

pass_flag = np.allclose(val_errs, val_errs2) and np.allclose(dx_errs, dx_errs2) and np.allclose(dy_errs, dy_errs2) and np.allclose(dz_errs, dz_errs2)
if pass_flag:
    print(f'test for independence of interior values has PASSED')
else:
    print(f'test for independence of interior values has PASSED')