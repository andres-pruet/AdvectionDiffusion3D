gpu = True # make sure this matches in the other files
from SpectralAdvectionDiffusion import get_x_deriv,get_y_deriv,get_z_deriv,g_block_diag
if gpu:
    print('using gpu')
    import cupy as np
    from cupy.linalg import norm
    from cupy.linalg import pinv
    from cupyx.scipy.special import k1
    from cupyx.scipy import sparse
    from cupyx.scipy.sparse.linalg import splu
    from cupyx.scipy.sparse.linalg import lsqr
    from cupyx.scipy.spatial import KDTree
    def njit(fastmath=0):
        def decorator(func):
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper
        return decorator
    tohost = np.asnumpy
    import numpy # currently, numpy CPU version is forced for nufft stuff.
else:
    print('not using gpu')
    import numpy as np
    from numpy.linalg import norm
    from numpy.linalg import pinv
    from scipy.special import k1
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from scipy.sparse.linalg import lsqr
    from scipy.spatial import KDTree
    from numba import njit
    tohost = lambda x: x
    numpy = np
import sys
from scipy.fft import dct
import finufft as fi

pi = np.pi
norm = np.linalg.norm
fft = np.fft.fft
ifft = np.fft.ifft

def rotate(x,a):
    # rotate about the z-axis
    # assume x is n-by-3
    R = np.array([
        [np.cos(a), -np.sin(a), 0*a],
        [np.sin(a), np.cos(a), 0*a],
        [0*a,0*a,0*a+1]
    ])
    return np.transpose(R @ np.transpose(x))

def get_tdesign_points(n,dth = 0):
    pts = np.load(f'./data/points/{n}_tsphere.npy')
    if dth:
        pts = rotate(pts,dth)
    return pts

def get_circle_pts(n,r,dth):
    pts = np.zeros((n,3))
    theta = np.arange(n)*2*pi/n
    x = np.cos(theta + dth)
    y = np.sin(theta + dth)
    pts[:,0] = x
    pts[:,1] = y
    pts = pts*r
    return pts

def get_cylinder_pts(n,h,r,dh_factor,q,c):
    # a hollow cylinder, might not be stable at the caps
    # adds dh/2 to the height of each ring
    
    dh1 = (2*pi*h/n)**(1/2)
    dh = dh_factor*(2*pi*h/n)**(1/2)
    nr1 = h/dh1
    nc = int(np.round(n/nr1)) # number of points per circle

    k1 = int((q-dh/2)/dh) # q is thresh for when the distance between circles starts to increase.
    cheights = np.arange(k1+1)*dh+dh/2
    i = 1
    while cheights[-1]<h:
        newdh = dh/(i)**c # c controls how fast dh shrinks.
        cheights = np.append(cheights, cheights[-1]+newdh)
        i = i+1
    cheights = cheights[:-1]
    nr = len(cheights)
    # print(f'nr: {nr}, nc: {nc}')
    
    n = nr*nc
    pts = np.zeros((n,3))
    for i in np.arange(nr):
        pts[(i*nc):((i+1)*nc)] = get_circle_pts(nc,r,(i%2)*pi/nc) + np.array([0*dh,0*dh,cheights[i]])
    pts = pts + np.array([0*dh,0*dh,dh/2])
    return pts

def get_silo_pts(n1,n2,h,r,x0,dh_factor,q,c,dth = 0):
    '''
    n1: num of pts in cylinder part
    n2: num of pts in hemisphere part
    h: height of cylinder (not including hemisphere)
    r: radius
    x0: location (x,y,z) of center of bottom of silo
    '''
    pts1 = get_cylinder_pts(n1,h,r,dh_factor,q,c)
    sph_pts = get_tdesign_points(n2)
    idxs = np.where(sph_pts[:,2]>0)
    pts2 = sph_pts[idxs]
    pts2 = pts2*r + np.array([h*0,h*0,h])
    pts = np.vstack([pts1,pts2])
    if dth:
        pts = rotate(pts,dth)
    pts = pts+x0
    
    return pts
    
def solve_ols(M,y):
    return np.linalg.lstsq(M,y)[0]

invphi = (np.sqrt(5) - 1) / 2  # 1 / phi
def gss(f, a, b, tolerance=1e-5):
    """
    https://en.wikipedia.org/wiki/Golden-section_search

    Golden-section search
    to find the minimum of f on [a,b]

    * f: a strictly unimodal function on [a,b]

    Example:
    >>> def f(x): return (x - 2) ** 2
    >>> x = gss(f, 1, 5)
    >>> print(f"{x:.5f}")
    2.00000

    """
    while b - a > tolerance:
        c = b - (b - a) * invphi
        d = a + (b - a) * invphi
        if f(c) < f(d):
            b = d
        else:  # f(c) > f(d) to find the maximum
            a = c

    return (b + a) / 2
    
def gradG_wind(x,xj):
    # should take a vector of points to evaluate (x) and a vector of source points (xj) and return 3 matrices: dGdx, dGdy, dGdz.
    # G = 1/||x|| -> dGdxi = -xi/||x||^3
    diffs = x[:, np.newaxis, :] - xj[np.newaxis, :, :] # diffs_inm = x_im - xj_nm
    Rsq = (diffs**2).sum(axis=2)
    Rsq[Rsq==0]=1 # to avoid grid_pts same as source_points. These get set to 0 later anyways.
    x_mirr = np.stack([x[:,0], x[:,1], -x[:,2]], axis=1)
    diffs_mirr = x_mirr[:, np.newaxis, :] - xj[np.newaxis, :, :]
    Rsq_mirr = (diffs_mirr**2).sum(axis=2)
    Rsq_mirr[Rsq_mirr==0]=1

    dGdx = -diffs[:,:,0]/Rsq**(3/2) - diffs[:,:,0]/Rsq_mirr**(3/2)
    dGdy = -diffs[:,:,1]/Rsq**(3/2) - diffs[:,:,1]/Rsq_mirr**(3/2)
    dGdz = -diffs[:,:,2]/Rsq**(3/2) + diffs_mirr[:,:,2]/Rsq_mirr**(3/2)
    return dGdx, dGdy, dGdz

def gradG_conc(x,xj,k):
    # should take a vector of points to evaluate (x) and a vector of source points (xj) and return 3 matrices: dGdx, dGdy, dGdz.
    # G = exp(-k||x-xj||)/||x-xj||
    diffs = x[:, np.newaxis, :] - xj[np.newaxis, :, :] # diffs_inm = x_im - xj_nm
    R = np.sqrt((diffs**2).sum(axis=2))
    R[R==0]=1 # to avoid grid_pts same as source_points. These get set to 0 later anyways.
    x_mirr = np.stack([x[:,0], x[:,1], -x[:,2]], axis=1)
    diffs_mirr = x_mirr[:, np.newaxis, :] - xj[np.newaxis, :, :]
    R_mirr = np.sqrt((diffs_mirr**2).sum(axis=2))
    R_mirr[R_mirr==0]=1
    dGdx = -diffs[:,:,0]*np.exp(-k*R)*(k/R**2 + 1 / R**3) - diffs_mirr[:,:,0] * np.exp(-k*R_mirr) * (k/R_mirr**2 + 1/R_mirr**3)
    dGdy = -diffs[:,:,1]*np.exp(-k*R)*(k/R**2 + 1 / R**3) - diffs_mirr[:,:,1] * np.exp(-k*R_mirr) * (k/R_mirr**2 + 1/R_mirr**3)
    dGdz = -diffs[:,:,2]*np.exp(-k*R)*(k/R**2 + 1 / R**3) + diffs_mirr[:,:,2] * np.exp(-k*R_mirr) * (k/R_mirr**2 + 1/R_mirr**3)
    return dGdx, dGdy, dGdz

def get_r_val(lam,t):
    v = np.zeros(2)
    v[0] = 1
    v[1] = -np.log(t)/lam
    return np.max(v)

def get_r_deriv(lam, t, x0, thresh):
    # x0: starting guess for Newton's method
    # thresh: convergence criteria for Newton's method

    def f(r):
        return r**5*lam - r**4 - t*np.exp(lam*r)

    def fprime(r):
        return 5*lam*r**4 - 4*r**3 - t*lam*np.exp(lam*r)

    def newtstep(x):
        # print(f'x,fx,fprimex: {x}, {f(x)}, {fprime(x)}')
        return x - f(x)/fprime(x)

    def find_root(x0,thresh):
        x = x0
        while np.abs(f(x))>thresh:
            x = newtstep(x)
        return x

    # first, f(x) has to start < 0.
    while f(x0) > 0:
        x0 = x0+1

    return find_root(x0,thresh)

def gradG_conc_int(x,xj,sigma):
    diffs = x[:, np.newaxis, :] - xj[np.newaxis, :, :] # diffs_inm = x_im - xj_nm
    Rsq = (diffs**2).sum(axis=2)
    Rsq[Rsq==0]=1 # to avoid grid_pts same as source_points. These get set to 0 later anyways.
    G = np.exp(-Rsq / (2*sigma**2))
    dGdx_int = -(diffs[:,:,0]/sigma**2)*G
    dGdy_int = -(diffs[:,:,1]/sigma**2)*G
    dGdz_int = -(diffs[:,:,2]/sigma**2)*G
    return dGdx_int,dGdy_int,dGdz_int

def get_normal_arr(x, shape_params):
    shape = shape_params[-1]
    if shape==0:
        x0 = np.array([shape_params[0], shape_params[1], shape_params[2]])
        normals = (x - x0)/norm(x - x0, axis=1)[:,np.newaxis]
    elif shape==1:
        # relies on knowing something about the order of the points.
        x0 = np.array([shape_params[0],shape_params[1],shape_params[1]*0])
        h = shape_params[2]
        r = shape_params[3]
        n1 = np.sum(x[:,2]<h)
        n2 = len(x)-n1
        normals = np.zeros(np.shape(x))
        normals[0:n1, 0:2] = ((x - x0)/r)[0:n1, 0:2]
        normals[n1:(n1+n2)] = (x[n1:(n1+n2)] - np.array([h*0,h*0,h]) - x0)/r

    return normals

def sparsify_matrix(a, thresh):
    ar = a.ravel()
    ar_abs = np.abs(ar)
    ar[ar_abs<=thresh] = 0
    a = ar.reshape(np.shape(a))
    return sparse.csc_matrix(a)
    # return a

def get_G_conc_mat(x,xj,ksq):
    k = np.sqrt(ksq)
    diffs = x[:, np.newaxis, :] - xj[np.newaxis, :, :] # diffs_inm = x_im - xj_nm
    Rsq = (diffs**2).sum(axis=2)
    R = np.sqrt(Rsq)
    R[R==0]=1

    x_mirr = np.stack([x[:,0], x[:,1], -x[:,2]], axis=1)
    diffs_mirr = x_mirr[:, np.newaxis, :] - xj[np.newaxis, :, :]
    Rsq_mirr = (diffs_mirr**2).sum(axis=2)
    R_mirr = np.sqrt(Rsq_mirr)
    R_mirr[R_mirr==0]=1

    return np.exp(-k*R)/R + np.exp(-k*R_mirr)/R_mirr

def get_dGdn_conc_mat(x,xj,ksq,normals):
    dGdx, dGdy, dGdz = gradG_conc(x,xj,np.sqrt(ksq))
    nx = dGdx * normals[:,0][:,np.newaxis]
    ny = dGdy * normals[:,1][:,np.newaxis]
    nz = dGdz * normals[:,2][:,np.newaxis]
    return nx + ny + nz

def get_G_int_mat(x, xj, sigma, interior_extension_function, use_deriv_for_int):
    if interior_extension_function[0]=='gaussian':
        if len(xj)>0:
            diffs = x[:, np.newaxis, :] - xj[np.newaxis, :, :]
            Rsq = (diffs**2).sum(axis=2)
            Rsq[Rsq==0]=1
            return np.exp(-Rsq / (2*sigma**2))
        else:
            return 0
    elif interior_extension_function[0] == 'biharmonic':
        diffs = x[:, np.newaxis, :] - xj[np.newaxis, :, :]
        R = np.sqrt((diffs**2).sum(axis=2))
        R[R==0]=1
        if use_deriv_for_int:
            M_int_x = diffs[:,:,0]/R
            M_int_y = diffs[:,:,1]/R
            M_int_z = diffs[:,:,2]/R
            M_int = np.vstack([R, M_int_x, M_int_y, M_int_z])
            return M_int
        else:
            return R


def zero_interior(C, mask):
    dim = np.shape(C)
    c_ravel = np.ravel(C)
    c_ravel = c_ravel*(~mask)
    return np.reshape(c_ravel, dim)

def get_ABL_wind(pts, z0, z_msr, uinf):
    # return inlet wind velocity in x,y direction based on height for a set of points.
    z = pts[:,2]
    ux = uinf[0]*np.log((z+z0)/z0)/np.log((z_msr+z0)/z0)
    uy = uinf[1]*np.log((z+z0)/z0)/np.log((z_msr+z0)/z0)
    return ux,uy

def get_wind_field(xx,yy,zz,grid_pts,interior_mask,uinf,shape_params,surface_points, source_points, source_points_int, z0, z_msr, obstacle,
                   interpolate_wind_from_data, wind_data_points, wind_data_values, svd_thresh, max_dist_thresh):
    # by default grid_pts is 2-by-N
    Nx = len(xx)
    Ny = len(yy)
    Nz = len(zz)
    dim = (Ny,Nz,Nx)

    if interpolate_wind_from_data: # polynomial interpolation
        # set up interp parameters
        total_grid_pts = len(grid_pts)
        exps = get_interp_exponents(interpolate_wind_from_data)
        max_neighbors_wind = 12*len(exps) # this maximum is HARDCODED or now, due to space issues.

        # collect points in space: interpolate from wind_data_points, onto grid_pts_exterior.
        exterior_idxs = np.where(~interior_mask)[0]
        interior_idxs = np.where(interior_mask)[0]
        grid_pts_exterior = grid_pts[exterior_idxs]
        tr = KDTree(wind_data_points)
        dists, npi_full = tr.query(grid_pts_exterior,k=max_neighbors_wind) # npi[i,j] = grid_pts[i] neighbor[j]'s index
        nnv_coord_full = np.zeros((len(grid_pts_exterior), max_neighbors_wind, 3))
        nnv_coord_full[:,:,0] = wind_data_points[npi_full,0]
        nnv_coord_full[:,:,1] = wind_data_points[npi_full,1]
        nnv_coord_full[:,:,2] = wind_data_points[npi_full,2]

        dists, npi_full_surface = tr.query(surface_points,k=max_neighbors_wind) # npi[i,j] = grid_pts[i] neighbor[j]'s index
        nnv_coord_full_surface = np.zeros((len(surface_points), max_neighbors_wind, 3))
        nnv_coord_full_surface[:,:,0] = wind_data_points[npi_full_surface,0]
        nnv_coord_full_surface[:,:,1] = wind_data_points[npi_full_surface,1]
        nnv_coord_full_surface[:,:,2] = wind_data_points[npi_full_surface,2]
        # interp windfield to grid points (exterior)
        print(f'getting interp matrices for grid_pts_exterior windfield...')
        Vinv, Gx, Gy, Gz, interp_nn = get_interp_matrices(grid_pts_exterior, nnv_coord_full, 0, exps, svd_thresh, max_dist_thresh)
        print(f'getting interp matrices for surface points windfield...')
        Vinv_surface, Gx, Gy, Gz, interp_nn_surface = get_interp_matrices(surface_points, nnv_coord_full_surface, 0, exps, svd_thresh, max_dist_thresh)

        npi = npi_full[:,:interp_nn]
        Ux_ext = triquad_interp_values(wind_data_values[:,0],npi,Vinv)
        Uy_ext = triquad_interp_values(wind_data_values[:,1],npi,Vinv)
        Uz_ext = triquad_interp_values(wind_data_values[:,2],npi,Vinv)
        Ux = np.zeros(total_grid_pts)
        Uy = np.zeros(total_grid_pts)
        Uz = np.zeros(total_grid_pts)
        Ux[exterior_idxs] = Ux_ext
        Uy[exterior_idxs] = Uy_ext
        Uz[exterior_idxs] = Uz_ext
        
        # interp windfield to surface points
        npi_surface = npi_full_surface[:,:interp_nn_surface]
        Ux_surface = triquad_interp_values(wind_data_values[:,0],npi_surface,Vinv_surface)
        Uy_surface = triquad_interp_values(wind_data_values[:,1],npi_surface,Vinv_surface)
        Uz_surface = triquad_interp_values(wind_data_values[:,2],npi_surface,Vinv_surface)
        alpha = 0
        print(f'max Ux surface: {np.max(np.abs(Ux_surface))}')

        y_int1 = Ux_surface
        y_int2 = Uy_surface
        y_int3 = Uz_surface

        # calculate error on surface
        normal_arr = get_normal_arr(surface_points, shape_params)
        nx = normal_arr[:,0]
        ny = normal_arr[:,1]
        nz = normal_arr[:,2]
        leakage = y_int1*nx + y_int2*ny + y_int3*nz
        print(f'||u dot n||/sqrt(n): {norm(leakage)/np.sqrt(len(leakage))} (n = {len(leakage)})')
        # print(f'max wind data values: {np.max(norm(wind_data_values,axis=1))}')
        # print(f'max U ext: {np.max(norm(np.stack([Ux,Uy,Uz],axis=1),axis=1))}')

        # print(f'where max Uext: {grid_pts[np.argmax(norm(np.stack([Ux,Uy,Uz],axis=1),axis=1))]}')
        xumax = grid_pts[np.argmax(norm(np.stack([Ux,Uy,Uz],axis=1),axis=1))]

        # interior wind is solved with the same formula we usually use.
        M_int1,M_int2,M_int3 = gradG_wind(surface_points, source_points_int)
        alpha_int_x = solve_ols(M_int1,y_int1)
        alpha_int_y = solve_ols(M_int2,y_int2)
        alpha_int_z = solve_ols(M_int3,y_int3)
        dGdx_mat_int, dGdy_mat_int, dGdz_mat_int = gradG_wind(grid_pts, source_points_int)
        Ux_int = (dGdx_mat_int @ alpha_int_x)*(interior_mask)
        Uy_int = (dGdy_mat_int @ alpha_int_y)*(interior_mask)
        Uz_int = (dGdz_mat_int @ alpha_int_z)*(interior_mask)
        print(f'max U int: {np.max(norm(np.stack([Ux_int,Uy_int,Uz_int],axis=1),axis=1))}')

        Ux = Ux + Ux_int
        Uy = Uy + Uy_int
        Uz = Uz + Uz_int
        Ux = Ux.reshape(dim)
        Uy = Uy.reshape(dim)
        Uz = Uz.reshape(dim)

    else:
        if z0==0:
            uinf_grid_x = np.zeros(len(grid_pts))+uinf[0]
            uinf_grid_y = np.zeros(len(grid_pts))+uinf[1]
        else:
            uinf_grid_x, uinf_grid_y = get_ABL_wind(grid_pts, z0, z_msr, uinf)
        uinf_grid_z = np.zeros(len(grid_pts))

        if obstacle:

            dGdx_mat_surface, dGdy_mat_surface, dGdz_mat_surface = gradG_wind(surface_points, source_points)

            normal_arr = get_normal_arr(surface_points, shape_params)
            normal_arr_x = normal_arr[:,0]
            normal_arr_y = normal_arr[:,1]
            normal_arr_z = normal_arr[:,2]
            normal_mat_x = np.repeat(normal_arr_x,len(source_points)).reshape(np.shape(dGdx_mat_surface))
            normal_mat_y = np.repeat(normal_arr_y,len(source_points)).reshape(np.shape(dGdx_mat_surface))
            normal_mat_z = np.repeat(normal_arr_z,len(source_points)).reshape(np.shape(dGdx_mat_surface))
            M = dGdx_mat_surface * normal_mat_x + dGdy_mat_surface * normal_mat_y + dGdz_mat_surface * normal_mat_z

            # y = -uinf[0] * normal_arr_x - uinf[1] * normal_arr_y # remember uinf[2] = 0
            if z0 == 0:
                uinf_surface_x = np.zeros(len(surface_points))+uinf[0]
                uinf_surface_y = np.zeros(len(surface_points))+uinf[1]
            else:
                uinf_surface_x,uinf_surface_y = get_ABL_wind(surface_points, z0, z_msr, uinf)

            y = -uinf_surface_x * normal_arr_x - uinf_surface_y * normal_arr_y
            alpha = solve_ols(M,y)
            dGdx_mat,dGdy_mat,dGdz_mat = gradG_wind(grid_pts, source_points)
            Ux = np.reshape((dGdx_mat @ alpha + uinf_grid_x)*(~interior_mask), (Ny,Nz,Nx))
            Uy = np.reshape((dGdy_mat @ alpha + uinf_grid_y)*(~interior_mask), (Ny,Nz,Nx))
            Uz = np.reshape((dGdz_mat @ alpha + uinf_grid_z)*(~interior_mask), (Ny,Nz,Nx))

            if len(source_points_int) > 0:
                M_int1,M_int2,M_int3 = gradG_wind(surface_points, source_points_int)

                y_int1 = dGdx_mat_surface @ alpha + uinf_surface_x # this is u(x) on the surface
                y_int2 = dGdy_mat_surface @ alpha + uinf_surface_y # this is u(y) on the surface
                y_int3 = dGdz_mat_surface @ alpha # this is u(z) on the surface

                # look at wind leakage:
                leakage = y_int1*normal_arr_x + y_int2*normal_arr_y + y_int3*normal_arr_z
                print(f'||u dot n||/sqrt(n): {norm(leakage)/np.sqrt(len(leakage))} (n = {len(leakage)})')

                alpha_int_x = solve_ols(M_int1,y_int1)
                alpha_int_y = solve_ols(M_int2,y_int2)
                alpha_int_z = solve_ols(M_int3,y_int3)

                dGdx_mat_int, dGdy_mat_int, dGdz_mat_int = gradG_wind(grid_pts, source_points_int)

                Ux_int = np.reshape((dGdx_mat_int @ alpha_int_x)*(interior_mask), (Ny,Nz,Nx))
                Uy_int = np.reshape((dGdy_mat_int @ alpha_int_y)*(interior_mask), (Ny,Nz,Nx))
                Uz_int = np.reshape((dGdz_mat_int @ alpha_int_z)*(interior_mask), (Ny,Nz,Nx))

                Ux = Ux + Ux_int
                Uy = Uy + Uy_int
                Uz = Uz + Uz_int
        else:
            Ux = np.reshape(uinf_grid_x, (Ny,Nz,Nx))
            Uy = np.reshape(uinf_grid_y, (Ny,Nz,Nx))
            Uz = np.reshape(uinf_grid_z, (Ny,Nz,Nx))
            alpha = 0
    return Ux, Uy, Uz, alpha

def get_wind_values(x, xj, alpha, z0, z_msr, uinf, interpolate_wind_from_data, wind_data_points, wind_data_values, svd_thresh, max_dist_thresh):
    if interpolate_wind_from_data:
        exps = get_interp_exponents(interpolate_wind_from_data)
        max_neighbors_wind = 12*len(exps) # this maximum is HARDCODED or now, due to space issues.

        # collect points in space: interpolate from wind_data_points, onto grid_pts_exterior.
        tr = KDTree(wind_data_points)
        dists, npi_full = tr.query(x,k=max_neighbors_wind) # npi[i,j] = grid_pts[i] neighbor[j]'s index
        nnv_coord_full = np.zeros((len(x), max_neighbors_wind, 3))
        nnv_coord_full[:,:,0] = wind_data_points[npi_full,0]
        nnv_coord_full[:,:,1] = wind_data_points[npi_full,1]
        nnv_coord_full[:,:,2] = wind_data_points[npi_full,2]
        # interp windfield to grid points (exterior)
        print(f'getting interp matrices for concentration surface points windfield...')
        Vinv, Gx, Gy, Gz, interp_nn = get_interp_matrices(x, nnv_coord_full, 0, exps, svd_thresh, max_dist_thresh)

        npi = npi_full[:,:interp_nn]
        Ux = triquad_interp_values(wind_data_values[:,0],npi,Vinv)
        Uy = triquad_interp_values(wind_data_values[:,1],npi,Vinv)
        Uz = triquad_interp_values(wind_data_values[:,2],npi,Vinv)
        return np.stack([Ux,Uy,Uz],axis=1)
        
    else:
        if z0==0:
            uinf_grid_x = np.zeros(len(x))+uinf[0]
            uinf_grid_y = np.zeros(len(x))+uinf[1]
        else:
            uinf_grid_x, uinf_grid_y = get_ABL_wind(x, z0, z_msr, uinf)
        uinf_grid_z = np.zeros(len(x))
        dGdx_mat,dGdy_mat,dGdz_mat = gradG_wind(x, xj) # later we should change this to outside the function, if this func is called multiple times.
        Ux = (dGdx_mat @ alpha + uinf_grid_x)
        Uy = (dGdy_mat @ alpha + uinf_grid_y)
        Uz = (dGdz_mat @ alpha + uinf_grid_z)
        return np.stack([Ux,Uy,Uz],axis=1)

def get_potential_flow_sphere(pts, shape_params, uinf, interior_mask):
    # potential flow around a sphere.
    if shape_params[-1] != 0 or shape_params[2] !=0 or norm(uinf) != uinf[0]:
        print(f'ERROR: advection-only problem only supported for hemispherical obstacle, with wind in the x direction.')
        return

    u = uinf[0]
    x0 = shape_params[:3]
    a = shape_params[3]
    x = pts[:,0] - shape_params[0]
    y = pts[:,1] - shape_params[1]
    z = pts[:,2] - shape_params[2]

    r = np.sqrt(((pts - x0)**2).sum(axis=1))
    r[r<a] = 1

    Ux = u + (a**3)*(u/2)*((r**2 - 3*x**2)/r**5)
    Uy = (a**3)*(u/2)*((-3*x*y)/r**5)
    Uz = (a**3)*(u)*((-3*x*z)/r**5)

    # Ux = x
    # Uy = y
    # Uz = z
    Ux = Ux*(~interior_mask)
    Uy = Uy*(~interior_mask)
    Uz = Uz*(~interior_mask)
    return Ux, Uy, Uz

def precompute_mfs_matrices(source_points, surface_points, alphasq, shape_params, boundary_type, D, wind_surface_values):
    Ns_conc = len(source_points)

    normal_arr = get_normal_arr(surface_points, shape_params)
    M_diffuse = get_dGdn_conc_mat(surface_points, source_points, alphasq, normal_arr)

    if boundary_type=='Neumann':
        M = M_diffuse
    elif boundary_type=='Robin':
        G_mat_surface = get_G_conc_mat(surface_points, source_points, alphasq)
        udotn_mat = np.repeat((wind_surface_values*normal_arr).sum(axis=1),Ns_conc).reshape(np.shape(G_mat_surface))
        M_adv = G_mat_surface * udotn_mat
        M = -D*M_diffuse + M_adv

    return(M)

def precompute_mfs_matrices2(source_points, source_points_int, surface_points, sigma, alphasq, shape_params,
                             D, G_mat_surface, Ux_mat_surface, Uy_mat_surface, Uz_mat_surface):
    # this one uses the full term for flux J(C), including wind field.
    Ns_conc = len(source_points)

    dGdx_mat_surface, dGdy_mat_surface, dGdz_mat_surface = gradG_conc(surface_points, source_points, np.sqrt(alphasq))
    normal_arr = get_normal_arr(surface_points, shape_params)
    normal_arr_x = normal_arr[:,0]
    normal_arr_y = normal_arr[:,1]
    normal_arr_z = normal_arr[:,2]
    normal_mat_x = np.repeat(normal_arr_x,Ns_conc).reshape(np.shape(dGdx_mat_surface))
    normal_mat_y = np.repeat(normal_arr_y,Ns_conc).reshape(np.shape(dGdx_mat_surface))
    normal_mat_z = np.repeat(normal_arr_z,Ns_conc).reshape(np.shape(dGdx_mat_surface))
    M_diffusion = D*(dGdx_mat_surface * normal_mat_x + dGdy_mat_surface * normal_mat_y + dGdz_mat_surface * normal_mat_z)

    M_wind = -G_mat_surface*(Ux_mat_surface * normal_mat_x + Uy_mat_surface * normal_mat_y + Uz_mat_surface * normal_mat_z)
    M = M_diffusion + M_wind

    if len(source_points_int) > 0:
        M_int = get_G_int_mat(surface_points,source_points_int,sigma)
    else:
        M_int = None

    return(M, M_int)

def getmfsy(Cp,ik,il,Dcheb,nnv,AtA_invAt,normals,Ux_surface,Uy_surface,Uz_surface):
    dCdx = np.real(get_x_deriv(Cp,ik))
    dCdy = np.real(get_y_deriv(Cp,il))
    dCdz = np.real(get_z_deriv(Cp, Dcheb))
    dCdx_interpolated = triquad_interp(dCdx,nnv,AtA_invAt,solve_method)
    dCdy_interpolated = triquad_interp(dCdy,nnv,AtA_invAt,solve_method)
    dCdz_interpolated = triquad_interp(dCdz,nnv,AtA_invAt,solve_method)
    C_interpolated = triquad_interp(Cp,nnv,AtA_invAt,solve_method)

    y_diff = -dCdx_interpolated*normals[:,0] - dCdy_interpolated*normals[:,1] - dCdz_interpolated*normals[:,2]

    y_wind = C_interpolated*(Ux_surface*normals[:,0] + Uy_surface*normals[:,1] + Uz_surface*normals[:,2])
    # if norm(Uz_surface)==0:
    #     print(f'naive ||y_diff||: {norm(y_diff)}')
    #     print(f'naive ||y_wind||: {norm(y_wind)}')
    # if norm(Uz_surface)>0:
    #     print(f'non naive ||y_diff||: {norm(y_diff)}')
    #     print(f'non naive ||y_wind||: {norm(y_wind)}')

    y = y_diff + y_wind

    return y

def is_interior_vec(grid_pts, params):
    shape = params[-1]
    if shape==0:
        x0 = np.array([params[0],params[1],params[2]])
        r = params[3]
        dists = np.sqrt(((grid_pts - x0)**2).sum(axis=1))
        return dists < r
    elif shape==1:
        x0 = np.array([params[0],params[1],params[1]*0])
        h = params[2]
        r = params[3]
        return ((grid_pts[:,2]<h) & (norm(np.stack([
            grid_pts[:,0],grid_pts[:,1],grid_pts[:,1]*0
            ],axis=1) - x0, axis=1) < r)) | ((grid_pts[:,2] >= h) & (norm(grid_pts-np.array([params[0],params[1],params[2]]),axis=1)<r) )
    
def in_Ch_support_vec(pts, params, lambdasq, cutoff, interior_mask):
    shape = params[-1]
    if shape==0:
        x0 = np.array([params[0],params[1],params[2]])
        r = params[3]
        dists = np.sqrt(((pts - x0)**2).sum(axis=1))
        mask = interior_mask | (dists > r + cutoff/np.sqrt(lambdasq))
        return ~mask

def get_nearest_vec(surface_points,grid_pts,interior_mask,Nx,Nz, n=1000, chunk = 128):
    # surface_pts in (Ns,3), grid_pts in (N,3)
    # actually takes n nearest
    # returns Ns-by-n-by-3 grid, the dimensions are y_idx,z_idx,x_idx.
    i = 0
    order = []
    while i*chunk < len(surface_points):
        # print(f'chunk: {i}')
        sq = surface_points[(i*chunk):((i+1)*chunk), np.newaxis, :] - grid_pts[np.newaxis, :, :]  # (Ns, N, 3)
        dists = np.sqrt((sq ** 2).sum(axis=2))                               # (Ns, N)
        large = np.finfo(np.float64).max / 2
        mask = interior_mask[np.newaxis, :] | (dists == 0.0)   # (Ns, N)
        dists = np.where(mask, large, dists) # set masked values to large.
        order.append(np.argsort(dists, axis=1)[:, :n])    # (Ns, n)
        i = i+1

    # ── Convert flat indices back to (y_idx,z_idx,x_idx) pairs ─────────────────
    order = np.concatenate(order)
    x_indices = order % Nx
    y_indices = order // (Nx*Nz)
    z_indices = (order // Nx) % Nz
    indices = np.stack([y_indices, z_indices, x_indices], axis=2)
    return indices.astype(int)

def get_nnv_coord(surface_points,grid_pts,xx,yy,zz,interior_mask):
    Nx = len(xx)
    Nz = len(zz)
    nnv = get_nearest_vec(surface_points,grid_pts,interior_mask,Nx,Nz) # nnv stands for "nearest neighbor vector"
    nnv_coord = np.zeros(np.shape(nnv))
    nnv_coord[:,:,0] = xx[nnv[:,:,2]]
    nnv_coord[:,:,1] = yy[nnv[:,:,0]]
    nnv_coord[:,:,2] = zz[nnv[:,:,1]]
    return nnv_coord,nnv

def get_interp_exponents(p):
    """Monomial exponents of total degree <= p in graded order.

    Index 0 is the constant, indices 1, 2, 3 are x, y, z.
    """
    e = [(a, b, d - a - b)
         for d in range(p + 1)
         for a in range(d, -1, -1)
         for b in range(d - a, -1, -1)]
    return np.array(e)

def get_interp_matrices(surface_points, nnv_coord_full, interp_nn_initial, exps, svd_thresh, max_dist_thresh):
    ## get the matrix to invert.
    ill_conditioned = True
    max_distance = 0
    interp_nn = interp_nn_initial
    nterms = len(exps)
    maxneighbors = np.shape(nnv_coord_full)[1]
    print(f'maxneighbors: {maxneighbors}')
    print(f'nterms: {nterms}')
    
    while ill_conditioned and (max_distance < max_dist_thresh) and (interp_nn + 3*nterms <= maxneighbors):
        interp_nn = interp_nn + 3*nterms # this 3 is hardcoded for now, might want more granular search later.
        print(f'trying interp_nn = {interp_nn}')
        nnv_coord = nnv_coord_full[:,:interp_nn,:]
        Ns = len(nnv_coord_full)

        # first, get V. V[i,j,k] = (nnv[i,j] - surface_point[i])[0]**(exps[k,0]) + ... + (nnv[i,j] - surface_point[i])[2]**(exps[k,2])
        Xs = nnv_coord - surface_points[:,np.newaxis,:] # Xs[i,j,k] = (nnv[i,j] - surface_points[i])[k]
        V = np.zeros((len(surface_points), interp_nn, nterms))
        for k in np.arange(nterms):
            V[:,:,k] = Xs[:,:,0]**(exps[k,0]) * Xs[:,:,1]**(exps[k,1]) * Xs[:,:,2]**(exps[k,2])

        # find max distance from a surf point to a neighbor
        R = np.sqrt((Xs**2).sum(axis=2))
        max_distance = np.max(R)

        # rescale rows and columns of V before inverting
        D = norm(V, axis=1)
        D[D == 0] = 1
        A = V / D[:,None,:]

        # now, get pseudoinverse of A. This requires choosing a threshold for singular values. For each system, keep track of how many singular values were discarded.
        U, S, Vh = np.linalg.svd(A, full_matrices=False) # if A is (nn,nterms) with nn > nterms, then just store the first nterms rows.
        keep = S / S[:,:1] > svd_thresh
        num_svals_discarded = np.sum(~keep, axis=1)
        print(f'np.max(num_svals_discarded): {np.max(num_svals_discarded)}')
        print(f'number ill conditioned: {np.sum(num_svals_discarded>0)}')
        if np.sum(num_svals_discarded>0):
            ill_conditioned = True
        else:
            ill_conditioned = False
        
    if max_distance >= max_dist_thresh:
        print(f'Warning: reached max distance threshold for interpolation.')
    print(f'Max distance for interpolation: {max_distance}')
    if interp_nn > maxneighbors:
        print(f'warning: max neighbors (provided by nnv) has been reached.')
    print(f'Number of systems still ill-conditioned: {np.sum(num_svals_discarded>0)} out of {len(num_svals_discarded)}.')

    Sinv = np.where(keep, 1.0 / np.where(keep, S, 1.0), 0.0)
    Ainv_scaled = np.einsum('bik,bk,bkj -> bij', Vh.transpose((0,2,1))[:,:4,:], Sinv, U.transpose((0,2,1)))

    # rescale
    Ainv = Ainv_scaled / D[:,:4,None]

    Vinv_shape = (Ns, interp_nn*Ns)
    row_idxs = np.repeat(np.arange(Ns),interp_nn)
    col_idxs = np.arange(interp_nn*Ns)

    Vinv_data = Ainv[:,0,:].ravel()
    Vinv = sparse.csr_matrix((Vinv_data, (row_idxs, col_idxs)), shape=Vinv_shape)
    Gx_data = Ainv[:,1,:].ravel()
    Gx = sparse.csr_matrix((Gx_data, (row_idxs, col_idxs)), shape=Vinv_shape)
    Gy_data = Ainv[:,2,:].ravel()
    Gy = sparse.csr_matrix((Gy_data, (row_idxs, col_idxs)), shape=Vinv_shape)
    Gz_data = Ainv[:,3,:].ravel()
    Gz = sparse.csr_matrix((Gz_data, (row_idxs, col_idxs)), shape=Vinv_shape)

    return Vinv, Gx, Gy, Gz, interp_nn

def col_scaled_pseudoinv(M):
    D = norm(M, axis=0)
    D[D == 0] = 1
    A = M / D[None,:]
    U, S, Vh = np.linalg.svd(A, full_matrices=False)
    if any(S==0):
        print(f'Error: matrix M is rank-deficient')
    else:
        Sinv = 1/S
    V = np.transpose(Vh)
    Uh = np.transpose(U)
    Minv_scaled = V@np.diag(Sinv)@Uh
    Minv = Minv_scaled / D[:,None]
    return Minv

def triquad_interp_old(C,nnv,AtA_invAt,solve_method):
    # nnv should be Ns-by-27-by-3.
    # it has [y-coord,z-coord,x-coord]
    # should work for quadratic and linear interpolation
    Ns = len(nnv)
    ncols = np.shape(AtA_invAt)[1]
    nterms = ncols // Ns
    big_y = C[nnv[:,:,0], nnv[:,:,1], nnv[:,:,2]].reshape((-1))

    if solve_method == 'invert':
        beta = AtA_invAt @ big_y
    elif solve_method == 'lsqr':
        beta = lsqr(AtA_invAt, big_y)[0]
    print(f'norm beta: {norm(beta)}')
    Ainv = splu(AtA_invAt)
    f = beta[np.arange(Ns)*nterms]

    return f

def triquad_interp(C,nnv,Vinv,Gx,Gy,Gz):
    big_y = C[nnv[:,:,0], nnv[:,:,1], nnv[:,:,2]].reshape((-1))
    val = Vinv @ big_y
    grad = np.stack([Gx @ big_y, Gy @ big_y, Gz @ big_y], axis=1)
    return val, grad

def triquad_interp_values(C,npi,Vinv):
    big_y = C[npi.ravel()]
    val = Vinv @ big_y
    return val

def triquad_interp_values_and_grad(C,npi,Vinv,Gx,Gy,Gz):
    big_y = C[npi.ravel()]
    val = Vinv @ big_y
    grad = np.stack([Gx @ big_y, Gy @ big_y, Gz @ big_y], axis=1)
    return val, grad

def get_Ch_old(
        Cp,
        surface_points,
        ik,il,Dcheb,
        nnv,AtA_invAt,
        shape_params,normals,
        MtMinvMt,
        interior_mask,solve_method,
        G_mat,
        evaluate, M, M_eval, eval_pts, nnv_eval, AtA_invAt_eval,
           ):
    # here, only calculate Ch on the exterior. Add Ch_int later.
    
    dim = (len(Cp),len(Cp[0]),len(Cp[0,0]))
    Ny,Nz,Nx = dim

    dCdx = np.real(get_x_deriv(Cp,ik))
    dCdy = np.real(get_y_deriv(Cp,il))
    dCdz = np.real(get_z_deriv(Cp, Dcheb))

    dCdx_interpolated = triquad_interp(dCdx,nnv,AtA_invAt,solve_method)
    dCdy_interpolated = triquad_interp(dCdy,nnv,AtA_invAt,solve_method)
    dCdz_interpolated = triquad_interp(dCdz,nnv,AtA_invAt,solve_method)

    y = -dCdx_interpolated*normals[:,0] - dCdy_interpolated*normals[:,1] - dCdz_interpolated*normals[:,2] # this is flux against the surface of the obstacle, assuming u dot n = 0

    alpha = MtMinvMt @ y # to make gradG dot n = 0
    Ch = (G_mat @ alpha)*(~interior_mask)
    if Ch.sum() == 0:
        print('ERROR: Ch is 0.')

    # if use_int == 1: # for non-axisymmetric extension
    #     y_int = G_mat_surface @ alpha
    #     if use_deriv_for_int:
    #         y_int_x = dGdx_mat_surface @ alpha
    #         y_int_y = dGdy_mat_surface @ alpha
    #         y_int_z = dGdz_mat_surface @ alpha
    #         y_int = np.stack([y_int, y_int_x, y_int_y, y_int_z]).ravel()
    #     alpha_int = MinttMintinvMintt @ y_int
    #     Ch = Ch + (G_mat_int @ alpha_int)*(interior_mask)
    # elif use_int == 2: # for axisymmetric extension
    #     ft = G_mat_surface @ alpha
    #     # gt can be optimized to only one multiplication
    #     gt = (dGdx_mat_surface @ alpha)*normals_int[:,0] + (dGdy_mat_surface @ alpha)*normals_int[:,1] + (dGdz_mat_surface @ alpha)*normals_int[:,2]
    #     c,d = get_cd(ABCDtrans_inv,ft,gt,M,N,c_idxs,d_idxs)
    #     Ch = Ch + (k1mat @ c + k2mat @ d)*(interior_mask)
    #     alpha_int = np.stack([c,d],axis=1)
    # else:
    #     alpha_int = 0

    Ch = np.reshape(Ch, (Ny,Nz,Nx))
    
    if evaluate:
        print(f'evaluating...')
        print(f'||Ma - y||/||y||: {norm(M @ alpha - y)/norm(y)}')
        
        eval_normals = get_normal_arr(eval_pts, shape_params)
        dCdx_interpolated_eval = triquad_interp(dCdx,nnv_eval,AtA_invAt_eval,solve_method)
        dCdy_interpolated_eval = triquad_interp(dCdy,nnv_eval,AtA_invAt_eval,solve_method)
        dCdz_interpolated_eval = triquad_interp(dCdz,nnv_eval,AtA_invAt_eval,solve_method)
        leakages_Cp = dCdx_interpolated_eval*eval_normals[:,0] + dCdy_interpolated_eval*eval_normals[:,1] + dCdz_interpolated_eval*eval_normals[:,2] # note that this leakage doesn't account for wind

        leakages_Ch = M_eval @ alpha
        leakages_new = leakages_Ch + leakages_Cp
        print(f'relative RMSE: {norm(leakages_new)/norm(leakages_Cp)}')
        
        return alpha, Ch, leakages_new, leakages_Cp
    else: 
        return alpha, Ch, 0, 0

def get_plan(Nx,Ny,Nz,Lx,Ly,Lz,dx,dy,targs,eps=1e-08):
    mx = Nx
    my = Ny
    mz = 2*Nz-1
    plan = fi.Plan(2, (mx, my, mz), eps=eps, isign=1, dtype=complex, n_trans=4)
    # tx = targs[:,0]*2*pi/Lx
    # ty = targs[:,1]*2*pi/Ly
    tx = (targs[:,0]-dx)*2*pi/Lx # gotta subtract dx because our actual input points are shifted fwd by dx
    ty = (targs[:,1]-dy)*2*pi/Ly # gotta subtract dy because our actual input points are shifted fwd by dy
    tz = numpy.arccos(2*(targs[:,2]/Lz)-1)

    # write to CPU:
    tx = tohost(tx)
    ty = tohost(ty)
    tz = tohost(tz)
    plan.setpts(tx,ty,tz)
    return plan

def get_f_coefs(C):
    C = numpy.array(C,dtype=complex)
    C_trans1 = numpy.fft.fft2(C,axes=(0,2))
    # reorder the frequencies to agree with finufft
    C_trans1 = numpy.fft.fftshift(C_trans1,axes=(0,2))
    C_trans2 = dct(C_trans1,type=1,axis=1)
    C_trans2[:,0,:] = C_trans2[:,0,:]/2
    C_trans2[:,-1,:] = C_trans2[:,-1,:]/2
    C_trans3 = numpy.concatenate([C_trans2[:, :0:-1, :], C_trans2[:, :1, :]*2, C_trans2[:, 1:, :]],axis=1)
    C_trans4 = C_trans3.transpose(2,0,1) # x,y,z
    return C_trans4

def execute_nufft_plan(plan,C,ik,il,D):
    # should return a cupy array, if on gpu.

    # write to CPU.
    C = tohost(C)
    ik = tohost(ik)
    il = tohost(il)
    D = tohost(D)

    ik = numpy.fft.fftshift(ik)
    il = numpy.fft.fftshift(il)

    Nx = len(ik)
    Ny = len(il)
    Nz = len(D)
    ctrans = get_f_coefs(C)
    ctrans_dx = ik[:,None,None]*ctrans
    ctrans_dy = il[None,:,None]*ctrans
    ctrans_dz = get_f_coefs(D@C) # this is inefficient and innaccurate way of getting z derivative, should change later.
    modes = numpy.stack([ctrans, ctrans_dx, ctrans_dy, ctrans_dz])
    out = plan.execute(modes)/(Nx*Ny*2*(Nz-1))
    val = np.array(out[0]).T
    grad = np.array(out[1:]).T
    return val, grad

def get_Ch(
        Cp,
        surface_points,
        ik,il,Dcheb,
        interp_type,

        nnv,Vinv,Gx,Gy,Gz,
        nnv_eval,Vinv_eval,Gx_eval,Gy_eval,Gz_eval,
        plan,plan_eval,

        shape_params,normals,
        MtMinvMt,
        interior_mask,
        G_mat,
        boundary_type,D,wind_surface_values,
        evaluate, M, M_eval, eval_pts, wind_eval_values,
           ):
    # here, only calculate Ch on the exterior. Add Ch_int later.
    
    dim = (len(Cp),len(Cp[0]),len(Cp[0,0]))
    Ny,Nz,Nx = dim

    if interp_type == 'polynomial':
        interp_surface_values, interp_surface_grad = triquad_interp(Cp,nnv,Vinv,Gx,Gy,Gz)
    elif interp_type == 'nufft':
        interp_surface_values, interp_surface_grad = execute_nufft_plan(plan,Cp,ik,il,Dcheb)


    dCdx_interpolated = interp_surface_grad[:,0]
    dCdy_interpolated = interp_surface_grad[:,1]
    dCdz_interpolated = interp_surface_grad[:,2]
    if evaluate and (len(surface_points) != len(np.unique(dCdx_interpolated))):
        print(f'Warning: interpolated surface values are not unique: {len(surface_points)} vs {len(np.unique(dCdx_interpolated))}')

    y_diff = -dCdx_interpolated*normals[:,0] - dCdy_interpolated*normals[:,1] - dCdz_interpolated*normals[:,2]
    if boundary_type=='Neumann':
        y = y_diff # this is flux against the surface of the obstacle, assuming u dot n = 0
    elif boundary_type=='Robin':
        y_adv = interp_surface_values * (wind_surface_values * normals).sum(axis=1)
        y = -D*y_diff - y_adv

    alpha = MtMinvMt @ y # to make gradG dot n = 0
    Ch = (G_mat @ alpha)*(~interior_mask)
    if Ch.sum() == 0:
        print('ERROR: Ch is 0.')

    Ch = np.reshape(Ch, (Ny,Nz,Nx))
    
    if evaluate:
        print(f'evaluating...')
        print(f'||Ma - y||/||y||: {norm(M @ alpha - y)/norm(y)}')
        
        eval_normals = get_normal_arr(eval_pts, shape_params)
        if interp_type == 'polynomial':
            interp_eval_values, interp_eval_grad = triquad_interp(Cp,nnv_eval,Vinv_eval,Gx_eval,Gy_eval,Gz_eval)
        elif interp_type == 'nufft':
            interp_eval_values, interp_eval_grad = execute_nufft_plan(plan_eval,Cp,ik,il,Dcheb)
        dCdx_interpolated_eval = interp_eval_grad[:,0]
        dCdy_interpolated_eval = interp_eval_grad[:,1]
        dCdz_interpolated_eval = interp_eval_grad[:,2]

        y_diff = -dCdx_interpolated_eval*eval_normals[:,0] - dCdy_interpolated_eval*eval_normals[:,1] - dCdz_interpolated_eval*eval_normals[:,2]
        if boundary_type=='Neumann':
            y = y_diff # this is flux against the surface of the obstacle, assuming u dot n = 0
        elif boundary_type=='Robin':
            y_adv = interp_eval_values * (wind_eval_values * eval_normals).sum(axis=1)
            y = -D*y_diff - y_adv

        leakages_Cp = -y # if using neumann boundary conditions, doesn't account for wind.

        leakages_Ch = M_eval @ alpha
        leakages_new = leakages_Ch + leakages_Cp
        print(f'relative RMSE: {norm(leakages_new)/norm(leakages_Cp)}')
        print(f'denominator: {norm(leakages_Cp)}')
        return alpha, Ch, leakages_new, leakages_Cp
    else: 
        return alpha, Ch, 0, 0

def get_C_int(Cp,
        nnv,AtA_invAt,
        MinttMintinvMintt,
        interior_mask,
        G_mat_int,
        solve_method):
    dim = (len(Cp),len(Cp[0]),len(Cp[0,0]))
    Ny,Nz,Nx = dim

    y_int = triquad_interp(Cp,nnv,AtA_invAt,solve_method)
    alpha_int = MinttMintinvMintt @ y_int
    Ch = (G_mat_int @ alpha_int)*(interior_mask)
    Ch = np.reshape(Ch, (Ny,Nz,Nx))

    # print(f'max y_int: {np.max(y_int)}')
    # print(f'max alpha * (2*pi*sigma^2)^(3/2): {np.max(np.abs(alpha_int))*(2*pi*0.5**2)**(3/2)}')
    # print(f'max Ch: {np.max(Ch)}')
    # sys.exit()
    print(f'norm Ch: {norm(Ch)}')
    return alpha_int,Ch

def get_axisymmetric_mfs_points(M,N,rs_ratio,shape_params,rotate_Qmn):
    if shape_params[-1]==1: # silo
        h = shape_params[2]
        r = shape_params[3]
        rs = r*rs_ratio
        L = h + pi*r/2
        Ls = h + pi*rs/2
        Qn_z = np.linspace(L/(N+1),L-L/(N+1),N)
        Qns_z = np.linspace(Ls/(N+1),Ls-Ls/(N+1),N)
        idxs = np.where(Qn_z>h)[0]
        idxss = np.where(Qns_z>h)[0]
        dth = np.zeros(N)
        dths = np.zeros(N)
        dth[idxs] = (Qn_z[idxs]-h)/r
        dths[idxss] = (Qns_z[idxss]-h)/rs
        Qn_x = r*np.cos(dth)
        Qns_x = rs*np.cos(dths)
        Qn_z[idxs] = h + r*np.sin(dth[idxs])
        Qns_z[idxss] = h + rs*np.sin(dths[idxss])
        phim = np.arange(M)*2*pi/M
        Qmn_x = np.ravel(Qn_x[np.newaxis,:]*np.cos(phim)[:,np.newaxis])
        Qmns_x = np.ravel(Qns_x[np.newaxis,:]*np.cos(phim)[:,np.newaxis])
        Qmn_y = np.ravel(Qn_x[np.newaxis,:]*np.sin(phim)[:,np.newaxis])
        Qmns_y = np.ravel(Qns_x[np.newaxis,:]*np.sin(phim)[:,np.newaxis])
        Qmn_z = np.ravel(Qn_z[np.newaxis,:]*np.ones(M)[:,np.newaxis])
        Qmns_z = np.ravel(Qns_z[np.newaxis,:]*np.ones(M)[:,np.newaxis])
        
        Qmn = np.stack([Qmn_x,Qmn_y,Qmn_z],axis=1)
        Qmns = np.stack([Qmns_x,Qmns_y,Qmns_z],axis=1)
        if rotate_Qmn: # rotate about z axis
            Qmns = rotate(Qmns, rotate_Qmn)
        Qmn = Qmn + np.array([shape_params[0], shape_params[1], shape_params[0]*0])
        Qmns = Qmns + np.array([shape_params[0], shape_params[1], shape_params[0]*0])
        
        return Qmn, Qmns # each of these are (MN, 3)

def get_fgtrans(ft,gt,M,N):
    ftrans = fft(ft.reshape(M,N),axis=0,norm='ortho')
    gtrans = fft(gt.reshape(M,N),axis=0,norm='ortho')
    return ftrans,gtrans

def get_big_transformed_rhs(ft,gt,M,N):
    ftrans,gtrans = get_fgtrans(ft,gt,M,N) # ftrans, gtrans are M-by-N matrices
    rhs = np.concatenate([ftrans,gtrans],axis=1).ravel()
    return rhs

def solve_cdtrans(ABCDtrans_pinv,f,g,M,N):
    rhs = get_big_transformed_rhs(f,g,M,N)
    cdtrans = ABCDtrans_pinv @ rhs # this is [c1 d1 c2 d2 ...] (2NM,) and each ci and di is (N,)
    return cdtrans

def get_cd(ABCDtrans_pinv,f,g,M,N,c_idxs,d_idxs):
    cdtrans = solve_cdtrans(ABCDtrans_pinv,f,g,M,N)
    ctrans = cdtrans[c_idxs]
    dtrans = cdtrans[d_idxs]
    c = ifft(ctrans.reshape(M,N),axis=0,norm='ortho').ravel()
    d = ifft(dtrans.reshape(M,N),axis=0,norm='ortho').ravel()
    return np.real(c),np.real(d)

def get_Ch_int_axisymmetric(alpha,
                            G_mat_surface, dGdn_mat_surface,
                            ABCDtrans_pinv, M, N, c_idxs, d_idxs,
                            k1mat, k2mat, interior_mask,
                            shape):
    ft = G_mat_surface @ alpha
    # gt can be optimized to only one multiplication
    gt = dGdn_mat_surface @ alpha
    c,d = get_cd(ABCDtrans_pinv,ft,gt,M,N,c_idxs,d_idxs)
    Ch_int = (k1mat @ c + k2mat @ d)*(interior_mask)
    alpha_int = np.stack([c,d],axis=1)
    Ch_int = np.reshape(Ch_int, shape)
    return Ch_int, alpha_int

def get_ABCD(M,N,Pmn,Qmn,k1,k2,gradk1,gradk2,shape_params):
    P1 = Pmn.reshape((M,N,3))[0]
    Qmn = Qmn.reshape((M,N,3))
    diffs = P1[:,np.newaxis,np.newaxis,:] - Qmn.transpose((1,0,2))[np.newaxis,:,:,:]
    normals = get_normal_arr(P1,shape_params)
    gradk1s = gradk1(diffs)
    gradk2s = gradk2(diffs)
    A = k1(diffs)
    B = k2(diffs)
    C = (gradk1s * normals[:,np.newaxis,np.newaxis,:]).sum(axis=-1)
    D = (gradk2s * normals[:,np.newaxis,np.newaxis,:]).sum(axis=-1)
    return A,B,C,D

def get_ABCDtrans(M,N,Pmn,Qmn,k1,k2,gradk1,gradk2,shape_params):
    A,B,C,D = get_ABCD(M,N,Pmn,Qmn,k1,k2,gradk1,gradk2,shape_params)
    # print(f'condn number for A[:,:,0]: {np.linalg.cond(A[:,:,0])}')
    # print(f'condn number for B[:,:,0]: {np.linalg.cond(B[:,:,0])}')
    # print(f'condn number for C[:,:,0]: {np.linalg.cond(C[:,:,0])}')
    # print(f'condn number for D[:,:,0]: {np.linalg.cond(D[:,:,0])}')
    Atrans = ifft(A,axis=2,norm='forward').transpose((2,0,1)) # putting 'forward' on the ifft should remove the normalization factor
    Btrans = ifft(B,axis=2,norm='forward').transpose((2,0,1))
    Ctrans = ifft(C,axis=2,norm='forward').transpose((2,0,1))
    Dtrans = ifft(D,axis=2,norm='forward').transpose((2,0,1))
    return Atrans, Btrans, Ctrans, Dtrans

def prefactor_block_ABCDtrans(M,N,Pmn,Qmn,k1,k2,gradk1,gradk2,shape_params):
    Atrans, Btrans, Ctrans, Dtrans = get_ABCDtrans(M,N,Pmn,Qmn,k1,k2,gradk1,gradk2,shape_params)
    ABtrans = np.concatenate([Atrans,Btrans],axis=2)
    CDtrans = np.concatenate([Ctrans,Dtrans],axis=2)
    ABCDtrans = np.concatenate([ABtrans,CDtrans],axis=1)
    block_ABCDtrans = g_block_diag(ABCDtrans, format='csc')
    # ABCDtrans_inv = splu(block_ABCDtrans)
    ABCDtrans_pinv = pinv(block_ABCDtrans.toarray())
    return ABCDtrans_pinv

def get_interp_matrix(surface_points, nnv_coord, interp_type, solve_method):
        if interp_type == 'quadratic':
            interp_nn = 27
            nterms = 27
            order = 3
        elif interp_type == 'linear':
            interp_nn = 8
            nterms = 8
            order = 2
        nnv_coord = nnv_coord[:,:nterms,:]
        big_A = np.zeros((interp_nn*len(surface_points), nterms*len(surface_points)))
        Xs = nnv_coord - surface_points[:,np.newaxis,:] # Xs[i,j,k] = (nnv[i,j] - surface_points[i])[k]
        Y = np.zeros((len(surface_points), interp_nn, nterms)) # Y[i,j,k] = (nnv_coord[i,j]-surface_point[i])[0]**(k%3) * (nnv_coord[i,j]-surface_point[i])[0]**((k//3)%3) * (nnv_coord[i,j]-surface_point[i])[0]**(k//9)
        for k in np.arange(nterms):
            Y[:,:,k] = Xs[:,:,0]**(k%order) * Xs[:,:,1]**((k//order)%order) * Xs[:,:,2]**(k//(order**2))
        
        row_idxs = np.repeat(np.arange(len(surface_points))*interp_nn, nterms)
        col_idxs = np.arange(nterms*len(surface_points))
        for j in np.arange(interp_nn):
            big_A[row_idxs + j, col_idxs] = Y[:,j,:].reshape((-1))
    
        ### these 3 lines are the slow ones
        if solve_method == 'invert':
            AtA_inv = np.linalg.pinv(big_A.transpose() @ big_A)
            A_t = big_A.transpose()
            AtA_invAt = AtA_inv @ A_t
            return AtA_invAt
        elif solve_method == 'lsqr':
            return sparse.csc_matrix(big_A)

