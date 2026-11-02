import pickle
from datetime import datetime
import sys
from SpectralAdvectionDiffusion import *
import os
import time

gpu = True
if gpu:
    print('using gpu')
    import cupy as np
    from cupyx.scipy.sparse.linalg import splu
    from cupyx.scipy import sparse
    from cupyx.scipy import linalg as la
else:
    print('not using gpu')
    import numpy as np
    from scipy.sparse.linalg import splu
    from scipy import sparse
    from scipy import linalg as la

class simulate:
    def __init__(
    # simulation parameters
    self,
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

    # wind parameters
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
    Ns_conc_ratio,
    Nb_conc_int,
    Ns_conc_int_ratio,
    sigma,
    threshold,
    use_deriv_for_int,
    interior_extension_function,
    use_int,
    surface_interp_type,

    # boundary parameters
    boundary_threshold,

    # diagnostic parameters
    Nb_conc_eval,

    wind_only,
    ):
        pi = np.pi
        norm = np.linalg.norm
        
        self.Nx = int(np.round(Lx / dx))
        if self.Nx%2:
            self.Nx = self.Nx+1
        self.Ny = int(np.round(Ly / dx))
        if self.Ny%2:
            self.Ny = self.Ny+1
        Lx = dx*self.Nx
        Ly = dx*self.Ny
        self.Nz = int(np.round(pi/(np.arcsin(2*dx/Lz))+1)) # this should make the ratio dx/dz close to 1 at the center.
        self.xx = dx*np.arange(1,self.Nx+1)
        self.yy = dx*np.arange(1,self.Ny+1)
        Dcheb0,zz0 = cheb(self.Nz-1)
        self.zz = Lz*0.5*(zz0+1)
        self.Dcheb = Dcheb0 / (Lz*0.5)
        self.Y,self.Z,self.X = np.meshgrid(self.yy,self.zz,self.xx, indexing='ij')
        dim = np.shape(self.Y)
        self.shape = dim
        self.total_grid_pts = dim[0]*dim[1]*dim[2]
        print(f'grid shape: {np.shape(self.X)}, total grid points: {self.total_grid_pts}')
        if self.total_grid_pts > 500000:
            print(f'WARNING: TOTAL GRID POINTS EXCEEDS 500,000. MALOC ERROR EXPECTED.')
        print(f'min dz: {np.min(self.zz[:-1]-self.zz[1:])}')

        dt = 1/nsteps_per_second
        self.nsteps = int(np.round(stop_time/dt))
        self.dt = stop_time/self.nsteps # adjust dt to divide stop_time

        kk = np.zeros(self.Nx)
        for i in range(1,self.Nx//2):
            kk[i]=i
            kk[self.Nx-i]=-i
        self.kk = 2*pi*kk / Lx
        self.ik = 1j * self.kk

        ll = np.zeros(self.Ny)
        for i in range(1,self.Ny//2):
            ll[i]=i
            ll[self.Ny-i]=-i
        self.ll = 2*pi*ll / Ly
        self.il = 1j * self.ll

        kk = np.concatenate([np.arange(self.Nx/2+1), np.arange(-self.Nx/2+1,0)])
        kk = 2*pi*kk / Lx
        self.ksq = kk**2
        ll = np.concatenate([np.arange(self.Ny/2+1), np.arange(-self.Ny/2+1,0)])
        ll = 2*pi*ll / Ly
        self.lsq = ll**2

        if D==0:
            print('D = 0')
            wind_only = True
            self.lambdasq = 0
            self.alphasq = 0

        if wind_only or not obstacle:
            use_int = False

        if not interpolate_wind_from_data:
            wind_data_points = None
            wind_data_values = None

        if surface_interp_type == 'linear':
            interp_nn = 8 # minimum value for a fully determined linear system in 3D
        elif surface_interp_type == 'quadratic':
            interp_nn = 27 # minimum value for a fully determined quadratic system in 3D
            
        if D>0:
            self.lambdasq = 1/D/self.dt # used for solving at step 1
            if timestepper == 'SBDF':
                self.alphasq = (gamma+.5)/(self.dt*(D*(gamma+c/2))) # used in steps n > 1
            elif timestepper == 'RK3':
                self.alphasq = 2/(D*dt)

            self.SIMat = SecondIntegralMatrix(self.Nz)
            self.SIMat_arr = self.SIMat[0:self.Nz,:].toarray()

            self.y_ids = np.array([np.array([nk*self.Nz,nk*self.Nz+1]) for nk in np.arange(self.Nx*self.Ny)]).reshape((-1))
            self.x_idxs = np.ravel(np.array([np.arange(self.Nz) + nk*(self.Nz+2) for nk in np.arange(self.Nx*self.Ny)]))
            self.y_idxs = np.ravel(np.array([np.array([self.Nz*nk + 2*(nk-1), self.Nz*nk + 2*(nk-1) + 1]) for nk in np.arange(1,self.Nx*self.Ny+1)]))

            self.lambda_k = np.repeat(np.array([self.lambdasq]), self.Nx*self.Ny).reshape((self.Nx,self.Ny)) + ((self.kk**2)[:,np.newaxis] + (self.ll**2)[np.newaxis, :])
            self.alpha_k = np.repeat(np.array([self.alphasq]), self.Nx*self.Ny).reshape((self.Nx,self.Ny)) + ((self.kk**2)[:,np.newaxis] + (self.ll**2)[np.newaxis, :])

            H = Lz/2
            print('factoring integral matrices...')
            start = time.time()

            SIDiag = g_block_diag([sparse.coo_matrix(self.SIMat[0:self.Nz,0:self.Nz])]*self.Nx*self.Ny, format='csc')
            bigA0 = sparse.diags(np.ones(self.Ny*self.Nx*self.Nz), dtype=complex) - H**2 * sparse.diags(np.repeat(self.lambda_k.transpose().reshape((-1)),self.Nz)) @ SIDiag
            bigAn = sparse.diags(np.ones(self.Ny*self.Nx*self.Nz), dtype=complex) - H**2 * sparse.diags(np.repeat(self.alpha_k.transpose().reshape((-1)),self.Nz)) @ SIDiag
            bigA0 = sparse.csc_matrix(bigA0)
            bigAn = sparse.csc_matrix(bigAn)
            print(f'time: {time.time()-start}')
            # print(f'err in bigAs: {np.sqrt((bigA0_old - bigA0).power(2).sum())}')

            self.bigAinv0 = splu(bigA0)
            self.bigAinvn = splu(bigAn)

            print('factoring boundary condition matrices...')

            BCs = BCRows(self.Nz)
            self.BCs = BCs
            
            start = time.time()

            lambda_k_long = np.transpose(self.lambda_k).ravel()
            alpha_k_long = np.transpose(self.alpha_k).ravel()
            k0_bool = lambda_k_long != 0
            kn_bool = alpha_k_long != 0
            block_SI_2 = sparse.vstack([sparse.coo_matrix(self.SIMat[0:self.Nz, self.Nz:(self.Nz+2)])]*self.Nx*self.Ny)
            bigB0 = -H**2 * sparse.diags(np.repeat(lambda_k_long, self.Nz)) @ block_SI_2
            bigBn = -H**2 * sparse.diags(np.repeat(alpha_k_long, self.Nz)) @ block_SI_2

            bigBC20 = np.vstack([BCs[1,:], H*BCs[2,:]]*self.Nx*self.Ny)
            even_rows = np.arange(self.Nx*self.Ny)*2
            bigBC20_even = k0_bool[:,np.newaxis]*(
                np.sqrt(lambda_k_long[:,np.newaxis]) * H**2 * np.vstack([BCs[1,:]]*self.Nx*self.Ny) + np.vstack([H*BCs[0,:] - BCs[1,:]]*self.Nx*self.Ny)
                )
            bigBC20[even_rows] = bigBC20[even_rows] + bigBC20_even

            bigBC2n = np.vstack([BCs[1,:], H*BCs[2,:]]*self.Nx*self.Ny)
            bigBC2n_even = kn_bool[:,np.newaxis]*(np.sqrt(alpha_k_long[:,np.newaxis])* H**2 * np.vstack([BCs[1,:]]*self.Nx*self.Ny) + np.vstack([H*BCs[0,:] - BCs[1,:]]*self.Nx*self.Ny))
            bigBC2n[even_rows] = bigBC2n[even_rows] + bigBC2n_even

            C0_list = bigBC20[:,0:self.Nz].reshape(self.Nx*self.Ny,2,self.Nz)
            self.block_C0 = g_block_diag(C0_list, format='csc')
            Cn_list = bigBC2n[:,0:self.Nz].reshape(self.Nx*self.Ny,2,self.Nz)
            self.block_Cn = g_block_diag(Cn_list, format='csc')

            self.big_M1_solve0 = self.bigAinv0.solve(bigB0.toarray())
            self.big_M1_solven = self.bigAinvn.solve(bigBn.toarray())
            self.bigM10 = self.block_C0 @ self.big_M1_solve0 - bigBC20[:,self.Nz:(self.Nz+2)]
            self.bigM1n = self.block_Cn @ self.big_M1_solven - bigBC2n[:,self.Nz:(self.Nz+2)]
            print(f'time: {time.time() - start}')

        self.get_mfs_pts(shape_params, Nb_conc, Ns_conc_ratio, Ns_wind_int_ratio, Ns_conc_int_ratio, rs_conc, rs_conc_int, Nb_wind, Ns_wind_ratio, rs_wind, rs_wind_int, obstacle) # just sets the arrays as instance variables
        self.get_eval_pts(shape_params, Nb_conc_eval, obstacle)

        self.grid_pts = np.stack([self.X.ravel(), self.Y.ravel(), self.Z.ravel()], axis=1)
        if not obstacle:
            self.surface_points = np.array([0])
            self.surface_points_wind = np.array([0])
            self.source_points = np.array([0])
            self.source_points_wind = np.array([0]) # for logging purposes
            self.source_points_int = np.array([0])
            self.source_points_wind_int = np.array([0])

        if obstacle:
            self.interior_mask = is_interior_vec(self.grid_pts, shape_params)
        else:
            self.interior_mask=None
        
        self.Ux,self.Uy,self.Uz,self.alpha_wind = get_wind_field(self.xx,self.yy,self.zz,self.grid_pts,self.interior_mask,uinf,shape_params,
                                                    self.surface_points_wind, self.source_points_wind, self.source_points_int_wind, z0, z_msr, obstacle,
                                                    interpolate_wind_from_data, wind_data_points, wind_data_values)
        self.Umax = np.max(norm(np.stack([self.Ux,self.Uy,self.Uz],axis=3),axis=3))
        print(f'CFL condition (dt*umax/dx): {self.dt*self.Umax/dx}')

        # # plot surface/source points in 3d
        # fig = plt.figure()
        # ax = fig.add_subplot(projection='3d')
        # ax.set_aspect('equal')
        # ax.scatter(self.surface_points[:,0].get(),self.surface_points[:,1].get(),self.surface_points[:,2].get(),s = 80)
        # ax.scatter(self.source_points[:,0].get(),self.source_points[:,1].get(),self.source_points[:,2].get(),s = 80)
        # plt.show()

        # # plot arrows (in x-z axis)
        # y_idx = dim[0]//2
        # Ux_slice = self.Ux[y_idx,:,:]
        # Uz_slice = self.Uz[y_idx,:,:]
        # X_slice = self.X[y_idx,:,:]
        # Z_slice = self.Z[y_idx,:,:]
        # plt.quiver(X_slice.get(), Z_slice.get() , Ux_slice.get(), Uz_slice.get())
        # plt.show()

        # # plot arrows (in x-y axis)
        # z_idx = np.argmin(np.abs(self.zz-shape_params[2]))
        # Ux_slice = self.Ux[:,z_idx,:]
        # Uy_slice = self.Uy[:,z_idx,:]
        # X_slice = self.X[:,z_idx,:]
        # Y_slice = self.Y[:,z_idx,:]

        # Unorms = np.linalg.norm(np.stack([Ux_slice, Uy_slice],axis=2), axis=2)
        # plt.pcolor(X_slice.get(), Y_slice.get(), Unorms.get())
        # plt.plot(np.array([shape_params[0]-8, shape_params[0]+8]).get(),np.array([shape_params[1],shape_params[1]]).get(),color='green',lw=4)
        # plt.colorbar(location='bottom', orientation='horizontal')
        # plt.gca().set_aspect('equal')
        # plt.title('wind magnitude')
        # plt.show()

        # plt.quiver(X_slice.get(), Y_slice.get() , Ux_slice.get(), Uy_slice.get())
        # plt.xlim([shape_params[0]-8*shape_params[3], shape_params[0]+8*shape_params[3]])
        # plt.ylim([shape_params[1]-4*shape_params[3], shape_params[1]+4*shape_params[3]])
        # plt.gca().set_aspect('equal')
        # plt.title('Simulated windfield (u_inf = 6)')
        # plt.show()

        # # plot windspeed (x direction) versus height:
        # U_slice = Ux_slice[:,0]
        # plt.plot(self.zz.get(), U_slice.get())
        # plt.xlabel('height')
        # plt.ylabel('windspeed')
        # plt.show()
        # print('got wind fields')

        # if obstacle and D==0:
        #     self.interior_mask = is_interior_vec(self.grid_pts, shape_params)
        #     self.Ux,self.Uy,self.Uz = get_potential_flow_sphere(self.grid_pts, shape_params, uinf, self.interior_mask)
        #     print(f'min Ux: {np.min(self.Ux)}')
        #     print(f'at point x = {self.grid_pts[np.argmin(self.Ux)]}')
        #     self.Ux = np.reshape(self.Ux, dim)
        #     self.Uy = np.reshape(self.Uy, dim)
        #     self.Uz = np.reshape(self.Uz, dim)

        self.use_int = use_int
        
        if obstacle:
            G_mat = get_G_conc_mat(self.grid_pts, self.source_points, self.alphasq) # use this for computing Ch on domain
            self.G_mat = sparsify_matrix(G_mat, threshold)
            if not self.G_mat.sum():
                print(f'WARNING: G_mat used for Ch is zero.')

            # fig = plt.figure()
            # ax = fig.add_subplot(projection='3d')
            # ax.scatter(self.surface_points[:,0].get(),self.surface_points[:,1].get(),self.surface_points[:,2].get(), color='blue')
            # ax.scatter(self.source_points_int[:,0].get(),self.source_points_int[:,1].get(),self.source_points_int[:,2].get(), color='red')
            # plt.show()

            self.M = precompute_mfs_matrices(self.source_points, self.surface_points, self.alphasq, shape_params)
            self.M_eval = precompute_mfs_matrices(self.source_points, self.eval_pts, self.alphasq, shape_params)
            print(f'sqrt(alphasq): {np.sqrt(self.alphasq)}')
            self.MtMinvMt = np.linalg.pinv(self.M.transpose() @ self.M) @ self.M.transpose()
            print('factored MFS mats')

        if obstacle:
            print(f'factoring MFS matrices...')
            start = time.time()

            self.normals_conc = get_normal_arr(self.surface_points,shape_params)
            self.nnv = get_27_nearest_vec(self.surface_points,self.grid_pts,self.interior_mask,self.Nx,self.Nz,interp_nn)
            self.nnv_coord = np.zeros(np.shape(self.nnv))
            self.nnv_coord[:,:,0] = self.xx[self.nnv[:,:,2]]
            self.nnv_coord[:,:,1] = self.yy[self.nnv[:,:,0]]
            self.nnv_coord[:,:,2] = self.zz[self.nnv[:,:,1]]

            self.normals_conc_eval = get_normal_arr(self.eval_pts,shape_params)
            self.nnv_eval = get_27_nearest_vec(self.eval_pts,self.grid_pts,self.interior_mask,self.Nx,self.Nz,interp_nn)
            self.nnv_coord_eval = np.zeros(np.shape(self.nnv_eval))
            self.nnv_coord_eval[:,:,0] = self.xx[self.nnv_eval[:,:,2]]
            self.nnv_coord_eval[:,:,1] = self.yy[self.nnv_eval[:,:,0]]
            self.nnv_coord_eval[:,:,2] = self.zz[self.nnv_eval[:,:,1]]
            print('got interp_nn-vectors')

            self.dGdx,self.dGdy,self.dGdz = gradG_conc(self.grid_pts,self.source_points,np.sqrt(self.alphasq))
            self.dGdx = self.dGdx * (~self.interior_mask)[:,np.newaxis]
            self.dGdy = self.dGdy * (~self.interior_mask)[:,np.newaxis]
            self.dGdz = self.dGdz * (~self.interior_mask)[:,np.newaxis]
            self.dGdx = sparsify_matrix(self.dGdx, threshold)
            self.dGdy = sparsify_matrix(self.dGdy, threshold)
            self.dGdz = sparsify_matrix(self.dGdz, threshold)
            

            self.dGdx_int = 0; self.dGdy_int = 0; self.dGdz_int = 0

            # now, set up for interior solution.
            if use_int == 'axisymmetric':
                if interior_extension_function[0]==1:
                    ## Gaussian FSs
                    sigma1 = interior_extension_function[1]
                    sigma2 = interior_extension_function[2]
                    def pdf(x,sigma):
                        R = norm(x,axis=-1)
                        return (1/(2*pi*sigma**2))**(3/2) * np.exp(-R**2 / (2*sigma**2))
                    def k1(x): # gaussian
                        return pdf(x,sigma1)
                    def k2(x): # gaussian
                        return pdf(x,sigma2)
                    def gradk1(x):
                        # x[i,j,k,d] = P[0,i,d] - Q[j,k,d]
                        val1 = pdf(x,sigma1)
                        return np.stack([val1*(-x[:,:,:,0]/(sigma1**2)),
                                        val1*(-x[:,:,:,1]/(sigma1**2)),
                                        val1*(-x[:,:,:,2]/(sigma1**2))],
                                        axis=3)
                    def gradk2(x):
                        # x[i,j,k,d] = P[0,i,d] - Q[j,k,d]
                        val1 = pdf(x,sigma2)
                        return np.stack([val1*(-x[:,:,:,0]/(sigma2**2)),
                                        val1*(-x[:,:,:,1]/(sigma2**2)),
                                        val1*(-x[:,:,:,2]/(sigma2**2))],
                                        axis=3)
                    def gradk1_mats(x,xj): # gaussian
                        diffs = x[:,np.newaxis,:] - xj[np.newaxis,:,:]
                        val1 = pdf(diffs,sigma1)
                        dk1dx = val1*(-1*diffs[:,:,0]/(sigma1**2))
                        dk1dy = val1*(-1*diffs[:,:,1]/(sigma1**2))
                        dk1dz = val1*(-1*diffs[:,:,2]/(sigma1**2))
                        return dk1dx, dk1dy, dk1dz
                    def gradk2_mats(x,xj): # gaussian
                        diffs = x[:,np.newaxis,:] - xj[np.newaxis,:,:]
                        val1 = pdf(diffs,sigma2)
                        dk2dx = val1*(-1*diffs[:,:,0]/(sigma2**2))
                        dk2dy = val1*(-1*diffs[:,:,1]/(sigma2**2))
                        dk2dz = val1*(-1*diffs[:,:,2]/(sigma2**2))
                        return dk2dx, dk2dy, dk2dz
                    
                if shape_params[-1]==0:
                    N_integer = Nb_conc_int
                    M_integer = N_integer
                if shape_params[-1]==1:
                    N_integer = Nb_conc_int
                    M_integer = int(np.round(N_integer*2*pi*shape_params[3]/(shape_params[2] + pi*shape_params[3]/2)))
                self.M_integer = M_integer
                self.N_integer = N_integer
                self.surface_points_int,self.source_points_int = get_axisymmetric_mfs_points(M_integer,N_integer,rs_ratio,shape_params,rotate_Qmn=0)
                self.dGdx_int,self.dGdy_int,self.dGdz_int = gradG_conc_int(self.grid_pts,self.source_points_int,sigma)
                self.dGdx_int = self.dGdx_int * (self.interior_mask)[:,np.newaxis]
                self.dGdy_int = self.dGdy_int * (self.interior_mask)[:,np.newaxis]
                self.dGdz_int = self.dGdz_int * (self.interior_mask)[:,np.newaxis]
                self.dGdx_int = sparsify_matrix(self.dGdx_int, threshold)
                self.dGdy_int = sparsify_matrix(self.dGdy_int, threshold)
                self.dGdz_int = sparsify_matrix(self.dGdz_int, threshold)
                normals_int = get_normal_arr(self.surface_points_int,shape_params)
                self.G_mat_surface = get_G_conc_mat(self.surface_points_int, self.source_points, self.alphasq) # use this for computing Ch on the surface, which is needed for interior solve.
                self.dGdn_mat_surface = get_dGdn_conc_mat(self.surface_points_int, self.source_points, self.alphasq, normals_int) # use this for computing dCh/dn on the surface, which is needed for interior solve.
                self.ABCDtrans_pinv = prefactor_block_ABCDtrans(M_integer,N_integer,self.surface_points_int,self.source_points_int,k1,k2,gradk1,gradk2,shape_params)
                c_idxs = np.zeros((M_integer,N_integer),dtype=int)
                d_idxs = np.zeros((M_integer,N_integer),dtype=int)
                for i in range(M_integer):
                    c_idxs[i] = np.arange((2*i)*N_integer,(2*i+1)*N_integer)
                    d_idxs[i] = np.arange((2*i+1)*N_integer,(2*i+2)*N_integer)
                self.c_idxs = c_idxs.ravel()
                self.d_idxs = d_idxs.ravel()
                self.k1mat = k1(self.grid_pts[:,np.newaxis,:] - self.source_points_int[np.newaxis,:,:]) # for the interior points
                self.k2mat = k2(self.grid_pts[:,np.newaxis,:] - self.source_points_int[np.newaxis,:,:]) # for the interior points
                self.dk1dx, self.dk1dy, self.dk1dz = gradk1_mats(self.grid_pts,self.source_points_int) # used for calculating the derivative on the interior, during particular solve.
                self.dk2dx, self.dk2dy, self.dk2dz = gradk2_mats(self.grid_pts,self.source_points_int)

            elif use_int == 'nonsymmetric':
                G_mat_int = get_G_int_mat(self.grid_pts, self.source_points_int, sigma, interior_extension_function, use_deriv_for_int=False) # use this for computing Ch_int on the interior. this one isn't used for MFS, so use_deriv is false.
                self.G_mat_int = sparsify_matrix(G_mat_int, threshold)
                self.M_int = get_G_int_mat(self.surface_points,self.source_points_int,sigma, interior_extension_function, use_deriv_for_int)
                self.MinttMintinvMintt = np.linalg.pinv(self.M_int.transpose() @ self.M_int) @ self.M_int.transpose()

            elif not use_int:
                self.G_mat_int = 0
                self.MinttMintinvMintt = 0

            if use_deriv_for_int:
                self.dGdx_mat_surface, self.dGdy_mat_surface, self.dGdz_mat_surface = gradG_conc(self.surface_points,self.source_points,np.sqrt(self.alphasq)) # these are needed for y_int
            else:
                self.dGdx_mat_surface = 0
                self.dGdy_mat_surface = 0
                self.dGdz_mat_surface = 0
            print('got gradG mats')

            # prefactor mats for tri-quadratic interpolation
            print('getting AtA_invAt...')
            if surface_interp_type == 'quadratic':
                big_A = np.zeros((interp_nn*len(self.surface_points), 27*len(self.surface_points)))
                Xs = self.nnv_coord - self.surface_points[:,np.newaxis,:] # Xs[i,j,k] = (nnv[i,j] - surface_points[i])[k]
                Y = np.zeros((len(self.surface_points), interp_nn, 27)) # Y[i,j,k] = (nnv_coord[i,j]-surface_point[i])[0]**(k%3) * (nnv_coord[i,j]-surface_point[i])[0]**((k//3)%3) * (nnv_coord[i,j]-surface_point[i])[0]**(k//9)
                for k in np.arange(27):
                    Y[:,:,k] = Xs[:,:,0]**(k%3) * Xs[:,:,1]**((k//3)%3) * Xs[:,:,2]**(k//9)
                
                row_idxs = np.repeat(np.arange(len(self.surface_points))*interp_nn, 27)
                col_idxs = np.arange(27*len(self.surface_points))
                for j in np.arange(interp_nn):
                    big_A[row_idxs + j, col_idxs] = Y[:,j,:].reshape((-1))

                ### these 3 lines are the slow ones
                AtA_inv = np.linalg.pinv(big_A.transpose() @ big_A)
                A_t = big_A.transpose()
                self.AtA_invAt = AtA_inv @ A_t

                # do the same thing for the eval points, if they're different.
                if len(self.surface_points) != len(self.eval_pts):
                    big_A = np.zeros((interp_nn*len(self.eval_pts), 27*len(self.eval_pts)))
                    Xs = self.nnv_coord_eval - self.eval_pts[:,np.newaxis,:] # Xs[i,j,k] = (nnv[i,j] - eval_pts[i])[k]
                    Y = np.zeros((len(self.eval_pts), interp_nn, 27)) # Y[i,j,k] = (nnv_coord[i,j]-eval_pts[i])[0]**(k%3) * (nnv_coord[i,j]-eval_pts[i])[0]**((k//3)%3) * (nnv_coord[i,j]-eval_pts[i])[0]**(k//9)
                    for k in np.arange(27):
                        Y[:,:,k] = Xs[:,:,0]**(k%3) * Xs[:,:,1]**((k//3)%3) * Xs[:,:,2]**(k//9)
                    row_idxs = np.repeat(np.arange(len(self.eval_pts))*interp_nn, 27)
                    col_idxs = np.arange(27*len(self.eval_pts))
                    for j in np.arange(interp_nn):
                        big_A[row_idxs + j, col_idxs] = Y[:,j,:].reshape((-1))

                    ### these 3 lines are the slow ones
                    AtA_inv = np.linalg.pinv(big_A.transpose() @ big_A)
                    A_t = big_A.transpose()
                    self.AtA_invAt_eval = AtA_inv @ A_t
                else:
                    self.AtA_invAt_eval = self.AtA_invAt
            elif surface_interp_type == 'linear':
                big_A = np.zeros((interp_nn*len(self.surface_points), 8*len(self.surface_points)))
                Xs = self.nnv_coord - self.surface_points[:,np.newaxis,:] # Xs[i,j,k] = (nnv[i,j] - surface_points[i])[k]
                Y = np.zeros((len(self.surface_points), interp_nn, 8)) # Y[i,j,k] = (nnv_coord[i,j]-surface_point[i])[0]**(k%2) * (nnv_coord[i,j]-surface_point[i])[0]**((k//2)%2) * (nnv_coord[i,j]-surface_point[i])[0]**(k//4)
                for k in np.arange(8):
                    Y[:,:,k] = Xs[:,:,0]**(k%2) * Xs[:,:,1]**((k//2)%2) * Xs[:,:,2]**(k//4)
                row_idxs = np.repeat(np.arange(len(self.surface_points))*interp_nn, 8)
                col_idxs = np.arange(8*len(self.surface_points))
                for j in np.arange(interp_nn):
                    big_A[row_idxs + j, col_idxs] = Y[:,j,:].reshape((-1))
                ### these 3 lines are the slow ones
                AtA_inv = np.linalg.pinv(big_A.transpose() @ big_A)
                A_t = big_A.transpose()
                self.AtA_invAt = AtA_inv @ A_t
                if len(self.surface_points) != len(self.eval_pts):
                    big_A = np.zeros((interp_nn*len(self.eval_pts), 8*len(self.eval_pts)))
                    Xs = self.nnv_coord_eval - self.eval_pts[:,np.newaxis,:] # Xs[i,j,k] = (nnv[i,j] - eval_pts[i])[k]
                    Y = np.zeros((len(self.eval_pts), interp_nn, 8)) # Y[i,j,k] = (nnv_coord[i,j]-surface_point[i])[0]**(k%2) * (nnv_coord[i,j]-surface_point[i])[0]**((k//2)%2) * (nnv_coord[i,j]-surface_point[i])[0]**(k//4)
                    for k in np.arange(8):
                        Y[:,:,k] = Xs[:,:,0]**(k%2) * Xs[:,:,1]**((k//2)%2) * Xs[:,:,2]**(k//4)
                    row_idxs = np.repeat(np.arange(len(self.eval_pts))*interp_nn, 8)
                    col_idxs = np.arange(8*len(self.eval_pts))
                    for j in np.arange(interp_nn):
                        big_A[row_idxs + j, col_idxs] = Y[:,j,:].reshape((-1))
                    ### these 3 lines are the slow ones
                    AtA_inv = np.linalg.pinv(big_A.transpose() @ big_A)
                    A_t = big_A.transpose()
                    self.AtA_invAt_eval = AtA_inv @ A_t
                else:
                    self.AtA_invAt_eval = self.AtA_invAt
            
            print(f'factored triquad mats. shape AtA_invAt, AtA_invAt_eval: {np.shape(self.AtA_invAt)}, {np.shape(self.AtA_invAt_eval)}')

            print(f'time: {time.time() - start}')
        else:
            self.dGdx,self.dGdy,self.dGdz,self.dGdx_int,self.dGdy_int,self.dGdz_int = np.zeros(6)

        self.sigma = sigma
        self.rs_conc = rs_conc
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        self.shape_params = shape_params
        self.obstacle = obstacle
        self.gamma = gamma
        self.c = c
        self.D = D
        self.dx = dx
        self.stop_time = stop_time
        self.nsteps_per_second = nsteps_per_second
        self.n_copies = n_copies
        self.uinf = uinf
        self.rs_wind = rs_wind
        self.rs_wind_int = rs_wind_int
        self.Nb_wind = Nb_wind
        self.rs_conc_int = rs_conc_int
        self.Nb_conc = Nb_conc
        self.gpu = gpu
        self.wind_only = wind_only
        self.boundary_threshold = boundary_threshold
        self.timestepper = timestepper
        self.use_deriv_for_int = use_deriv_for_int
        self.interpolate_wind_from_data = interpolate_wind_from_data
        
        # print(f'np.sqrt(alphasq): {np.sqrt(self.alphasq)}')

    def run(self, source_location, source_spread, source_type, plotting=False):
        # set plotting = k, will cause the plot to be saved every k steps. Alsways saves the last step.
        self.sim_date = datetime.now().strftime("%Y-%m-%d--%H_%M_%S")
        print(f'sim timestamp: {self.sim_date}')
        if plotting:
            n_plots = np.sum(np.bitwise_or((np.arange(self.nsteps) % plotting) == 0, np.arange(self.nsteps) == self.nsteps-1))
            n_plots = int(n_plots)
            C_plots = np.zeros((self.Ny, self.Nz, self.Nx, n_plots))
            Cp_plots = np.zeros((self.Ny, self.Nz, self.Nx, n_plots))
            Ch_plots = np.zeros((self.Ny, self.Nz, self.Nx, n_plots))
            rhs_plots = np.zeros((self.Ny, self.Nz, self.Nx, n_plots))
            alphas = np.zeros((len(self.source_points), n_plots))
            timestep_vals = np.zeros(n_plots)
        print('starting sim ...')
        self.source_location = source_location
        self.source_type = source_type
        self.source_spread = source_spread
        if source_type == 'puff':
            self.C_initial = get_initial(self.X,self.Y,self.Z,self.Lx,self.Ly,source_location,source_spread,self.n_copies) # initial concentration field
            self.Sn = 0*self.C_initial
            self.S0 = self.Sn
        elif source_type == 'plume':
            self.S0 = get_initial(self.X,self.Y,self.Z,self.Lx,self.Ly,source_location,source_spread,self.n_copies) # this shouldn't be multiplied by anything
            self.Sn = self.S0
            self.C_initial = 0*self.Sn
        for n in np.arange(self.nsteps):

            if n and not (n % 100):
                self.evaluate = True
            else:
                self.evaluate = False
            if n == 0:
                self.C = self.C_initial
                Cp = self.C
                C_lag1 = self.C_initial
                Cp_lag1 = C_lag1
                Ux_lag1 = self.Ux
                Uy_lag1 = self.Uy
                Uz_lag1 = self.Uz
                S_lag1 = self.S0
                if self.obstacle and self.D>0:
                    alpha = np.zeros(len(self.source_points))
                    alpha_lag1 = alpha
                    if self.use_int == 'nonsymmetric':
                        alpha_int_lag1 = np.zeros(len(self.source_points_int))
                    elif self.use_int == 'axisymmetric':
                        alpha_int_lag1 = np.zeros((len(self.source_points_int),2))
                    elif not self.use_int:
                        alpha_int_lag1 = None
                else:
                    alpha = 0
                    alpha_lag1 = 0
                    alpha_int_lag1 = 0
                    self.alpha_wind = 0
                    self.pts_per_area = 0
                Ch = 0*Cp
                self.rhs = 0*Cp

            if plotting:
                if n % plotting == 0:
                    C_plots[:,:,:,n//plotting] = self.C
                    Cp_plots[:,:,:,n//plotting] = Cp
                    Ch_plots[:,:,:,n//plotting] = Ch
                    timestep_vals[n//plotting] = n*self.dt
                    rhs_plots[:,:,:,n//plotting] = np.real(self.rhs)
                    alphas[:,n//plotting] = alpha
                if n == self.nsteps-1:
                    C_plots[:,:,:,-1] = self.C
                    Cp_plots[:,:,:,-1] = Cp
                    Ch_plots[:,:,:,-1] = Ch
                    timestep_vals[-1] = n*self.dt
                    rhs_plots[:,:,:,n//plotting] = np.real(self.rhs)
                    alphas[:,n//plotting] = alpha

            ## this block handles getting Cp ##
            if self.timestepper == 'SBDF':
                if n == 0:
                    Cp = self.get_first_step()
                    Cp = np.real(Cp)
                else:
                    # for n > 0
                    if self.obstacle:
                        # if we need to calculate Ch, take deriv of Cp and Ch separately
                        Cp = self.step_forward_2part(C_lag1,C_lag2,Cp_lag1,Cp_lag2,alpha_lag1,alpha_lag2,alpha_int_lag1,alpha_int_lag2,Ux_lag1,Uy_lag1,Uz_lag1,Ux_lag2,Uy_lag2,Uz_lag2,S_lag1,S_lag2)
                        # Cp = zero_interior(Cp, self.interior_mask)
                    else:
                        Cp = self.step_forward(C_lag1,C_lag2,Ux_lag1,Uy_lag1,Uz_lag1,Ux_lag2,Uy_lag2,Uz_lag2,S_lag1,S_lag2)
                    Cp = np.real(Cp)
            elif self.timestepper == 'RK3':
                Cp = self.step_forward_RK3(C_lag1, Cp_lag1, alpha_lag1, alpha_int_lag1, Ux_lag1, Uy_lag1, Uz_lag1, S_lag1)
                Cp = np.real(Cp)
                # print(f'min Cp: {np.min(Cp)}')

            # now get Ch, Ch_int
            if n==0:
                self.C = Cp
            else:
                if (self.obstacle) and (not self.wind_only):
                    alpha, Ch, leakages_new, leakages_Cp = self.get_Ch_method(Cp)
                elif self.wind_only:
                    alpha = np.zeros(len(self.source_points))
                    alpha_int = np.zeros(len(self.source_points_int))
                    Ch = 0*Cp
                    Ch_int = 0*Cp
                if self.use_int == 'nonsymmetric':
                    Ch_int,alpha_int = self.get_Ch_int_nonsymmetric_method(alpha) # not implementing this right now, see commented code in get_Ch method.
                elif self.use_int == 'axisymmetric':
                    Ch_int,alpha_int = self.get_Ch_int_axisymmetric_method(alpha)
                    if (norm(alpha_int[:,0])+norm(alpha_int[:,1]))>1e+05:
                        print(f'||c||, ||d||: {norm(alpha_int[:,0])}, {norm(alpha_int[:,1])}')
                elif not self.use_int:
                    Ch_int = 0
                    alpha_int = None
                # print(f'Cp, Ch, Ch_int: {np.min(Cp)}, {Ch}, {Ch_int}')
                self.C = Cp + Ch + Ch_int

            # plot the errors, according to Ch eval
            # if self.evaluate:
                # fig = plt.figure(figsize=(8,6))
                # ax = fig.add_subplot(111, projection='3d')
                # scatter = ax.scatter(self.eval_pts[:,0].get(), self.eval_pts[:,1].get(), self.eval_pts[:,2].get(), c = leakages_new.get(), cmap = 'viridis', s = 120, marker='o')
                # ax.set_xlabel('wind ---->')
                # ax.set_title(f'Ns = {len(self.source_points)}, Nb = {len(self.surface_points)}, Ne = {len(self.eval_pts)}, RMSE = {norm(leakages_new)/norm(leakages_Cp)}')
                # fig.colorbar(scatter, ax=ax, shrink=0.6, label = f'leakage')
                # plt.show()

            ## ################################### ##

            # check if concentration at the periodic boundaries is above (relative) threshold
            boundary_flag_x, boundary_flag_y = self.check_boundary_concentration()
            if boundary_flag_x:
                print('Error: concentration too high at periodic boundary x')
                sys.exit()
            elif boundary_flag_y:
                print('Error: concentration too high at periodic boundary y')
                sys.exit()

            if n == 0:
                C_lag2 = self.C_initial
                S_lag2 = self.S0
                C_lag1 = self.C
                S_lag1 = self.get_Sn(n)
                Ux_lag2 = self.Ux
                Uy_lag2 = self.Uy
                Uz_lag2 = self.Uz
                Ux_lag1,Uy_lag1,Uz_lag1 = self.get_Un(n)
                Cp_lag2 = C_lag2
                Cp_lag1 = C_lag1
                if self.obstacle:
                    alpha_lag2 = np.zeros(len(self.source_points))
                    alpha_lag1 = np.zeros(len(self.source_points))
                    alpha_int_lag2 = alpha_int_lag1
                    alpha_int_lag1 = alpha_int_lag1

            else:
                C_lag2 = C_lag1
                S_lag2 = S_lag1
                C_lag1 = self.C
                S_lag1 = self.get_Sn(n)
                Ux_lag2 = Ux_lag1
                Uy_lag2 = Uy_lag1
                Uz_lag2 = Uz_lag1
                Ux_lag1,Uy_lag1,Uz_lag1 = self.get_Un(n)
                Cp_lag2 = Cp_lag1
                Cp_lag1 = Cp
                if self.obstacle:
                    alpha_lag2 = alpha_lag1
                    alpha_lag1 = alpha
                    alpha_int_lag2 = alpha_int_lag1
                    alpha_int_lag1 = alpha_int
            # print(f'--------------------- end of step {n} of {self.nsteps} ---------------------')
        print('end of sim')
        print(f'sim date: {self.sim_date}')
        if plotting:
            
            if not os.path.isdir('./data/plots/'):
                os.mkdir('./data/plots/')
            if self.gpu:
                os.mkdir(f'./data/plots/{self.sim_date}/')
                np.save(f'./data/plots/{self.sim_date}/C_plots',C_plots.get())
                np.save(f'./data/plots/{self.sim_date}/Cp_plots',Cp_plots.get())
                np.save(f'./data/plots/{self.sim_date}/Ch_plots',Ch_plots.get())
                np.save(f'./data/plots/{self.sim_date}/rhs_plots',rhs_plots.get())
                np.save(f'./data/plots/{self.sim_date}/timestep_vals',timestep_vals.get())
                np.save(f'./data/plots/{self.sim_date}/xx',self.xx.get())
                np.save(f'./data/plots/{self.sim_date}/yy',self.yy.get())
                np.save(f'./data/plots/{self.sim_date}/zz',self.zz.get())
                np.save(f'./data/plots/{self.sim_date}/shape_params',self.shape_params.get())
                np.save(f'./data/plots/{self.sim_date}/obstacle',self.obstacle)
                np.save(f'./data/plots/{self.sim_date}/wind_only',self.wind_only)

                np.save(f'./data/plots/{self.sim_date}/ik',self.ik.get())
                np.save(f'./data/plots/{self.sim_date}/il',self.il.get())
                np.save(f'./data/plots/{self.sim_date}/Dcheb',self.Dcheb.get())
                np.save(f'./data/plots/{self.sim_date}/alphasq',self.alphasq)
                np.save(f'./data/plots/{self.sim_date}/source_points',self.source_points.get())
                np.save(f'./data/plots/{self.sim_date}/source_points_wind',self.source_points_wind.get())
                np.save(f'./data/plots/{self.sim_date}/alphas',alphas.get())
                if self.obstacle and not self.interpolate_wind_from_data:
                    np.save(f'./data/plots/{self.sim_date}/alpha_wind',self.alpha_wind.get())
                else:
                    np.save(f'./data/plots/{self.sim_date}/alpha_wind',self.alpha_wind)
                np.save(f'./data/plots/{self.sim_date}/pts_per_area',self.pts_per_area)
                np.save(f'./data/plots/{self.sim_date}/Umax',self.Umax)
            else:
                os.mkdir(f'./data/plots/{self.sim_date}/')
                np.save(f'./data/plots/{self.sim_date}/C_plots',C_plots)
                np.save(f'./data/plots/{self.sim_date}/Cp_plots',Cp_plots)
                np.save(f'./data/plots/{self.sim_date}/Ch_plots',Ch_plots)
                np.save(f'./data/plots/{self.sim_date}/rhs_plots',rhs_plots)
                np.save(f'./data/plots/{self.sim_date}/timestep_vals',timestep_vals)
                np.save(f'./data/plots/{self.sim_date}/xx',self.xx)
                np.save(f'./data/plots/{self.sim_date}/yy',self.yy)
                np.save(f'./data/plots/{self.sim_date}/zz',self.zz)
                np.save(f'./data/plots/{self.sim_date}/shape_params',self.shape_params)
                np.save(f'./data/plots/{self.sim_date}/obstacle',self.obstacle)
                np.save(f'./data/plots/{self.sim_date}/wind_only',self.wind_only)

                np.save(f'./data/plots/{self.sim_date}/ik',self.ik)
                np.save(f'./data/plots/{self.sim_date}/il',self.il)
                np.save(f'./data/plots/{self.sim_date}/Dcheb',self.Dcheb)
                np.save(f'./data/plots/{self.sim_date}/alphasq',self.alphasq)
                np.save(f'./data/plots/{self.sim_date}/source_points',self.source_points)
                np.save(f'./data/plots/{self.sim_date}/source_points_wind',self.source_points_wind)
                np.save(f'./data/plots/{self.sim_date}/alphas',alphas)
                np.save(f'./data/plots/{self.sim_date}/alpha_wind',self.alpha_wind)
                np.save(f'./data/plots/{self.sim_date}/pts_per_area',self.pts_per_area)
                np.save(f'./data/plots/{self.sim_date}/Umax',self.Umax)

    def get_first_step(self):
        if self.D>0:
            rhs = get_rhs_1step(self.C_initial,self.dt,self.D,self.Ux,self.Uy,self.Uz,self.Dcheb,self.ik,self.il) - self.S0/self.D
            self.rhs = rhs
            print(f'min rhs: {np.min(rhs)}')
            return self.solve_modified_helmholtz(rhs,
                                                self.lambda_k,
                                                self.bigAinv0,
                                                self.block_C0,
                                                self.bigM10)
        elif self.D==0:
            self.rhs = get_rhs_1step_pure_advection(self.C_initial,self.dt,self.Ux,self.Uy,self.Uz,self.Dcheb,self.ik,self.il)
            return self.rhs
    
    def step_forward(self,C_lag1,C_lag2,Ux_lag1,Uy_lag1,Uz_lag1,Ux_lag2,Uy_lag2,Uz_lag2,S_lag1,S_lag2):
        if self.D>0:
            rhs = get_rhs_2step(C_lag1,
                                C_lag2,
                                self.dt,
                                self.D,
                                Ux_lag1,
                                Uy_lag1,
                                Uz_lag1,
                                Ux_lag2,
                                Uy_lag2,
                                Uz_lag2,
                                self.gamma,
                                self.c,
                                self.Dcheb,
                                S_lag1,
                                S_lag2,
                                self.ik,
                                self.il,
                                self.ksq,
                                self.lsq)
            self.rhs = rhs
            return self.solve_modified_helmholtz(rhs,
                                                self.alpha_k,
                                                self.bigAinvn,
                                                self.block_Cn,
                                                self.bigM1n)

        elif self.D==0:
            self.rhs = get_rhs_2step_pure_advection(C_lag1,C_lag2,self.dt,Ux_lag1,Uy_lag1,Uz_lag1,self.Dcheb,self.ik,self.il)
            self.rhs = np.real(self.rhs)
            # print(np.max(self.rhs - C_lag1))
            # print(np.max(C_lag1 - C_lag2))
            return self.rhs
    
    def step_forward_2part(self,C_lag1,C_lag2,Cp_lag1,Cp_lag2,alpha_lag1,alpha_lag2,alpha_int_lag1,alpha_int_lag2,Ux_lag1,Uy_lag1,Uz_lag1,Ux_lag2,Uy_lag2,Uz_lag2,S_lag1,S_lag2):
        # this one is called when doing SBDF timestepping
        if self.D>0:
            rhs = get_rhs_2step_2part(C_lag1,C_lag2,Cp_lag1,Cp_lag2,alpha_lag1,alpha_lag2,self.dGdx,self.dGdy,self.dGdz,self.dGdx_int,self.dGdy_int,self.dGdz_int,alpha_int_lag1,alpha_int_lag2,
                            self.dt,self.D,Ux_lag1,Uy_lag1,Uz_lag1,Ux_lag2,Uy_lag2,Uz_lag2,self.gamma,self.c,self.Dcheb,S_lag1,S_lag2,self.ik,self.il,self.ksq,self.lsq,self.use_int)
            self.rhs = rhs
            return self.solve_modified_helmholtz(rhs,
                                                self.alpha_k,
                                                self.bigAinvn,
                                                self.block_Cn,
                                                self.bigM1n)
                
        elif self.D==0:
            # self.rhs = get_rhs_2step_2part_pure_advection(C_lag1,Cp_lag1,Cp_lag2,alpha_int_lag1,alpha_int_lag2,
            #                                         self.dGdx_int,self.dGdy_int,self.dGdz_int,
            #                                         self.dt,Ux_lag1,Uy_lag1,Uz_lag1,self.Dcheb,self.ik,self.il,use_int)
            self.rhs = get_rhs_2step_2part_pure_advection(C_lag1,C_lag2,Cp_lag1,Cp_lag2,alpha_int_lag1,alpha_int_lag2,
                                                          self.dGdx_int,self.dGdy_int,self.dGdz_int,self.dt,
                                                          Ux_lag1,Uy_lag1,Uz_lag1,
                                                          self.Dcheb,self.ik,self.il,self.use_int)
            return self.rhs

    def step_forward_RK3(self,C,Cp,alpha,alpha_int,Ux,Uy,Uz,S):
        # https://academicweb.nd.edu/~yzhang10/ETD-DG1-JSC2025.pdf (page 26)
        grad_dot_UC = get_grad_dot_UC(Cp,alpha,self.dGdx,self.dGdy,self.dGdz,Ux,Uy,Uz,self.ik,self.il,self.Dcheb,self.interior_mask,self.obstacle)
        if self.use_int == 'nonsymmetric':
            grad_dot_UCh_int = get_grad_dot_UCh_int_nonsymmetric(Ux,Uy,Uz,self.dGdx_int,self.dGdy_int,self.dGdz_int,alpha_int,self.interior_mask,self.shape)
            grad_dot_UC = grad_dot_UC + grad_dot_UCh_int
        elif self.use_int == 'axisymmetric':
            grad_dot_UCh_int = get_grad_dot_UCh_int_axisymmetric(Ux,Uy,Uz,self.dk1dx,self.dk2dx,self.dk1dy,self.dk2dy,self.dk1dz,self.dk2dz,alpha_int,self.interior_mask,self.shape)
            grad_dot_UC = grad_dot_UC + grad_dot_UCh_int
        rhs_a = get_rhs_a(C,grad_dot_UC,self.D,self.dt,Ux,Uy,Uz,self.Dcheb,self.ik,self.il,S)
        # print(f'||rhs_a||: {np.min(rhs_a)}')
        an = self.solve_modified_helmholtz(rhs_a,
                                            self.alpha_k,
                                            self.bigAinvn,
                                            self.block_Cn,
                                            self.bigM1n)
        # print(f'||an||: {np.min(an)}')
        rhs_b = get_rhs_b(C,an,grad_dot_UC,self.D,self.dt,Ux,Uy,Uz,self.Dcheb,self.ik,self.il,self.ksq,self.lsq,S)
        # print(f'||rhs_b||: {np.min(rhs_b)}')
        bn = self.solve_modified_helmholtz(rhs_b,
                                            self.alpha_k,
                                            self.bigAinvn,
                                            self.block_Cn,
                                            self.bigM1n)
        # print(f'||bn||: {np.min(bn)}')
        rhs_c = get_rhs_c(C,an,bn,grad_dot_UC,self.D,self.dt,Ux,Uy,Uz,self.Dcheb,self.ik,self.il,self.ksq,self.lsq,S)
        # print(f'||rhs_c||: {np.min(rhs_c)}')
        cn = self.solve_modified_helmholtz(rhs_c,
                                            self.alpha_k,
                                            self.bigAinvn,
                                            self.block_Cn,
                                            self.bigM1n)
        # print(f'||cn||: {np.min(cn)}')                                
        rhs = get_rhs_rk3(C,an,bn,cn,grad_dot_UC,self.D,self.dt,Ux,Uy,Uz,self.Dcheb,self.ik,self.il,self.ksq,self.lsq,S)
        # print(f'||rhs||: {np.min(an)}')
        return self.solve_modified_helmholtz(rhs,
                                            self.alpha_k,
                                            self.bigAinvn,
                                            self.block_Cn,
                                            self.bigM1n)
    
    def solve_modified_helmholtz(self,rhs,lambda_k,Ainv,block_C,bigM1):
        return InvYukawa(rhs,
                         lambda_k,
                         self.SIMat_arr,
                         self.Lz,
                         self.Nz,
                         self.Nx,
                         self.Ny,
                         Ainv,
                         block_C,
                         bigM1,
                         self.y_ids,
                         self.x_idxs,
                         self.y_idxs)
    
    def get_Sn(self,n):
        # should return source term for the n+1 step
        return self.Sn
    
    def get_Un(self,n):
        # should return wind term for the n+1 step
        return self.Ux, self.Uy, self.Uz
    
    def get_Ch_method(self,C):
        return get_Ch(
        C,
        self.surface_points,
        self.ik,self.il,self.Dcheb,
        self.nnv,self.AtA_invAt,
        self.shape_params,self.normals_conc,
        self.MtMinvMt,
        self.interior_mask,
        self.G_mat,
        evaluate=self.evaluate, M=self.M, M_eval=self.M_eval, eval_pts=self.eval_pts, nnv_eval=self.nnv_eval, AtA_invAt_eval=self.AtA_invAt_eval,
        )
    
    def get_C_int_method(self,C):
        if len(self.source_points_int) > 0:
            print('calling get_C_int...')
            return get_C_int(
            C,
            self.nnv,self.AtA_invAt,
            self.MinttMintinvMintt,
            self.interior_mask,
            self.G_mat_int
            )
        else:
            return 0,0*C

    def get_Ch_int_axisymmetric_method(self, alpha):
        return get_Ch_int_axisymmetric(alpha,
                            self.G_mat_surface, self.dGdn_mat_surface,
                            self.ABCDtrans_pinv, self.M_integer, self.N_integer, self.c_idxs, self.d_idxs,
                            self.k1mat, self.k2mat, self.interior_mask,
                            self.shape)
    def get_mfs_pts(self, shape_params, Nb_conc, Ns_conc_ratio, Ns_wind_int_ratio, Ns_conc_int_ratio, rs_conc, rs_conc_int, Nb_wind, Ns_wind_ratio, rs_wind, rs_wind_int, obstacle):
        # rs_conc = shape_params[3] - 13/np.sqrt(self.alphasq)
        print(f'rs_conc: {rs_conc}')
        if obstacle:
            print('getting surface/source pts...')
            shape = shape_params[-1]
            sphere_number_list = np.load('./data/points/sphere_number_list.npy')
            # get concentration field points
            if shape==0:
                # sphere
                
                Ns_conc_argmin = np.argmin(np.abs(Nb_conc*Ns_conc_ratio - sphere_number_list))
                Ns_conc_int_argmin = np.argmin(np.abs(Nb_conc*Ns_conc_int_ratio - sphere_number_list))
                Ns_conc = int(sphere_number_list[Ns_conc_argmin])
                Ns_conc_int = int(sphere_number_list[Ns_conc_int_argmin])
                x0 = np.array([shape_params[0],shape_params[1],shape_params[2]])
                r = shape_params[3]
                self.surface_points = get_tdesign_points(Nb_conc)*r + x0
                self.source_points = get_tdesign_points(Ns_conc)*rs_conc + x0
                self.source_points_int = get_tdesign_points(Ns_conc_int)*rs_conc_int + x0

                Area = 4*pi*r**2
                self.pts_per_area = len(self.surface_points)/Area
                print(f'surface pts/Area: {self.pts_per_area}')
            elif shape==1:
                # silo
                x0 = np.array([shape_params[0],shape_params[1],shape_params[1]*0])
                h = shape_params[2]
                r = shape_params[3]
                Ns_conc = Ns_conc_ratio*Nb_conc*(.5+h/2/r)/(.5+h/2/rs_conc)
                Ns_conc_int = Ns_conc_int_ratio*Nb_conc*(.5+h/2/r)/(.5+h/2/rs_conc)
                Ns_conc_argmin = np.argmin(np.abs(Ns_conc - sphere_number_list))
                Ns_conc_int_argmin = np.argmin(np.abs(Ns_conc_int - sphere_number_list))
                Ns_conc = sphere_number_list[Ns_conc_argmin]
                Ns_conc_int = sphere_number_list[Ns_conc_int_argmin]
                
                Nb_dome = Nb_conc
                Nb_cyl = int(np.round(h*Nb_dome/2/r))
                Ns_dome = Ns_conc
                Ns_cyl = int(np.round(h*Ns_dome/2/rs_conc))
                Ns_dome_int = Ns_conc_int
                Ns_cyl_int = int(np.round(h*Ns_dome_int/2/rs_conc_int))
                self.surface_points = get_silo_pts(Nb_cyl,Nb_dome,h,r,x0)
                self.source_points = get_silo_pts(Ns_cyl,Ns_dome,h,rs_conc,x0)
                self.source_points_int = get_silo_pts(Ns_cyl_int,Ns_dome_int,h,rs_conc_int,x0)

                # print(f'Nb_dome/2pir^2, Nb_cyl/2pirh: {Nb_dome/2/(2*pi*r**2),Nb_cyl/(2*pi*r*h)}')
                # print(f'Ns_dome/2pir^2, Ns_cyl/2pirh: {Ns_dome/2/(2*pi*rs_conc**2),Ns_cyl/(2*pi*rs_conc*h)}')

                Area = 2*pi*r*(r+h)
                self.pts_per_area = len(self.surface_points)/Area
                print(f'surface pts/Area: {self.pts_per_area}')

                
                # get windfield points
            if shape==0:
                # sphere
                Ns_wind_argmin = np.argmin(np.abs(Nb_wind*Ns_wind_ratio - sphere_number_list))
                Ns_wind_int_argmin = np.argmin(np.abs(Nb_wind*Ns_wind_int_ratio - sphere_number_list))
                Ns_wind = int(sphere_number_list[Ns_wind_argmin])
                Ns_wind_int = int(sphere_number_list[Ns_wind_int_argmin])
                x0 = np.array([shape_params[0],shape_params[1],shape_params[2]])
                r = shape_params[3]
                self.surface_points_wind = get_tdesign_points(Nb_wind)*r + x0
                self.source_points_wind = get_tdesign_points(Ns_wind)*rs_wind + x0
                self.source_points_int_wind = get_tdesign_points(Ns_wind_int)*rs_wind_int + x0
            elif shape==1:
                # silo
                x0 = np.array([shape_params[0],shape_params[1],shape_params[1]*0])
                h = shape_params[2]
                r = shape_params[3]
                Ns_wind = Ns_wind_ratio*Nb_wind*(.5+h/2/r)/(.5+h/2/rs_wind)
                Ns_wind_int = Ns_wind_int_ratio*Nb_wind*(.5+h/2/r)/(.5+h/2/rs_wind)
                Ns_wind_argmin = np.argmin(np.abs(Ns_wind - sphere_number_list))
                Ns_wind_int_argmin = np.argmin(np.abs(Ns_wind_int - sphere_number_list))
                Ns_wind = sphere_number_list[Ns_wind_argmin]
                Ns_wind_int = sphere_number_list[Ns_wind_int_argmin]
                
                Nb_dome = Nb_wind
                Nb_cyl = int(np.round(h*Nb_dome/2/r))
                Ns_dome = Ns_wind
                Ns_cyl = int(np.round(h*Ns_dome/2/rs_wind))
                Ns_dome_int = Ns_wind_int
                Ns_cyl_int = int(np.round(h*Ns_wind_int/2/rs_wind_int))
                self.surface_points_wind = get_silo_pts(Nb_cyl,Nb_dome,h,r,x0)
                self.source_points_wind = get_silo_pts(Ns_cyl,Ns_dome,h,rs_wind,x0)
                self.source_points_int_wind = get_silo_pts(Ns_cyl_int,Ns_dome_int,h,rs_wind_int,x0)

            if Ns_conc_int_ratio == 0:
                self.source_points_int = np.array([])
            if Ns_wind_int_ratio == 0:
                self.source_points_int_wind = np.array([])
            print(f'total conc surface pts: {len(self.surface_points)}')
            print(f'total conc source pts: {len(self.source_points)}')
            print(f'total conc interior pts: {len(self.source_points_int)}')
            print(f'total wind surface pts: {len(self.surface_points_wind)}')
            print(f'total wind source pts: {len(self.source_points_wind)}')
            print(f'total wind interior pts: {len(self.source_points_int_wind)}')

            if len(self.source_points) > len(self.surface_points) or len(self.source_points_wind) > len(self.surface_points_wind):
                print(f'ERROR: Ns > Nb')
        else:
            self.surface_points = np.array([])
            self.source_points = np.array([])
            self.source_points_int = np.array([])
            self.surface_points_wind = np.array([])
            self.source_points_wind = np.array([])
            self.source_points_int_wind = np.array([])

    def get_eval_pts(self, shape_params, Nb_conc_eval, obstacle):
        # these are just surface points
        shape = shape_params[-1]
        if obstacle:
            if shape==0:
                # sphere
                x0 = np.array([shape_params[0],shape_params[1],shape_params[2]])
                r = shape_params[3]
                self.eval_pts = get_tdesign_points(Nb_conc_eval)*r + x0
            elif shape==1:
                # silo
                x0 = np.array([shape_params[0],shape_params[1],shape_params[1]*0])
                h = shape_params[2]
                r = shape_params[3]
                
                Nb_dome = Nb_conc_eval
                Nb_cyl = int(np.round(h*Nb_dome/2/r))
                self.eval_pts = get_silo_pts(Nb_cyl,Nb_dome,h,r,x0)
        else:
            self.eval_pts = np.array([])

    def check_boundary_concentration(self):
        maxc = np.max(self.C)
        slicex1 = self.C[:,:,0]
        slicex2 = self.C[:,:,-1]
        slicey1 = self.C[0,:,:]
        slicey2 = self.C[-1,:,:]
        boundary_flag_x = 0
        boundary_flag_y = 0

        if (np.max(slicex1)/maxc > self.boundary_threshold) or (np.max(slicex2)/maxc > self.boundary_threshold):
            boundary_flag_x = 1
            print(f'left wall: {maxc, np.max(slicex1)}')
            print(f'right wall: {maxc, np.max(slicex2)}')
        elif (np.max(slicey1)/maxc > self.boundary_threshold) or (np.max(slicey2)/maxc > self.boundary_threshold):
            boundary_flag_y = 1
            print(maxc, np.max(slicey1))
            print(maxc, np.max(slicey2))

        return boundary_flag_x, boundary_flag_y