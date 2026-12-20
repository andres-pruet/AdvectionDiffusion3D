"""Value and gradient of a field on the Fourier (x, y) x Chebyshev (z) grid at arbitrary points, with a type-2 NUFFT.

Grid (as in the code): F has shape (Ny, Nz, Nx); x = x0 + Lx/Nx*(0..Nx-1), y likewise (x0 = y0 = dx by default),
z = Lz/2*(cos(pi*k/(Nz-1)) + 1).  With z = Lz/2*(cos(theta) + 1) a Chebyshev series in z is a cosine series in theta,
so the field is a 3D Fourier series in (x, y, theta) and one NUFFT plan gives value, d/dx, d/dy, d/dz at all points.

Install:  pip install finufft      (CPU)
          pip install cufinufft    (GPU, with cupy; set gpu = True below)
          pip install icosphere    (demo only)
Demo:     python fourier_cheb_interp.py          -> icosphere error plot (PNG), or add --pyvista for an interactive view
          (--pyvista --screenshot saves icosphere_interp_error_pyvista.png instead of opening a window)
"""
gpu = False  # make sure this matches in the other files
if gpu:
    import cupy as np
    import cufinufft as nufft
    to_host = np.asnumpy
else:
    import numpy as np
    import finufft as nufft
    to_host = lambda a: a
    from matplotlib import pyplot as plt


class FourierChebInterp:
    def __init__(self, shape, Lx, Ly, Lz, x0=None, y0=None, eps=1e-6):
        self.Ny, self.Nz, self.Nx = shape
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.x0 = Lx / self.Nx if x0 is None else x0
        self.y0 = Ly / self.Ny if y0 is None else y0
        N = self.Nz - 1
        # Chebyshev-Gauss-Lobatto transform (values -> coefficients) and differentiation matrix in z
        k = np.arange(N + 1); cb = np.ones(N + 1); cb[0] = cb[-1] = 2
        self.Tinv = 2 / N * np.cos(np.pi * np.outer(k, k) / N) / np.outer(cb, cb)
        zc = np.cos(np.pi * k / N); s = cb * (-1.0) ** k
        D = np.outer(s, 1 / s) / (zc[:, None] - zc[None, :] + np.eye(N + 1))
        self.Dz = (D - np.diag(D.sum(1))) / (Lz / 2)
        # Fourier modes: odd counts, centred; an even grid's Nyquist mode is split between -N/2 and +N/2
        self.mx, self.my, self.mt = self.Nx + 1 - self.Nx % 2, self.Ny + 1 - self.Ny % 2, 2 * self.Nz - 1
        kx = np.arange(-(self.mx // 2), self.mx // 2 + 1) * 2 * np.pi / Lx
        ky = np.arange(-(self.my // 2), self.my // 2 + 1) * 2 * np.pi / Ly
        if self.Nx % 2 == 0: kx[0] = kx[-1] = 0          # spectral derivative of the Nyquist mode is zero
        if self.Ny % 2 == 0: ky[0] = ky[-1] = 0
        self.ikx, self.iky = 1j * kx[:, None, None], 1j * ky[None, :, None]
        self.plan = nufft.Plan(2, (self.mx, self.my, self.mt), n_trans=4, eps=eps, isign=1, dtype="complex128")

    def set_points(self, P):
        """P: (K, 3) points; can be called again to move the point cloud."""
        P = np.asarray(P, dtype=np.float64)
        self.plan.setpts(np.ascontiguousarray(2 * np.pi * (P[:, 0] - self.x0) / self.Lx),
                         np.ascontiguousarray(2 * np.pi * (P[:, 1] - self.y0) / self.Ly),
                         np.ascontiguousarray(np.arccos(np.clip(2 * P[:, 2] / self.Lz - 1, -1, 1))))

    def _split_nyquist(self, G, axis, n):
        if n % 2: return G
        G = np.moveaxis(G, axis, 0); G = np.concatenate([G[:1] / 2, G[1:], G[:1] / 2], 0)
        return np.moveaxis(G, 0, axis)

    def _modes(self, G):
        """(mx, my, mt) Fourier-cosine modes of a grid field G (Ny, Nz, Nx)."""
        Gh = np.fft.fftshift(np.fft.fft2(G, axes=(0, 2)), axes=(0, 2)) / (self.Nx * self.Ny)
        # print(f'shape Gh: {np.shape(Gh)}')
        Gh = self._split_nyquist(self._split_nyquist(Gh, 0, self.Ny), 2, self.Nx)
        # a = np.einsum("nk,ykx->ynx", self.Tinv, Gh)                               # Chebyshev coefficients
        a = self.Tinv@Gh
        c = np.concatenate([a[:, :0:-1, :] / 2, a[:, :1, :], a[:, 1:, :] / 2], axis=1)      # cos(n t) -> e^{+-i n t}
        return c.transpose(2, 0, 1)                                                 # (x, y, theta)

    def __call__(self, F):
        """Value (K,) and gradient (K, 3) of the grid field F (Ny, Nz, Nx) at the current points."""
        c = self._modes(F)
        cz = self._modes(np.einsum("ij,yjx->yix", self.Dz, F))
        # print(f'shape ikx: {np.shape(self.ikx)}')
        # print(f'shape c: {np.shape(c)}')
        out = np.real(self.plan.execute(np.ascontiguousarray(np.stack([c, self.ikx * c, self.iky * c, cz]))))
        return out[0], out[1:].T


if __name__ == "__main__":
    import sys, time
    import numpy as onp
    from icosphere import icosphere
    # grid as in main.py (dx = 0.3 -> 54 x 28 x 43); silo-sized sphere
    Lx, Ly, Lz, Nx, Ny, Nz = 16.0, 8.0, 8.0, 54, 28, 43
    x = Lx / Nx * onp.arange(1, Nx + 1); y = Ly / Ny * onp.arange(1, Ny + 1)
    z = Lz / 2 * (onp.cos(onp.pi * onp.arange(Nz) / (Nz - 1)) + 1)
    Y, Z, X = onp.meshgrid(y, z, x, indexing="ij")

    # Test field = smooth periodic background + a narrow Gaussian puff touching the top of the sphere:
    #
    #     f(x, y, z) = exp( sin(2 pi x / Lx) ) * cos(2 pi y / Ly) * exp( -(z - 4)^2 / 8 )
    #                + exp( -|r - c0|^2 / (2 s^2) ),          r = (x, y, z),  c0 = (8.8, 4.3, 5.9),  s = 0.45
    #
    # The first term is periodic in x and y (one wavelength across each box side) and smooth in z.
    # The second term is a puff of width s = 0.45 (about 1.5 grid spacings), centred just above the sphere's top
    # (the sphere has centre (8, 4, 4) and radius 2), so it is the hard part to resolve.
    # Its gradient, used to measure the error, is
    #
    #     df/dx =  (2 pi / Lx) cos(2 pi x / Lx) * exp(sin(2 pi x / Lx)) * cos(2 pi y / Ly) * exp(-(z - 4)^2 / 8)
    #     df/dy = -(2 pi / Ly) sin(2 pi y / Ly) * exp(sin(2 pi x / Lx)) * exp(-(z - 4)^2 / 8)
    #     df/dz = -((z - 4) / 4) * exp(sin(2 pi x / Lx)) * cos(2 pi y / Ly) * exp(-(z - 4)^2 / 8)
    #     plus, for the puff,  -(r - c0) / s^2 * exp(-|r - c0|^2 / (2 s^2))
    c0, s = onp.array([8.8, 4.3, 5.9]), 0.45
    def f(X, Y, Z):
        g = onp.exp(-((X - c0[0])**2 + (Y - c0[1])**2 + (Z - c0[2])**2) / (2 * s**2))
        return onp.exp(onp.sin(2 * onp.pi * X / Lx)) * onp.cos(2 * onp.pi * Y / Ly) * onp.exp(-(Z - 4)**2 / 8) + g
    def grad_f(P):
        X, Y, Z = P.T; e = onp.exp(onp.sin(2 * onp.pi * X / Lx)); cy = onp.cos(2 * onp.pi * Y / Ly); ez = onp.exp(-(Z - 4)**2 / 8)
        g = onp.exp(-((X - c0[0])**2 + (Y - c0[1])**2 + (Z - c0[2])**2) / (2 * s**2))
        return onp.stack([e * 2 * onp.pi / Lx * onp.cos(2 * onp.pi * X / Lx) * cy * ez,
                          -e * 2 * onp.pi / Ly * onp.sin(2 * onp.pi * Y / Ly) * ez,
                          -e * cy * ez * (Z - 4) / 4], 1) - (P - c0) / s**2 * g[:, None]

    Vt, Tri = icosphere(16)                                   # unit sphere, 10*nu^2 + 2 vertices
    Vt = onp.array([8.0, 4.0, 4.0]) + 2.0 * Vt                # silo-sized sphere at (8, 4, 4)
    interp = FourierChebInterp((Ny, Nz, Nx), Lx, Ly, Lz, eps=1e-9)
    interp.set_points(np.asarray(Vt))
    F = np.asarray(f(X, Y, Z))
    t0 = time.time(); val, grad = interp(F); dt = time.time() - t0

    targs = Vt
    true = f(*Vt.T)
    est = val
    val, grad = to_host(val), to_host(grad)
    e_val = onp.abs(val - f(*Vt.T)) / onp.abs(f(X, Y, Z)).max()
    e_grad = onp.linalg.norm(grad - grad_f(Vt), axis=1) / onp.linalg.norm(grad_f(Vt), axis=1).max()
    print(f"{len(Vt)} vertices in {dt*1e3:.1f} ms | value error: max {e_val.max():.1e}, rms {onp.sqrt((e_val**2).mean()):.1e} | "
          f"gradient error: max {e_grad.max():.1e}, rms {onp.sqrt((e_grad**2).mean()):.1e}  (relative to the field's max)")
    # grid values must come back exactly (Nyquist split): check on the grid nodes themselves
    interp.set_points(np.asarray(onp.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)))
    print(f"reproduces grid values to {onp.abs(to_host(interp(F)[0]) - f(X, Y, Z).ravel()).max():.1e}")

    if "--pyvista" in sys.argv:                 # interactive, colours interpolated between vertices
        import pyvista as pv
        mesh = pv.PolyData(Vt, onp.hstack([onp.full((len(Tri), 1), 3), Tri]).ravel())
        mesh.point_data["value error"], mesh.point_data["gradient error"], mesh.point_data["f"] = e_val, e_grad, val
        # field on a fine box around the sphere (interpolated), blanked inside the solid sphere, cut by three slices
        ctr, half, hs = onp.array([8.0, 4.0, 4.0]), 3.0, 0.05
        box = pv.ImageData(dimensions=(int(2 * half / hs) + 1,) * 3, spacing=(hs,) * 3, origin=tuple(ctr - half))
        interp.set_points(np.asarray(box.points)); fb = to_host(interp(F)[0])
        fb[onp.linalg.norm(box.points - ctr, axis=1) < 2.0] = onp.nan; box.point_data["f"] = fb
        lo, hi = min(onp.nanmin(fb), val.min()), max(onp.nanmax(fb), val.max())
        pl = pv.Plotter(shape=(1, 3), off_screen="--screenshot" in sys.argv, window_size=(1500, 520))
        for i, (name, err) in enumerate([("value error", e_val), ("gradient error", e_grad)]):
            pl.subplot(0, i)
            pl.add_mesh(mesh.copy(), scalars=name, cmap="magma", log_scale=True, clim=(err.max() * 1e-4, err.max()),
                        smooth_shading=True, scalar_bar_args=dict(n_labels=3, fmt="%.0e"))
            pl.add_text(f"{name} / max (max {err.max():.1e})", font_size=10)
        pl.subplot(0, 2)
        pl.add_mesh(box.slice_orthogonal(x=ctr[0], y=ctr[1], z=ctr[2]), scalars="f", cmap="turbo", clim=(lo, hi),
                    nan_opacity=0.0, lighting=False, scalar_bar_args=dict(n_labels=5, fmt="%.1f"))
        pl.add_mesh(mesh.copy(), scalars="f", cmap="turbo", clim=(lo, hi), smooth_shading=True, show_scalar_bar=False)
        pl.add_text("f: slices x=8, y=4, z=4 and sphere", font_size=10)
        if "--screenshot" in sys.argv: pl.screenshot("icosphere_interp_error_pyvista.png")
        else: pl.show()
    else:                                        # static PNG, each triangle coloured by the mean of its vertices
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm, Normalize
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        fig = plt.figure(figsize=(15, 4.8))
        def frame(ax, c=(8, 4, 4), r=2.0):
            ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=20, azim=-60)
            for setlim, ci in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), c): setlim(ci - r, ci + r)
            ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        for i, (err, name) in enumerate([(e_val, "value error"), (e_grad, "gradient error")]):
            ax = fig.add_subplot(1, 3, i + 1, projection="3d")
            norm = LogNorm(vmin=max(err.min(), err.max() * 1e-4), vmax=err.max())
            ax.add_collection3d(Poly3DCollection(Vt[Tri], facecolors=plt.cm.magma(norm(err[Tri].mean(1))), edgecolor="none"))
            frame(ax); ax.set_title(f"{name} / max (max {err.max():.1e})", fontsize=10)
            fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="magma"), ax=ax, shrink=0.7, pad=0.1)

        # third panel: three orthogonal slices through the sphere centre, coloured by the field interpolated onto them,
        # and the sphere coloured by the values interpolated at its vertices. The sphere is solid, so the slices are
        # left empty inside it, and the octant of the slices facing the camera is cut away so the sphere shows through. All quads and triangles go in one collection so matplotlib depth-sorts them together.
        ctr, half, hs = onp.array([8.0, 4.0, 4.0]), 3.0, 0.05
        elev, azim = 25, 35                                            # camera on the +x, +y side, where the puff is
        cam = onp.sign([onp.cos(onp.radians(azim)), onp.sin(onp.radians(azim)), onp.sin(onp.radians(elev))])
        u = onp.arange(-half, half + 1e-9, hs); U1, U2 = onp.meshgrid(u[:-1], u[:-1], indexing="ij")
        quads, centres = [], []
        for ax_n in range(3):                    # normal of the slice plane: x, y, z
            a, b = [d for d in range(3) if d != ax_n]
            corners = onp.zeros(U1.shape + (4, 3)); corners[..., ax_n] = ctr[ax_n]
            for k, (da, db) in enumerate(((0, 0), (hs, 0), (hs, hs), (0, hs))):
                corners[..., k, a] = ctr[a] + U1 + da; corners[..., k, b] = ctr[b] + U2 + db
            corners = corners.reshape(-1, 4, 3); cen = corners.mean(1)
            keep = (onp.linalg.norm(cen - ctr, axis=1) > 2.0) & (cen[:, 2] >= 0)   # outside the sphere, above the floor
            keep &= ~(((cen - ctr) * cam > -1e-9).all(1))                       # cut-away octant facing the camera
            quads.append(corners[keep]); centres.append(cen[keep])
        quads, centres = onp.concatenate(quads), onp.concatenate(centres)
        interp.set_points(np.asarray(centres)); slice_val = to_host(interp(F)[0])
        sphere_val = val[Tri].mean(1)
        vnorm = Normalize(vmin=min(slice_val.min(), sphere_val.min()), vmax=max(slice_val.max(), sphere_val.max()))
        ax = fig.add_subplot(1, 3, 3, projection="3d")
        polys = list(quads) + list(Vt[Tri])
        # light the sphere (Lambert shading from the camera side) so it reads as a solid; slices stay unshaded
        nrm = onp.cross(Vt[Tri[:, 1]] - Vt[Tri[:, 0]], Vt[Tri[:, 2]] - Vt[Tri[:, 0]]); nrm /= onp.linalg.norm(nrm, axis=1)[:, None]
        nrm *= onp.sign(((Vt[Tri].mean(1) - ctr) * nrm).sum(1))[:, None]           # outward normals
        light = cam * onp.array([0.5, 0.6, 0.62]); light /= onp.linalg.norm(light)
        shade = 0.55 + 0.45 * onp.clip(nrm @ light, 0, 1)
        sph_col = plt.cm.turbo(vnorm(sphere_val)); sph_col[:, :3] *= shade[:, None]
        colors = onp.concatenate([plt.cm.turbo(vnorm(slice_val)), sph_col])
        ax.add_collection3d(Poly3DCollection(polys, facecolors=colors, edgecolor="none"))
        frame(ax, ctr, half); ax.view_init(elev=elev, azim=azim); ax.set_title("field f, interpolated: slices x=8, y=4, z=4 and the sphere", fontsize=10)
        fig.colorbar(plt.cm.ScalarMappable(norm=vnorm, cmap="turbo"), ax=ax, shrink=0.7, pad=0.1)
        fig.tight_layout(); fig.savefig("icosphere_interp_error.png", dpi=130)
        print("saved icosphere_interp_error.png")
