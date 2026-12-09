"""
One-sided ("outside-only") interpolation of a gridded field and its gradient
onto scattered points on a surface.

Grid : uniform in x and y (optionally periodic), any monotone spacing in z
       (e.g. Chebyshev Gauss-Lobatto, ascending or descending).
Rule : only grid nodes flagged `outside` ever contribute.

Method
------
For every target point a local, weighted least-squares polynomial of total
degree p is fitted to the outside nodes in a (2r)^3 index-space box around the
target.  Inside nodes get weight exactly 0, so they have zero coefficient in
the result.  Value and gradient are read off the constant and linear
coefficients of the fit.

* Stencil selection and weighting are done in *index* space, so the Chebyshev
  clustering is handled automatically (index distance in z ~ distance in
  Chebyshev angle theta = arccos z, in which the grid is uniform).
* The polynomial itself is fitted in *physical* coordinates (scaled by the
  local spacing for conditioning), so smoothness in z is respected and dz is
  well defined right up to the wall.
* The fit is linear in the data, so each target reduces to fixed stencil
  weights.  These are assembled once into sparse matrices; applying the
  operator to a new field (new time step, other velocity components, ...)
  is just a sparse mat-vec.
* Targets whose fit is rank-deficient or badly conditioned (large Lebesgue
  constant, e.g. in a sharp concave corner of the outside region) are
  automatically retried with a larger box.

Usage
-----
    op = OneSidedInterpolator(x, y, z, outside_mask, surface_pts,
                              degree=3, periodic=(True, True))
    f_s, grad_s = op(f)          # f: (nx, ny, nz) or (nx, ny, nz, ncomp)
    dfdn = np.einsum("ni,ni->n", grad_s, normals)   # if you want d/dn
"""

import warnings

import numpy as np
import scipy.sparse as sp


def _exponents(p):
    """Monomial exponents of total degree <= p in graded order.

    Index 0 is the constant, indices 1, 2, 3 are x, y, z.
    """
    e = [(a, b, d - a - b)
         for d in range(p + 1)
         for a in range(d, -1, -1)
         for b in range(d - a, -1, -1)]
    return np.array(e)


class OneSidedInterpolator:
    """Sparse one-sided interpolation operator (value + gradient).

    Parameters
    ----------
    x, y : 1-D uniformly spaced node coordinates.
    z    : 1-D monotone node coordinates (Chebyshev or anything else).
    outside : bool array (nx, ny, nz); True where a node may be used.
    points  : (N, 3) target points (on or near the surface).
    degree  : total polynomial degree of the local fit (>= 1).
              Value error ~ h^(p+1), gradient error ~ h^p.
    radius  : initial stencil half-width r (box of 2r nodes per direction).
    periodic : (bool, bool) periodicity in x and y.  Period = n * h.
    max_radius : largest r tried for difficult points.
    max_lebesgue : accept a stencil only if sum|value weights| <= this.
    rcond : relative singular-value cutoff in the least-squares solve.
    chunk : number of targets processed per batched SVD.
    """

    def __init__(self, x, y, z, outside, points, degree=2, radius=3,
                 periodic=(False, False), max_radius=6, max_lebesgue=20.0,
                 rcond=1e-10, chunk=1024):
        x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
        outside = np.asarray(outside, dtype=bool)
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        self.shape = (len(x), len(y), len(z))
        if outside.shape != self.shape:
            raise ValueError(f"outside has shape {outside.shape}, grid is {self.shape}")
        for name, a in (("x", x), ("y", y)):
            d = np.diff(a)
            if not np.allclose(d, d[0], rtol=1e-8, atol=0.0):
                raise ValueError(f"{name} must be uniformly spaced")
        if degree < 1:
            raise ValueError("degree must be >= 1 to get a gradient")

        self.hx, self.hy = x[1] - x[0], y[1] - y[0]
        self.x0, self.y0 = x[0], y[0]
        self.periodic = tuple(bool(p) for p in periodic)
        self._zflip = z[0] > z[-1]                  # store z ascending internally
        self._z = z[::-1].copy() if self._zflip else z
        self._out = outside[:, :, ::-1] if self._zflip else outside
        self.degree = degree
        self._exps = _exponents(degree)
        self.nc = len(self._exps)
        self.radius = radius
        self.max_radius = min(max_radius, min(self.shape) // 2)
        self.max_lebesgue = max_lebesgue
        self.rcond = rcond
        self._build(pts, chunk)

    # ------------------------------------------------------------------ apply
    def __call__(self, f):
        """Return (values (N,[ncomp]), gradients (N, 3, [ncomp]))."""
        f = np.asarray(f)
        ng = np.prod(self.shape)
        scalar = f.ndim == 3
        F = f.reshape(ng, -1)
        val = self.V @ F
        grad = np.stack([self.Gx @ F, self.Gy @ F, self.Gz @ F], axis=1)
        if scalar:
            return val[:, 0], grad[:, :, 0]
        return val, grad

    # ------------------------------------------------------------- internals
    def _frac_index(self, pts):
        nx, ny, nz = self.shape
        fx = (pts[:, 0] - self.x0) / self.hx
        fy = (pts[:, 1] - self.y0) / self.hy
        if self.periodic[0]:
            fx = np.mod(fx, nx)
        if self.periodic[1]:
            fy = np.mod(fy, ny)
        z = self._z
        k = np.clip(np.searchsorted(z, pts[:, 2], side="right") - 1, 0, nz - 2)
        fz = k + (pts[:, 2] - z[k]) / (z[k + 1] - z[k])
        return fx, fy, fz

    @staticmethod
    def _start(f, r, n, periodic):
        s = np.floor(f).astype(int) - r + 1
        if not periodic:                     # shift (not shrink) at domain edges
            s = np.clip(s, 0, n - 2 * r)
        return s

    def _stencils(self, fx, fy, fz, zt, r):
        nx, ny, nz = self.shape
        m = 2 * r
        off = np.arange(m)

        I = self._start(fx, r, nx, self.periodic[0])[:, None] + off   # unwrapped
        J = self._start(fy, r, ny, self.periodic[1])[:, None] + off   # these are neighborhoods for x,y,z for each point
        K = self._start(fz, r, nz, False)[:, None] + off
        z = self._z

        # physical offsets, scaled for conditioning
        hz = (z[K[:, -1]] - z[K[:, 0]]) / (m - 1)       # mean dz over stencil
        xi = I - fx[:, None]                            # units of hx
        eta = J - fy[:, None]                           # units of hy
        zeta = (z[K] - zt[:, None]) / hz[:, None]       # units of mean dz
        dk = K - fz[:, None]                            # index units (~theta)

        pw = np.arange(self.degree + 1)
        Px, Py, Pz = (a[..., None] ** pw for a in (xi, eta, zeta))
        ex, ey, ez = self._exps.T
        V = (Px[:, :, None, None, ex]
             * Py[:, None, :, None, ey]
             * Pz[:, None, None, :, ez]).reshape(len(fx), m ** 3, self.nc) # self.nc is nterms (or len(exps))

        Im, Jm = I % nx, J % ny
        mask = self._out[Im[:, :, None, None], Jm[:, None, :, None], K[:, None, None, :]]
        d2 = xi[:, :, None, None] ** 2 + eta[:, None, :, None] ** 2 + dk[:, None, None, :] ** 2
        w = (np.exp(-d2 / r ** 2) * mask).reshape(len(fx), -1) # the weights of each point?

        kk = (nz - 1 - K) if self._zflip else K
        cols = ((Im[:, :, None, None] * ny + Jm[:, None, :, None]) * nz
                + kk[:, None, None, :]).reshape(len(fx), -1)
        return V, w, cols, hz

    def _fit(self, V, w):
        sw = np.sqrt(w)
        A = V * sw[:, :, None]
        D = np.linalg.norm(A, axis=1)                   # column equilibration
        D[D == 0] = 1.0
        U, S, Vt = np.linalg.svd(A / D[:, None, :], full_matrices=False)
        keep = S > self.rcond * S[:, :1]
        rank_ok = keep.all(axis=1)
        Sinv = np.where(keep, 1.0 / np.where(keep, S, 1.0), 0.0)
        # rows 0..3 of pinv(A): coefficients of 1, x, y, z
        P = np.einsum("bkj,bk,bmk->bjm", Vt[:, :, :4], Sinv, U)
        return P / D[:, :4, None] * sw[:, None, :], rank_ok # for each system, store 1st four rows of inverse, and all columns (scaled by neighbor weights)

    def _build(self, pts, chunk):
        N = len(pts)
        nx, ny, nz = self.shape
        fx, fy, fz = self._frac_index(pts)
        zt = pts[:, 2]
        self.radius_used = np.zeros(N, dtype=int)
        self.lebesgue = np.full(N, np.inf)
        self.ok = np.zeros(N, dtype=bool)
        R, C, Dv = [], [], [[] for _ in range(4)]

        pending = np.arange(N)
        r = self.radius
        while pending.size:
            last = r >= self.max_radius
            failed = []
            for s in range(0, pending.size, chunk):
                idx = pending[s:s + chunk]
                V, w, cols, hz = self._stencils(fx[idx], fy[idx], fz[idx], zt[idx], r)
                Wt, rank_ok = self._fit(V, w)
                leb = np.abs(Wt[:, 0]).sum(axis=1)
                good = rank_ok & (leb <= self.max_lebesgue)
                take = np.ones_like(good) if last else good
                failed.append(idx[~take])

                t = np.nonzero(take)[0]
                if t.size == 0:
                    continue
                gi = idx[t]
                self.radius_used[gi] = r
                self.lebesgue[gi] = leb[t]
                self.ok[gi] = good[t]
                nzm = w[t] > 0                          # inside nodes dropped here
                R.append(np.broadcast_to(gi[:, None], nzm.shape)[nzm]) # R is row indices
                C.append(cols[t][nzm])                                 # C is col indices
                scale = (np.ones_like(hz[t]), np.full_like(hz[t], 1 / self.hx),
                         np.full_like(hz[t], 1 / self.hy), 1 / hz[t])
                for j in range(4):
                    Dv[j].append((Wt[t, j] * scale[j][:, None])[nzm])
            pending = np.concatenate(failed) if failed else np.array([], int)
            r += 1

        if not self.ok.all():
            warnings.warn(f"{(~self.ok).sum()} of {N} points have ill-conditioned "
                          f"one-sided stencils even at r={self.max_radius}; "
                          "see .ok and .lebesgue")
        R, C = np.concatenate(R), np.concatenate(C)
        shp = (N, nx * ny * nz)
        self.V, self.Gx, self.Gy, self.Gz = (
            sp.csr_matrix((np.concatenate(d), (R, C)), shape=shp) for d in Dv)


# ---------------------------------------------------------------------- demo
def _demo():
    import time
    rng = np.random.default_rng(0)
    Lx = Ly = 2.0
    c0 = np.array([1.0, 1.0, -0.55])     # sphere whose bottom is 0.05 off the wall
    Rs = 0.4

    def f_ex(X, Y, Z):
        return np.sin(np.pi * X + 0.3) * np.cos(np.pi * Y) * np.exp(Z) + Z ** 3

    def g_ex(X, Y, Z):
        e = np.exp(Z)
        return np.stack([np.pi * np.cos(np.pi * X + 0.3) * np.cos(np.pi * Y) * e,
                         -np.pi * np.sin(np.pi * X + 0.3) * np.sin(np.pi * Y) * e,
                         np.sin(np.pi * X + 0.3) * np.cos(np.pi * Y) * e + 3 * Z ** 2],
                        axis=-1)

    n = 2000                                          # Fibonacci points on sphere
    i = np.arange(n) + 0.5
    ph, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    pts = c0 + Rs * np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    fe, ge = f_ex(*pts.T), g_ex(*pts.T)

    for p in (2, 3):
        print(f"\ndegree {p}:   N   nz   rel.err value   order   rel.err grad   order"
              "   max Leb   build[s]")
        prev = None
        for N in (24, 32, 48, 64, 96):
            x = np.arange(N) * Lx / N
            y = np.arange(N) * Ly / N
            z = np.cos(np.pi * np.arange(N + 1) / N)   # Gauss-Lobatto, descending
            X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
            outside = np.sqrt((X - c0[0]) ** 2 + (Y - c0[1]) ** 2 + (Z - c0[2]) ** 2) > Rs
            f = f_ex(X, Y, Z)
            f[~outside] = 1e6 * rng.standard_normal((~outside).sum())  # garbage inside

            t0 = time.perf_counter()
            op = OneSidedInterpolator(x, y, z, outside, pts, degree=p, periodic=(True, True))
            tb = time.perf_counter() - t0
            v, g = op(f)
            ev = np.abs(v - fe).max() / np.abs(fe).max()
            eg = np.abs(g - ge).max() / np.abs(ge).max()
            if prev is None:
                ov = og = float("nan")
            else:
                s = np.log(N / prev[0])
                ov, og = np.log(prev[1] / ev) / s, np.log(prev[2] / eg) / s
            print(f"          {N:3d}  {N + 1:3d}     {ev:9.2e}     {ov:5.2f}     {eg:9.2e}"
                  f"    {og:5.2f}   {op.lebesgue.max():7.2f}   {tb:6.2f}")
            prev = (N, ev, eg)


if __name__ == "__main__":
    _demo()
