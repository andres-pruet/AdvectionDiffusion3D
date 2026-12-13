"""Fourier (x, y) x Chebyshev (z) interpolation at arbitrary points with a type-2 NUFFT.
With z = Lz/2*(cos(theta) + 1), a Chebyshev series in z is a cosine series in theta, so the field is a plain
3D Fourier series in (x, y, theta) and one NUFFT evaluates it at all points.
Grid as in the code: F (Ny, Nz, Nx), x = dx*(1..Nx), y = dx*(1..Ny), z = Lz/2*(cos(pi*j/(Nz-1)) + 1).

Install
  CPU:  pip install finufft            (prebuilt wheels for Linux, macOS and Windows; also needs numpy and scipy)
        conda install -c conda-forge finufft   (alternative)
        check: python -c "import finufft; print(finufft.__version__)"
  GPU:  pip install cufinufft          (Linux with an NVIDIA GPU and CUDA; works on cupy arrays with the same
        Plan interface: cufinufft.Plan(2, n_modes, n_trans=4, eps=..., isign=1), then setpts and execute)
"""
import numpy as np
import finufft
from scipy.fft import dct


def cheb_D(N, Lz):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.ones(N + 1); c[0] = c[-1] = 2; c = c * (-1.0) ** np.arange(N + 1)
    D = np.outer(c, 1 / c) / (x[:, None] - x[None, :] + np.eye(N + 1))
    return (D - np.diag(D.sum(1))) / (Lz / 2)


class NufftInterp:
    def __init__(self, P, shape, dx, Lz, eps=1e-7):
        """P: (K, 3) points (fixed, e.g. surface points); shape = (Ny, Nz, Nx)."""
        self.Ny, self.Nz, self.Nx = shape
        self.Lx, self.Ly, self.dx, self.Lz = dx * self.Nx, dx * self.Ny, dx, Lz
        self.D = cheb_D(self.Nz - 1, Lz)
        # modes: x and y as in the code (Nyquist dropped -> odd counts), theta: -(Nz-1)..(Nz-1)
        self.mx, self.my, self.mt = self.Nx - 1, self.Ny - 1, 2 * self.Nz - 1
        self.kx = 2 * np.pi / self.Lx * np.arange(-(self.mx // 2), self.mx // 2 + 1)
        self.ky = 2 * np.pi / self.Ly * np.arange(-(self.my // 2), self.my // 2 + 1)
        self.plan = finufft.Plan(2, (self.mx, self.my, self.mt), n_trans=4, eps=eps, isign=1)
        self.plan.setpts(2 * np.pi * (P[:, 0] - dx) / self.Lx, 2 * np.pi * (P[:, 1] - dx) / self.Ly,
                         np.arccos(np.clip(2 * P[:, 2] / Lz - 1, -1, 1)))

    def _modes(self, G):
        """(mx, my, mt) Fourier-cosine modes of a grid field G (Ny, Nz, Nx)."""
        N = self.Nz - 1
        Gh = np.fft.fftshift(np.fft.fft2(G, axes=(0, 2)), axes=(0, 2)) / (self.Nx * self.Ny)
        Gh = Gh[1:, :, 1:]                                        # drop the Nyquist row/column
        a = dct(Gh, type=1, axis=1) / N                           # Chebyshev coefficients a_0..a_N
        a[:, 0] /= 2; a[:, N] /= 2
        c = np.concatenate([a[:, :0:-1] / 2, a[:, :1], a[:, 1:] / 2], axis=1)   # cos(n t) -> e^{+-i n t}
        return c.transpose(2, 0, 1)                               # (x, y, theta)

    def __call__(self, F):
        """Value (K,) and gradient (K, 3) of the grid field F at the points."""
        c = self._modes(F)
        cz = self._modes(np.einsum("ij,ajb->aib", self.D, F))
        stack = np.stack([c, c * 1j * self.kx[:, None, None], c * 1j * self.ky[None, :, None], cz])
        out = np.real(self.plan.execute(np.ascontiguousarray(stack)))
        return out[0], out[1:].T


if __name__ == "__main__":
    # check on a Gaussian: exact value and gradient at random points
    import time
    dx, Nx, Ny, Nz, Lz = 0.3, 54, 28, 43, 8.0
    y, z, x = np.meshgrid(dx * np.arange(1, Ny + 1), Lz / 2 * (np.cos(np.pi * np.arange(Nz) / (Nz - 1)) + 1),
                          dx * np.arange(1, Nx + 1), indexing="ij")
    c0, s = np.array([8.0, 4.2, 4.5]), 0.7
    gauss = lambda X, Y, Z: np.exp(-((X - c0[0])**2 + (Y - c0[1])**2 + (Z - c0[2])**2) / (2 * s**2))
    F = gauss(x, y, z)
    P = np.random.default_rng(0).uniform([2, 1, 0.0], [14, 7, 8.0], (2000, 3))
    interp = NufftInterp(P, F.shape, dx, Lz)       # set up once for fixed points
    t = time.time(); val, grad = interp(F); t = time.time() - t
    g_exact = -(P - c0) / s**2 * gauss(*P.T)[:, None]
    print(f"{len(P)} points in {t*1e3:.1f} ms: max value error {np.abs(val - gauss(*P.T)).max():.1e}, "
          f"max gradient error {np.abs(grad - g_exact).max():.1e}")
