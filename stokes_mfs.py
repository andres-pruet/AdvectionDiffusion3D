"""Minimal Stokes MFS: divergence-free interior wind that matches the exterior wind on the silo surface."""
gpu = False  # make sure this matches in the other files
if gpu:
    import cupy as np
else:
    import numpy as np
from silo_mfs_points import stokes_points


def stokeslet(X, Y):
    """(3N x 3M) matrix: velocity at points X from point forces at Y, plus the free-slip image in z = 0."""
    A = 0
    for s in (1, -1):
        d = X[:, None, :] - Y[None, :, :] * np.array([1, 1, s])
        r = np.linalg.norm(d, axis=2)[:, :, None, None]
        S = (np.eye(3) / r + d[:, :, :, None] * d[:, :, None, :] / r**3) * np.array([1, 1, s])  # image: f_z reversed
        A = A + S.transpose(0, 2, 1, 3)
    return A.reshape(3 * len(X), 3 * len(Y))


def stokes_fit(u_surface, targets, sources):
    """Point forces so that the Stokeslet velocity equals u_surface (N x 3) at the targets."""
    A = stokeslet(targets, sources)
    sc = np.abs(A).max(0)
    return np.linalg.lstsq(A / sc, u_surface.reshape(-1), rcond=None)[0] / sc


def stokes_velocity(P, sources, f):
    """Interior wind (K x 3) at points P (K x 3)."""
    return (stokeslet(P, sources) @ f).reshape(-1, 3)


if __name__ == "__main__":
    R, H = 2.0, 4.0
    targets, sources = (np.asarray(p) for p in stokes_points(R, H, [8.0, 4.0, 0.0]))

    # check: a uniform exterior wind must give the same uniform wind inside, with zero divergence
    u_surface = np.zeros_like(targets); u_surface[:, 0] = 10.0
    f = stokes_fit(u_surface, targets, sources)
    P = np.array([[8.0, 4.0, 1.0], [7.0, 3.5, 3.0], [8.5, 4.5, 5.0]])
    e = 1e-5
    div = sum((stokes_velocity(P + e * np.eye(3)[k], sources, f)[:, k] -
               stokes_velocity(P - e * np.eye(3)[k], sources, f)[:, k]) / (2 * e) for k in range(3))
    print(len(targets), "targets,", len(sources), "sources")
    print("u inside:", stokes_velocity(P, sources, f).round(4).tolist())
    print("div u:   ", div.tolist())
