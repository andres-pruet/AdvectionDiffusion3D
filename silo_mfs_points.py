"""
Graded MFS point layouts for the silo (cylinder of radius R, height H on the floor, plus a hemispherical dome).

Points are placed in rings along the meridian arc length s (s = 0 at the floor, s = H at the cylinder-dome
junction, s = H + pi*R/2 at the top of the dome). Spacing is refined near the junction.
Cylinder points come first, then dome points (the order the code's get_normal_arr expects).

Concentration MFS (Yukawa kernel exp(-alpha r)/r, alpha = sqrt(1.5/(D dt))):
    sources on an inner capsule at depth d (radius rho = R - d); spacing set by the source footprint:
    along the meridian  cs * sqrt(d/alpha)            (flat direction)
    around              ca * sqrt(d*R/(alpha*rho))    (curved direction)
    targets (collocation) on the surface, co times denser in each direction.
Wind MFS (Laplace kernel): sources at depth dw, spacing wcs*dw in both directions, targets 1.4x denser.
Stokes MFS (divergence-free interior wind): sources OUTSIDE at distance delta, same ring rule as the wind;
    with the defaults its targets are the same points as the wind targets.

Floor (z = 0): every kernel uses a mirror image. Yukawa and Laplace: even image (Neumann). Stokeslet: image with
the vertical force reversed, i.e. a free-slip plane (u_z = 0, du_x/dz = du_y/dz = 0), consistent with the
slipping potential flow outside. Not the Blake (no-slip) image system.

Requires only numpy (and matplotlib for the plot).
"""
import numpy as np


def graded_rings(rc, H, R, merid, azim, x0, phase=0.0):
    """Rings on a capsule of radius rc. merid(s), azim(s): spacings (arc length on the outer surface R)."""
    S = H + np.pi * R / 2
    s = np.linspace(0, S, 20001)
    dens = 1 / merid(s)
    cum = np.concatenate([[0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(s))])
    nr = max(1, int(round(cum[-1])))
    sk = np.interp((np.arange(nr) + 0.5) * cum[-1] / nr, cum, s)      # ring positions
    cyl, dome = [], []
    for k, sv in enumerate(sk):
        r_ring = R if sv < H else R * np.cos((sv - H) / R)                # ring radius on the outer surface
        n = max(3 if sv < H else 1, int(round(2 * np.pi * r_ring / azim(sv))))
        th = phase + (np.arange(n) + 0.5 * (k % 2)) * 2 * np.pi / n       # staggered rings
        if sv < H:
            cyl.append(np.column_stack([rc * np.cos(th), rc * np.sin(th), np.full(n, sv)]))
        else:
            phi = (sv - H) / R
            dome.append(np.column_stack([rc * np.cos(phi) * np.cos(th), rc * np.cos(phi) * np.sin(th),
                                         np.full(n, H + rc * np.sin(phi))]))
    return np.vstack(cyl + dome) + x0


def junction_grading(H, g, L):
    return lambda s: 1 - (1 - g) * np.exp(-((s - H) / L) ** 2)


def conc_points(D, dt, R, H, x0, depth=1.5, cs=1.6, ca=1.3, co=1.25, g=0.6, L=0.6):
    """Concentration MFS: returns (targets, sources). Defaults = rule A; rule B (fewer points): cs=1.3, ca=1.8, co=1.1, g=1."""
    alpha = np.sqrt(1.5 / (D * dt))
    rho = R - depth
    w_flat, w_curved = np.sqrt(depth / alpha), np.sqrt(depth * R / (alpha * rho))
    grade = junction_grading(H, g, L)
    merid = lambda s: cs * w_flat * grade(s)
    azim = lambda s: ca * w_curved * grade(s)
    sources = graded_rings(rho, H, R, merid, azim, x0)
    targets = graded_rings(R, H, R, lambda s: merid(s) / co, lambda s: azim(s) / co, x0, phase=0.1)
    return targets, sources


def wind_points(R, H, x0, depth=0.8, wcs=0.6, co=1.4, g=0.4, L=0.6):
    """Wind (potential flow) MFS: returns (targets, sources)."""
    grade = junction_grading(H, g, L)
    spacing = lambda s: wcs * depth * grade(s)
    sources = graded_rings(R - depth, H, R, spacing, spacing, x0)
    targets = graded_rings(R, H, R, lambda s: spacing(s) / co, lambda s: spacing(s) / co, x0, phase=0.1)
    return targets, sources


def stokes_points(R, H, x0, delta=0.8, c=0.6, co=1.4, g=0.4, L=0.6):
    """Stokes MFS for the interior wind: returns (targets, sources); sources on a capsule of radius R + delta outside.
    Leaner option with about the accuracy of the old layout: delta=1.2 (683 points instead of 1517)."""
    grade = junction_grading(H, g, L)
    spacing = lambda s: c * delta * grade(s)
    sources = graded_rings(R + delta, H, R, spacing, spacing, x0)
    targets = graded_rings(R, H, R, lambda s: spacing(s) / co, lambda s: spacing(s) / co, x0, phase=0.1)
    return targets, sources


def stokeslet_matrix(X, Y):
    """(3N x 3M) velocity at points X from point forces at Y, with the free-slip image in the plane z = 0."""
    out = np.zeros((len(X), 3, len(Y), 3))
    for sgn in (1, -1):
        P = np.diag([1, 1, sgn])
        d = X[:, None, :] - (Y * np.array([1, 1, sgn]))[None, :, :]
        r = np.linalg.norm(d, axis=2)[..., None, None]
        S = np.eye(3) / r + d[..., :, None] * d[..., None, :] / r**3
        out += np.einsum("nmij,jk->nimk", S, P)
    return out.reshape(3 * len(X), 3 * len(Y))


def fit_stokes(targets, sources, u_targets):
    """Point forces so that the Stokeslet sum matches the outside wind u_targets (N x 3) on the surface.
    Interior wind at points P: (stokeslet_matrix(P, sources) @ f).reshape(-1, 3)."""
    A = stokeslet_matrix(targets, sources)
    sc = np.abs(A).max(0)
    return np.linalg.lstsq(A / sc, u_targets.reshape(-1), rcond=None)[0] / sc


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    R, H, x0 = 2.0, 4.0, np.array([8.0, 4.0, 0.0])      # silo [8, 4, 4, 2, 1]
    D, dt = 0.3, 1 / 400
    ct, cs_ = conc_points(D, dt, R, H, x0)
    wt, ws = wind_points(R, H, x0)
    st, ss = stokes_points(R, H, x0)
    print(f"concentration: {len(ct)} targets, {len(cs_)} sources (D={D}, dt={dt:.4g})")
    print(f"wind:          {len(wt)} targets, {len(ws)} sources")
    print(f"Stokes:        {len(st)} targets, {len(ss)} sources (targets identical to wind: {np.allclose(st, wt)})")

    fig = plt.figure(figsize=(15, 5.5))
    for i, (title, T, S) in enumerate([(f"Concentration MFS (D = {D}, dt = 1/{round(1/dt)})", ct, cs_),
                                       ("Wind MFS (potential flow)", wt, ws),
                                       ("Stokes MFS (interior wind)", st, ss)]):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.scatter(*T.T, s=3, c="#4a6fa5", alpha=0.45, depthshade=False, label=f"targets on surface ({len(T)})")
        ax.scatter(*S.T, s=6, c="#d95f02", depthshade=False, label=f"sources {'outside' if i == 2 else 'inside'} ({len(S)})")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([6, 8, 10]); ax.set_yticks([2, 4, 6]); ax.set_zticks([0, 2, 4, 6])
        lim = R + 0.9; ax.set_xlim(x0[0] - lim, x0[0] + lim); ax.set_ylim(x0[1] - lim, x0[1] + lim); ax.set_zlim(0, H + lim)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.set_box_aspect((1, 1, (H + lim) / (2 * lim)))
        ax.view_init(elev=12, azim=-60)
        ax.legend(loc="upper left", fontsize=9, frameon=False, markerscale=3)
    plt.tight_layout()
    plt.savefig("silo_mfs_points.png", dpi=150)
    plt.show()
