import numpy as np
from assemble import frame_from


def _pol(P, n, u, v):
    return np.arccos(np.clip(P @ n, -1, 1)), np.arctan2(P @ v, P @ u)


def smooth_remap(X, verts_mask, L, n, nharm=3, delta=0.08, shrink=1.0):
    """Map the star-shaped rim L onto its low-pass (Fourier) smoothed version, within a collar of width delta."""
    u, v = frame_from(n)
    rr, pp = _pol(X[L], n, u, v)
    o = np.argsort(pp); ps, rs = pp[o], rr[o]
    # Fourier fit of rho(phi) using trapezoid weights on the sorted angles
    w = np.gradient(np.unwrap(np.r_[ps, ps[0] + 2 * np.pi]))[:-1]
    coef = [np.sum(w * rs) / (2 * np.pi)]
    for h in range(1, nharm + 1):
        coef.append((np.sum(w * rs * np.cos(h * ps)) / np.pi, np.sum(w * rs * np.sin(h * ps)) / np.pi))
    def Rt(phi):
        r = coef[0] * shrink + 0 * phi
        for h in range(1, nharm + 1):
            r = r + shrink * (coef[h][0] * np.cos(h * phi) + coef[h][1] * np.sin(h * phi))
        return r
    pe = np.r_[ps - 2 * np.pi, ps, ps + 2 * np.pi]; re = np.r_[rs, rs, rs]
    rim = lambda phi: np.interp(phi, pe, re)
    idx = np.where(verts_mask)[0]
    rho, phi = _pol(X[idx], n, u, v)
    r0, r1 = rim(phi), Rt(phi)
    Rout = np.maximum(r0, r1) + delta
    sel = rho < Rout
    t = np.clip((rho[sel] - r0[sel]) / (Rout[sel] - r0[sel]), 0, None)
    new = rho.copy(); new[sel] = r1[sel] + t * (Rout[sel] - r1[sel])
    Y = X.copy()
    Y[idx] = np.cos(new)[:, None] * n + np.sin(new)[:, None] * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)
    rn = Rt(pp)
    Y[L] = np.cos(rn)[:, None] * n + np.sin(rn)[:, None] * (np.cos(pp)[:, None] * u + np.sin(pp)[:, None] * v)
    coef_s = [coef[0] * shrink] + [(a * shrink, c * shrink) for a, c in coef[1:]]
    return Y, dict(n=n, u=u, v=v, coef=coef_s, nharm=nharm)


def rim_radius(info, phi):
    coef = info['coef']; r = coef[0] + 0 * phi
    for h in range(1, info['nharm'] + 1):
        r = r + coef[h][0] * np.cos(h * phi) + coef[h][1] * np.sin(h * phi)
    return r


def hole_field(info, P):
    """>0 outside the hole, <0 inside (angular units)."""
    n, u, v = info['n'], info['u'], info['v']
    rho = np.arccos(np.clip(P @ n, -1, 1)); phi = np.arctan2(P @ v, P @ u)
    return rho - rim_radius(info, phi)
