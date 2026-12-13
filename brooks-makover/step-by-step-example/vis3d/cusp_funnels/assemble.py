"""Assemble the final 3D surface: sphere part + 3 handle tubes + 3 cusp horns, plus ideal-edge curves."""
import numpy as np, pickle
from bm_mesh import boundary_loops, euler, vertex_adjacency


def subdivide(X, F, partner, loops):
    """1-to-4 midpoint subdivision on the unit sphere. Tracks rim loops and partner maps."""
    mid = {}
    Xl = [x for x in X]

    def m(a, b):
        key = (min(a, b), max(a, b))
        if key not in mid:
            p = X[a] + X[b]
            Xl.append(p / np.linalg.norm(p))
            mid[key] = len(Xl) - 1
        return mid[key]
    NF = []
    for a, b, c in F:
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        NF += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    newloops = {}
    for key, L in loops.items():
        n = len(L); NL = []
        for i in range(n):
            NL += [L[i], m(L[i], L[(i + 1) % n])]
        newloops[key] = NL
    newpartner = dict(partner)
    for v, w in partner.items():
        pass
    for (a, b), mm in list(mid.items()):
        if a in partner and b in partner:
            pa, pb = partner[a], partner[b]
            k2 = (min(pa, pb), max(pa, pb))
            if k2 in mid:
                newpartner[mm] = mid[k2]
    return np.array(Xl), np.array(NF), newpartner, newloops, mid


def sphere_relax(X, F, fixed, iters=40, w=0.5):
    nb = vertex_adjacency(F, len(X))
    nbl = [np.array(sorted(s), int) for s in nb]
    free = [v for v in np.unique(F) if not fixed[v]]

    def orient(Y):
        a, b, c = Y[F[:, 0]], Y[F[:, 1]], Y[F[:, 2]]
        return np.einsum('ij,ij->i', np.cross(b - a, c - a), a + b + c)
    s0 = np.sign(np.median(orient(X)))
    for _ in range(iters):
        Y = X.copy()
        for v in free:
            mm = X[nbl[v]].mean(0); mm /= np.linalg.norm(mm)
            y = (1 - w) * X[v] + w * mm; Y[v] = y / np.linalg.norm(y)
        if (orient(Y) * s0 <= 0).any():
            w *= 0.5
            if w < 1e-3:
                break
            continue
        X = Y
    return X


def frame_from(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def round_rim(X, L, center, r):
    """Put loop L exactly on the circle of angular radius r around center, keeping azimuth order."""
    n = center / np.linalg.norm(center)
    u, v = frame_from(n)
    az = np.unwrap(np.arctan2(X[L] @ v, X[L] @ u))
    # even spacing along the azimuth direction of travel
    sgn = np.sign(az[-1] - az[0]) if abs(az[-1] - az[0]) > 1e-9 else 1.0
    m = len(L)
    a0 = az[0]
    ang = a0 + sgn * 2 * np.pi * np.arange(m) / m
    # keep closest phase to the original azimuths
    shift = np.angle(np.mean(np.exp(1j * (az - ang))))
    ang += shift
    for j, vtx in enumerate(L):
        X[vtx] = np.cos(r) * n + np.sin(r) * (np.cos(ang[j]) * u + np.sin(ang[j]) * v)
    return X


def bezier(P, t):
    t = t[:, None]
    return ((1 - t) ** 3) * P[0] + 3 * ((1 - t) ** 2) * t * P[1] + 3 * (1 - t) * t * t * P[2] + t ** 3 * P[3]


def rmf(C):
    """Rotation-minimizing frames along polyline C (double reflection method)."""
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    U = np.zeros_like(C)
    u0, _ = frame_from(T[0]); U[0] = u0
    for i in range(len(C) - 1):
        v1 = C[i + 1] - C[i]; c1 = v1 @ v1
        rL = U[i] - (2 / c1) * (v1 @ U[i]) * v1
        tL = T[i] - (2 / c1) * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL; c2 = v2 @ v2
        U[i + 1] = rL - (2 / c2) * (v2 @ rL) * v2 if c2 > 1e-14 else rL
    V = np.cross(T, U)
    return T, U, V
