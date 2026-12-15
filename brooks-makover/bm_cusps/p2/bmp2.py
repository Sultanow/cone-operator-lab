"""
bmp2.py -- isoparametric P2 finite elements for the truncated cusped Brooks-Makover surface.

Additive to bmsurf.py / bmfem.py (production P1 code unchanged).

Mesh (build_mesh_fixed)
    Same chart structure as bmsurf.build_mesh, restricted to the cusped model S_Y + cusp
    extensions, but with an h-independent domain: every cusp is cut exactly at Y_c = k_c / L0
    (rows y_j = Y_c^{j/J_c}) and the Dirichlet horocycle sits exactly at Y_c e^{T_ext}.
    Mesh families with different h therefore discretise the same domain, which is what a
    convergence order (h^2 for P1, h^4 for P2 eigenvalues) or a Richardson extrapolation needs.

P2 (p2_enrich, assemble_p2)
    Corner strips and extensions: all element edges are straight in their corner chart and
    neighbouring strips are glued by translations, so straight mid-edge nodes are exact.
    Central regions (chart T): the boundary arcs are horocycles (circles tangent at 0 and 1, and
    y = 1).  The mid node of such a boundary edge is placed at the exact image of the strip-side
    midpoint, and the central element is mapped isoparametrically (quadratic geometry).  The three
    horocycles are mutually tangent, so the central region has zero-angle corners; the two
    boundary edges at each tangency point keep chord midpoints (an exact quadratic edge there would
    make the corner element degenerate), and so does any central element whose quadratic map is not
    positive at a check point (a sliver in the thin horn next to a tangency point; about one element
    per triangle).  This local geometric error is far below the P2 error.
    Stiffness: Euclidean Dirichlet form in the chart (conformal invariance); mass with the exact
    density 1/y^2 at the quadrature points.  Quadrature: collapsed Gauss rule, 6 x 6 points.

Dirichlet spectrum (dirichlet_spectrum)
    Shift-invert slices of eigsh with an inertia count from a symmetric (no-pivot) SuperLU
    factorisation of K - sigma M as completeness check of the discrete spectrum.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmsurf import _corner_to_T, _merge_rows, _triangle   # noqa: E402

try:
    import bmsurf as _bmsurf_mod                                  # noqa: E402
except ImportError:  # pragma: no cover
    _bmsurf_mod = None


# ----------------------------------------------------------------------------
# mesh with fixed truncation heights
# ----------------------------------------------------------------------------
def _T_to_corner(s, z):
    """Inverse of bmsurf._corner_to_T."""
    if s == 1:
        return z
    if s == 2:
        return 1.0 - 1.0 / z
    return 1.0 / (1.0 - z)


def build_mesh_fixed(surf, h: float, L0: float = 1.0, T_ext: float = 7.0, central_opts: str | None = None):
    if _triangle is None:
        raise RuntimeError('pip install triangle')
    n, V = surf.n, surf.V
    Y = surf.k / float(L0)
    if (Y <= 1).any():
        raise ValueError('need k_c / L0 > 1 for every cusp')
    J = np.array([max(1, int(math.ceil(math.log(y) / h))) for y in Y])
    hc = np.log(Y) / J
    Jext = max(1, int(math.ceil(T_ext / h)))
    he = T_ext / Jext

    def yrow(c, j):
        return math.exp(j * hc[c]) if j <= J[c] else Y[c] * math.exp((j - J[c]) * he)

    def m_of(y):
        return max(1, int(round(1.0 / (y * h))))

    reg = {}

    def gid(key):
        i = reg.get(key)
        if i is None:
            i = reg[key] = len(reg)
        return i

    def edge_key(v, side, toward_end, j):
        if j == 0:
            return ('E', surf.edge_id(3 * v + side), 0, 0)
        d = 3 * v + side
        e = 1 if toward_end else 0
        if not surf.is_primary(d):
            e = 1 - e
        return ('E', surf.edge_id(d), e, j)

    tri, xy, tag = [], [], []

    def add(tris, tg):
        for t in tris:
            tri.append([p[0] for p in t]); xy.append([(p[1], p[2]) for p in t]); tag.append(tg)

    bottom_rows, dtn_ids = {}, set()
    for d in range(6 * n):
        v, s = divmod(d, 3)
        c = surf.cusp_of[d]
        rows = []
        for j in range(J[c] + 1 + Jext):
            y = yrow(c, j); m = m_of(y)
            xs = np.arange(m + 1) / m
            ids = []
            for i in range(m + 1):
                if i == 0:
                    key = edge_key(v, (s + 1) % 3, False, j)
                elif i == m:
                    key = edge_key(v, s, True, j)
                else:
                    key = ('S', d, j, i)
                ids.append(gid(key))
            rows.append((ids, xs, y))
        for j in range(J[c]):
            add(_merge_rows(rows[j], rows[j + 1]), 0)
        for j in range(J[c], J[c] + Jext):
            add(_merge_rows(rows[j], rows[j + 1]), 1)
        bottom_rows[d] = rows[0]
        dtn_ids.update(rows[-1][0])

    # central regions in chart T; remember the exact boundary arcs for P2
    curved = {}                                     # (i, j) sorted -> exact mid point in chart T
    junction = set()                                # tangency points of two horocycles (zero-angle corners)
    A_central = 0.45 * (0.8 * h) ** 2
    # Triangle reads the area switch as digits and dots only: "%.6g" printed 6.48e-05 for h = 0.015, Triangle
    # took a = 6.48 and the central regions were left unrefined (Dec 2026). Fixed-point is right for every h
    # and gives the same value (hence the same mesh) as before for h >= 0.0186.
    opts = central_opts or ('pYq20a%.12f' % A_central)
    central_start = len(tri)
    for v in range(2 * n):
        pts, ids, seg_corner = [], [], []
        for s in (1, 2, 0):
            rid, rx, _ = bottom_rows[3 * v + s]
            w = np.asarray(rx) + 1j
            z = _corner_to_T(s, w)
            order = range(len(rid) - 1, -1, -1)
            if ids:
                assert rid[-1] == ids[-1]
                order = range(len(rid) - 2, -1, -1)
            for i in order:
                ids.append(rid[i]); pts.append((z[i].real, z[i].imag))
            junction.update((rid[0], rid[-1]))
            for i in range(len(rid) - 1):           # boundary edge between corner-chart nodes i, i+1
                wm = 0.5 * (w[i] + w[i + 1])
                zm = complex(_corner_to_T(s, np.array([wm]))[0])
                curved[tuple(sorted((rid[i], rid[i + 1])))] = (zm.real, zm.imag)
        assert ids[0] == ids[-1]
        ids, pts = ids[:-1], pts[:-1]
        P = np.array(pts); m = len(P)
        segs = np.column_stack([np.arange(m), (np.arange(m) + 1) % m])
        out = _triangle.triangulate({'vertices': P, 'segments': segs}, opts)
        Vo, To = out['vertices'], out['triangles']
        assert np.allclose(Vo[:m], P)
        if central_opts is None:                   # the area bound must have been applied ('Y' lets boundary
            e1, e2 = Vo[To[:, 1]] - Vo[To[:, 0]], Vo[To[:, 2]] - Vo[To[:, 0]]     # triangles exceed it, so the median)
            assert np.median(0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])) <= A_central, \
                "central triangulation ignored the area bound"
        g = list(ids) + [gid(('C', v, i)) for i in range(m, len(Vo))]
        add([tuple((g[q], Vo[q, 0], Vo[q, 1]) for q in map(int, t)) for t in To], 0)
    is_central = np.zeros(len(tri), dtype=bool); is_central[central_start:] = True
    return dict(nn=len(reg), tri=np.array(tri, dtype=int), xy=np.array(xy, dtype=float),
                tag=np.array(tag, dtype=int), central=is_central, curved=curved, junction=junction,
                dirichlet=np.array(sorted(dtn_ids)), Y=Y, J=J, Jext=Jext, h=h, L0=L0, T_ext=T_ext,
                cusp_widths=sorted(int(k) for k in surf.k))


# ----------------------------------------------------------------------------
# P2 enrichment and assembly
# ----------------------------------------------------------------------------
_EDGES = ((0, 1), (1, 2), (2, 0))


def p2_enrich(mesh):
    tri, xy, central, curved = mesh['tri'], mesh['xy'], mesh['central'], mesh['curved']
    junction = mesh.get('junction', set())
    nn = mesh['nn']; mid = {}
    tri6 = np.zeros((len(tri), 6), dtype=int); xy6 = np.zeros((len(tri), 6, 2))
    tri6[:, :3] = tri; xy6[:, :3] = xy
    n_curved = 0
    for e in range(len(tri)):
        for k, (a, b) in enumerate(_EDGES):
            key = tuple(sorted((tri[e, a], tri[e, b])))
            if key not in mid:
                mid[key] = nn + len(mid)
            tri6[e, 3 + k] = mid[key]
            if central[e] and key in curved and not (junction & set(key)):
                xy6[e, 3 + k] = curved[key]; n_curved += 1
            else:
                xy6[e, 3 + k] = 0.5 * (xy[e, a] + xy[e, b])
    # fallback: central elements whose quadratic map is not positive somewhere (slivers in the
    # zero-angle horns next to the tangency points) keep chord midpoints
    P, _ = _duffy(6)
    checkpts = list(P) + [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    bad = np.zeros(len(tri), dtype=bool)
    for xi, eta in checkpts:
        _, dN = _p2_shape(xi, eta)
        Jm = np.einsum('eki,kj->eij', xy6, dN)
        bad |= (Jm[:, 0, 0] * Jm[:, 1, 1] - Jm[:, 0, 1] * Jm[:, 1, 0]) <= 0
    n_fallback = int(bad.sum())
    for e in np.nonzero(bad)[0]:
        for k, (a, b) in enumerate(_EDGES):
            xy6[e, 3 + k] = 0.5 * (xy[e, a] + xy[e, b])
    dset = set(mesh['dirichlet'].tolist())
    dir2 = sorted(dset | {m for (a, b), m in mid.items() if a in dset and b in dset})
    return dict(nn=nn + len(mid), tri6=tri6, xy6=xy6, dirichlet=np.array(dir2), n_curved=n_curved,
                n_fallback=n_fallback)


def _duffy(nq=6):
    x, w = np.polynomial.legendre.leggauss(nq)
    x = 0.5 * (x + 1); w = 0.5 * w
    P, W = [], []
    for xi, wi in zip(x, w):
        for xj, wj in zip(x, w):
            P.append((xi, xj * (1 - xi))); W.append(wi * wj * (1 - xi))
    return np.array(P), np.array(W)                 # weights sum to 1/2 (reference area)


def _p2_shape(xi, eta):
    L1, L2, L3 = 1 - xi - eta, xi, eta
    N = np.array([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1), 4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1])
    dL = np.array([[-1, -1], [1, 0], [0, 1]], dtype=float)
    dN = np.zeros((6, 2))
    for i in range(3):
        dN[i] = (4 * (L1, L2, L3)[i] - 1) * dL[i]
    for k, (a, b) in enumerate(_EDGES):
        La, Lb = (L1, L2, L3)[a], (L1, L2, L3)[b]
        dN[3 + k] = 4 * (La * dL[b] + Lb * dL[a])
    return N, dN


def assemble_p2(p2, rho=lambda x, y: 1.0 / (y * y), nq=6):
    tri6, xy6 = p2['tri6'], p2['xy6']; E = len(tri6)
    Ke = np.zeros((E, 6, 6)); Me = np.zeros((E, 6, 6))
    P, W = _duffy(nq)
    for (xi, eta), w in zip(P, W):
        N, dN = _p2_shape(xi, eta)
        Jm = np.einsum('eki,kj->eij', xy6, dN)          # d(x,y)/d(xi,eta)
        det = Jm[:, 0, 0] * Jm[:, 1, 1] - Jm[:, 0, 1] * Jm[:, 1, 0]
        if (det <= 0).any():
            raise RuntimeError('%d inverted P2 elements' % int((det <= 0).sum()))
        inv = np.stack([np.stack([Jm[:, 1, 1], -Jm[:, 0, 1]], -1), np.stack([-Jm[:, 1, 0], Jm[:, 0, 0]], -1)], 1) / det[:, None, None]
        G = np.einsum('kj,eji->eki', dN, inv)          # grad N_k in chart coordinates
        Ke += (w * det)[:, None, None] * np.einsum('eki,eli->ekl', G, G)
        xq = np.einsum('k,eki->ei', N, xy6)
        Me += (w * det * rho(xq[:, 0], xq[:, 1]))[:, None, None] * np.outer(N, N)[None]
    rows = np.repeat(tri6[:, :, None], 6, 2).ravel(); cols = np.repeat(tri6[:, None, :], 6, 1).ravel()
    nn = p2['nn']
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(nn, nn)).tocsr()
    M = sp.coo_matrix((Me.ravel(), (rows, cols)), shape=(nn, nn)).tocsr()
    return K, M


def assemble_p1(mesh):
    from bmfem import stiffness, mass
    tri, xy = mesh['tri'], mesh['xy']
    K = stiffness(tri, xy, mesh['nn'])
    M = mass(tri, xy, np.zeros(len(tri), dtype=int), np.zeros(len(tri)), mesh['nn'])
    return K, M


def restrict_free(K, M, nn, dirichlet):
    free = np.setdiff1d(np.arange(nn), dirichlet)
    return K[free][:, free].tocsc(), M[free][:, free].tocsc(), free


# ----------------------------------------------------------------------------
# eigenvalues by slicing, with an inertia completeness check
# ----------------------------------------------------------------------------
def inertia_below(K, M, sigma):
    """Number of eigenvalues of (K, M) below sigma: negative pivots of a symmetric-mode SuperLU
    factorisation of K - sigma M without pivoting (LDL^T-like; valid if no pivoting occurred)."""
    A = (K - sigma * M).tocsc()
    lu = spla.splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                   options=dict(SymmetricMode=True))
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return None                                   # pivoting occurred: no inertia statement
    d = lu.U.diagonal()
    return int(np.sum(d < 0))


def dirichlet_spectrum(K, M, lam_max, slice_size=250, check=True, log=print):
    """All eigenvalues of K u = lam M u below lam_max by shift-invert slices.

    The k eigenvalues nearest a shift form a contiguous interval, so consecutive windows cover the
    spectrum without gaps as long as each new window reaches back to the previous top value.  The
    shift is advanced so that most of each window is new; a window that does not reach back is
    repeated with a smaller step.  Completeness is checked by inertia at the end.
    """
    vals, sigma, prev_top, step = [], -0.01, None, None
    while True:
        v = np.sort(spla.eigsh(K, k=slice_size, M=M, sigma=sigma, which='LM', tol=1e-12,
                               return_eigenvectors=False))
        if prev_top is not None and v[0] > prev_top:
            sigma = prev_top + 0.5 * (sigma - prev_top)          # gap: step back and retry
            if log:
                log('  window above previous top, retrying at sigma=%.3f' % sigma)
            continue
        new = v if prev_top is None else v[v > prev_top]
        vals.extend(new.tolist())
        if log:
            log('  slice sigma=%9.3f: %d new values in [%.3f, %.3f]' % (sigma, len(new), v.min(), v.max()))
        prev_top = float(v.max()); half = 0.5 * (v.max() - v.min())
        if prev_top >= lam_max:
            break
        sigma = prev_top + 0.6 * half
    vals = np.sort(np.array(vals))
    allv = [vals[0]]                                  # merge near-duplicates from overlapping windows
    for x in vals[1:]:
        if abs(x - allv[-1]) > 1e-8 * max(1.0, abs(x)):
            allv.append(x)
    allv = np.array(allv)
    out = allv[allv <= lam_max]
    info = dict(n=int(len(out)))
    if check and len(out) < len(allv):
        shift = 0.5 * (allv[len(out) - 1] + allv[len(out)])     # inside a gap of the computed spectrum
        nu = inertia_below(K, M, float(shift))
        info.update(inertia=nu, complete=(nu == len(out)) if nu is not None else None, check_shift=float(shift))
    return out, info
