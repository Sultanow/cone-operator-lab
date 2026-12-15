"""Mesh embeddings of the three cusp neighbourhoods of the worked example (Sec. 2.3, Fig. 4).

Each cusp neighbourhood {1 <= y <= k} (horocycle length k/y from k down to 1, truncated at y = k as in
Sec. 3.1) is triangulated with edges of about 0.1 hyperbolic length. Every edge, and every vertex pair
across an edge ("bend spring"), gets its exact hyperbolic distance in the upper half-plane as target
length. Vertices are moved by L-BFGS on a Hookean spring energy plus short-range repulsion, the
mesh-embedding method of Lander et al. (arXiv:2609.06766, p. 4), started from a flat-annulus /
pseudosphere layout; a final pass keeps the bend springs at weight 0.05.

    python cusp_mesh_embedding.py          # ~5 min; writes the PNG, an NPZ and one OBJ per cusp
Requirements: numpy, scipy, matplotlib.
"""
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

HERE = Path(__file__).resolve().parent
H = 0.10                                                   # target hyperbolic edge length
COL = {24: '#2F64AD', 14: '#D9822B', 4: '#3A9148'}         # cusp colours of Figs. 2 and 3


def annulus(k, ymax, h):
    """Cusp neighbourhood {1 <= y <= ymax} of width k (x mod k), rows equally spaced in t = log y."""
    J = max(1, math.ceil(math.log(ymax) / h)); dt = math.log(ymax) / J
    rows, xs, ys = [], [], []
    for j in range(J + 1):
        y = math.exp(j * dt); m = max(8, round(k / (y * h))); off = 0.5 * (j % 2)
        rows.append(list(range(len(xs), len(xs) + m)))
        xs += [((i + off) * k / m) % k for i in range(m)]; ys += [y] * m
    xs, ys = np.array(xs), np.array(ys)
    tris = []
    for a, b in zip(rows[:-1], rows[1:]):                  # zipper triangulation between two rings
        ta, tb = (xs[a] / k) % 1.0, (xs[b] / k) % 1.0
        oa, ob = np.argsort(ta), np.argsort(tb)
        A, B, TA, TB = [a[i] for i in oa], [b[i] for i in ob], ta[oa], tb[ob]
        i = j = 0; na, nb = len(A), len(B)
        while i < na or j < nb:
            nxa = TA[(i + 1) % na] + ((i + 1) // na); nxb = TB[(j + 1) % nb] + ((j + 1) // nb)
            if j >= nb or (i < na and nxa <= nxb):
                tris.append((A[i % na], A[(i + 1) % na], B[j % nb])); i += 1
            else:
                tris.append((A[i % na], B[(j + 1) % nb], B[j % nb])); j += 1
    tris = np.array(tris)
    E = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    return xs, ys, tris, E, hdist(xs, ys, E, k)


def hdist(xs, ys, P, k):
    """Exact hyperbolic distance in the upper half-plane (x periodic with period k)."""
    dx = np.abs(xs[P[:, 0]] - xs[P[:, 1]]); dx = np.minimum(dx, k - dx)
    return np.arccosh(1 + (dx ** 2 + (ys[P[:, 0]] - ys[P[:, 1]]) ** 2) / (2 * ys[P[:, 0]] * ys[P[:, 1]]))


def bend_pairs(tris):
    opp = defaultdict(list)
    for t in tris:
        for a, b, c in ((t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])):
            opp[(min(a, b), max(a, b))].append(c)
    return np.array([v for v in opp.values() if len(v) == 2])


def initial(xs, ys, k, rng):
    """Surface of revolution with the true ring radii k/(2 pi y): pseudosphere where possible, flat otherwise."""
    t = np.log(ys); R = k * np.exp(-t) / (2 * np.pi)
    tu = np.unique(t); Ru = k * np.exp(-tu) / (2 * np.pi)
    dz = np.sqrt(np.clip(1 - Ru ** 2, 0, None)) * np.gradient(tu)
    z = np.interp(t, tu, np.concatenate([[0], np.cumsum(0.5 * (dz[1:] + dz[:-1]))]))
    th = 2 * np.pi * xs / k
    X = np.c_[R * np.cos(th), R * np.sin(th), z]
    return X + 0.02 * rng.standard_normal(X.shape) * np.minimum(R, 1)[:, None]


def relax(X0, E, L, wscale, rounds, iters=2000, rc_frac=0.6, crep=1.0):
    """L-BFGS on sum w (|x_i - x_j| - L_ij)^2 / 2 plus a short-range repulsion between non-adjacent vertices."""
    adj = set(map(tuple, E)); w = wscale / L ** 2; rc = rc_frac * np.median(L); wm = np.median(1.0 / L ** 2)
    X = X0.copy()
    for _ in range(rounds):
        P = np.array([p for p in cKDTree(X).query_pairs(2.5 * rc) if p not in adj] or [(0, 0)])

        def f(v):
            Y = v.reshape(-1, 3); g = np.zeros_like(Y)
            d = Y[E[:, 0]] - Y[E[:, 1]]; n = np.linalg.norm(d, axis=1); r = n - L
            en = 0.5 * np.sum(w * r ** 2); c = (w * r / np.maximum(n, 1e-12))[:, None] * d
            np.add.at(g, E[:, 0], c); np.add.at(g, E[:, 1], -c)
            dp = Y[P[:, 0]] - Y[P[:, 1]]; npn = np.linalg.norm(dp, axis=1); viol = np.clip(rc - npn, 0, None)
            en += crep * 0.5 * np.sum((viol / rc) ** 2) * wm * rc ** 2
            cp = (-crep * wm * viol / np.maximum(npn, 1e-12))[:, None] * dp
            np.add.at(g, P[:, 0], cp); np.add.at(g, P[:, 1], -cp)
            return en, g.ravel()
        X = minimize(f, X.ravel(), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=iters, maxcor=20, gtol=1e-12, ftol=1e-16)).x.reshape(-1, 3)
    return X


def dihedral_median(X, tris):
    nrm = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    own = defaultdict(list)
    for i, t in enumerate(tris):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            own[(min(a, b), max(a, b))].append(i)
    pr = np.array([v for v in own.values() if len(v) == 2])
    return float(np.median(np.degrees(np.arccos(np.clip(np.abs(np.sum(nrm[pr[:, 0]] * nrm[pr[:, 1]], axis=1)), 0, 1)))))


def embed(k):
    xs, ys, tris, E, L = annulus(k, float(k), H)
    B = bend_pairs(tris); LB = hdist(xs, ys, B, k)
    EE, LL = np.vstack([E, B]), np.r_[L, LB]
    X = relax(initial(xs, ys, k, np.random.default_rng(11)), EE, LL, np.ones(len(LL)), rounds=20 if k == 24 else 12)
    X = relax(X, EE, LL, np.r_[np.ones(len(L)), 0.05 * np.ones(len(LB))], rounds=10 if k == 24 else 6)
    rel = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) / L - 1
    print(f'k={k:2d}: {len(xs)} vertices, {len(tris)} triangles; edge-length error rms {np.sqrt(np.mean(rel ** 2)):.1e}, '
          f'max {np.abs(rel).max():.1e}; median dihedral {dihedral_median(X, tris):.1f} deg', flush=True)
    return dict(xs=xs, ys=ys, tris=tris, X=X, rel=rel)


def centred(X, ys):
    c0, c1 = X[ys == ys.min()].mean(0), X[ys == ys.max()].mean(0)
    ax = (c1 - c0) / np.linalg.norm(c1 - c0)
    e1 = np.cross(ax, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    Q = X - c0
    return np.c_[Q @ e1, Q @ e2, Q @ ax]


def ring(Xc, xs, ys, yval):
    yu = np.unique(ys); idx = np.where(ys == yu[np.argmin(np.abs(yu - yval))])[0]
    idx = idx[np.argsort(xs[idx])]; P = Xc[np.r_[idx, idx[:1]]]
    return np.stack([P[:-1], P[1:]], axis=1)


def ruffle(d, k):
    out = []
    for y in np.unique(d['ys']):
        Q = d['X'][d['ys'] == y]; Q = Q - Q.mean(0)
        nv = np.linalg.eigh(Q.T @ Q)[1][:, 0]
        out.append((k / y, np.sqrt(np.mean((Q @ nv) ** 2)) / np.linalg.norm(Q - np.outer(Q @ nv, nv), axis=1).mean()))
    return np.array(out)


def figure(emb, path):
    plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    light = np.array([0.35, -0.55, 0.76]); light /= np.linalg.norm(light)
    fig = plt.figure(figsize=(7.2, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.05, 0.8], wspace=0.0, left=0.0, right=0.70, bottom=0.03, top=0.90)
    for i, k in enumerate((24, 14, 4)):
        d = emb[k]; Xc = centred(d['X'], d['ys']); V = Xc[d['tris']]
        ax = fig.add_subplot(gs[0, i], projection='3d'); ax.computed_zorder = False
        nrm = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        sh = 0.40 + 0.60 * np.abs(nrm @ light)
        fc = np.clip(np.array(to_rgb(COL[k]))[None, :] * sh[:, None] + 0.12 * (1 - sh[:, None]), 0, 1)
        ax.add_collection3d(Poly3DCollection(V, facecolors=fc, edgecolors=np.clip(fc * 0.72, 0, 1), linewidths=0.08, zorder=1))
        if k / (2 * np.pi) >= 1:
            ax.add_collection3d(Line3DCollection(ring(Xc, d['xs'], d['ys'], k / (2 * np.pi)), colors='k', linewidths=1.0,
                                                 linestyles=(0, (3, 2)), zorder=3))
        ax.add_collection3d(Line3DCollection(ring(Xc, d['xs'], d['ys'], d['ys'].max()), colors='#C62828', linewidths=1.1, zorder=3))
        lo, hi = Xc.min(0), Xc.max(0); c = 0.5 * (lo + hi); half = 0.5 * (hi - lo).max()
        ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half); ax.set_zlim(c[2] - half, c[2] + half)
        ax.set_box_aspect((1, 1, 1), zoom=1.3 if k != 4 else 1.15); ax.view_init(elev=32, azim=-42); ax.set_axis_off()
        ax.set_title(f'k = {k}', y=1.02)
        ax.text2D(0.04, 0.98, 'abc'[i], transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')
    ax = fig.add_axes([0.785, 0.19, 0.205, 0.72])
    for k, mk in ((24, 'o'), (14, 's'), (4, '^')):
        r = ruffle(emb[k], k)
        ax.plot(r[:, 0], r[:, 1], marker=mk, ms=2.8, lw=0.9, color=COL[k], label=f'k = {k}')
    ax.axvline(2 * np.pi, color='k', lw=0.9, ls=(0, (3, 2)))
    ax.set_xscale('log'); ax.set_xticks([1, 2, 2 * np.pi, 10, 24]); ax.set_xticklabels(['1', '2', '2π', '10', '24'])
    ax.minorticks_off(); ax.set_xlabel('horocycle length k/y'); ax.set_ylabel('ruffle amplitude')
    ax.legend(frameon=False, loc='upper left', handlelength=1.4); ax.margins(0.04)
    ax.text(-0.38, 1.02, 'd', transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')
    fig.savefig(path); plt.close(fig)


if __name__ == '__main__':
    emb = {k: embed(k) for k in (24, 14, 4)}
    np.savez(HERE / 'cusp_mesh_embedding.npz', **{f'{key}_{k}': v for k, d in emb.items() for key, v in d.items()})
    for k, d in emb.items():                                   # meshes for rendering or 3D printing
        with open(HERE / f'cusp_k{k}.obj', 'w') as fh:
            fh.writelines('v %.6f %.6f %.6f\n' % tuple(p) for p in d['X'])
            fh.writelines('f %d %d %d\n' % tuple(t + 1) for t in d['tris'])
    figure(emb, HERE / 'cusp_neighbourhoods_mesh_embedding.png')
