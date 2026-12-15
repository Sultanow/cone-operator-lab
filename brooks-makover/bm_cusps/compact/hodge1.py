"""One-form Hodge Laplacian on the compactified genus-3 surface (Sec. 6.1b), lowest-order finite element
exterior calculus: P1 0-forms, Whitney 1-forms, piecewise-constant 2-forms on the compact FEM mesh of
run_bm.py (S_Y plus the three caps), with the uniformised metric g = e^{2u} g_0 from the same Liouville solve.

Mixed formulation of Arnold, Falk and Winther (Acta Numerica 2006, Secs. 2 and 7): find (sigma, w) in V0 x V1 with
    <sigma, tau> - <d tau, w> = 0,     <d sigma, v> + <d w, d v> = lambda <w, v>.
In two dimensions the L^2 product of 1-forms is conformally invariant, so the Whitney mass matrix M1 is the
Euclidean one of each triangle's chart; the metric enters through the 0-form mass M0 (density rho_0 e^{2u}) and
the 2-form mass M2 (density 1 / (rho_0 e^{2u})). The discrete Hodge decomposition splits the spectrum into
  * harmonic forms (lambda = 0, multiplicity b_1),
  * exact forms d f: exactly the scalar P1 eigenvalues of K f = lambda M0 f (D0^T M1 D0 = K),
  * coexact forms: the eigenvalues of the mixed (Whitney, P0) 2-form Laplacian, an independent discretisation
    of the same scalar eigenvalues (on the smooth surface, Hodge star maps 2-forms to functions).
Also: the cellular nullity of the unweighted L1 = D0 D0^T + D1^T D1 of the same mesh and chi = V - E + F.

    python compact/hodge1.py --h 0.08              (from bm_cusps/; ~1 min)
    python compact/hodge1.py --h 0.10 0.08 0.06 0.05 --out compact/hodge1.json
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bmsurf import BMSurface, build_mesh                                   # noqa: E402
from bmfem import (stiffness, mass, lumped, restrict, curvature_source, solve_liouville,   # noqa: E402
                   element_areas, _QP, _QW)


def compact_metric(n, seed, h, L0, T_ext):
    """Exactly the compact branch of run_bm.py: mesh, curvature source, Liouville factor u."""
    surf = BMSurface.random(n, np.random.default_rng(seed))
    mesh = build_mesh(surf, h=h, L0=L0, T_ext=T_ext)
    nn, tag = mesh.nnodes, mesh.tag
    nB = mesh.nodes_Sbar()
    sel = tag != 1
    K0 = stiffness(mesh.tri[sel], mesh.xy[sel], nn)
    M0 = mass(mesh.tri[sel], mesh.xy[sel], mesh.kind[sel], mesh.rho_const[sel], nn)
    s0 = tag == 0
    M_sy = mass(mesh.tri[s0], mesh.xy[s0], mesh.kind[s0], mesh.rho_const[s0], nn)
    c = curvature_source(mesh, lumped(M_sy), nn)
    u_b, liou = solve_liouville(restrict(K0, nB), c[nB], lumped(M0)[nB])
    u = np.zeros(nn); u[nB] = u_b
    return surf, mesh, u, nB, liou


def complex_matrices(mesh, u, nB):
    sel = mesh.tag != 1
    loc = -np.ones(mesh.nnodes, dtype=int); loc[nB] = np.arange(len(nB))
    T = loc[mesh.tri[sel]]; XY = mesh.xy[sel]; kind = mesh.kind[sel]; rho = mesh.rho_const[sel]
    assert (T >= 0).all()
    V, F = len(nB), len(T)
    A = element_areas(XY)
    # local edges (0,1), (1,2), (2,0) of the ccw triangle; global edge (p, q) with p < q
    le = np.array([[0, 1], [1, 2], [2, 0]])
    pairs = np.sort(np.stack([T[:, le[:, 0]], T[:, le[:, 1]]], axis=2), axis=2).reshape(-1, 2)
    edges, eid = np.unique(pairs, axis=0, return_inverse=True)
    eid = eid.reshape(F, 3); E = len(edges)
    sgn = np.where(T[:, le[:, 0]] < T[:, le[:, 1]], 1.0, -1.0)            # local orientation vs global
    D0 = sp.coo_matrix((np.r_[-np.ones(E), np.ones(E)], (np.r_[np.arange(E), np.arange(E)],
                                                          np.r_[edges[:, 0], edges[:, 1]])), shape=(E, V)).tocsr()
    D1 = sp.coo_matrix((sgn.ravel(), (np.repeat(np.arange(F), 3), eid.ravel())), shape=(F, E)).tocsr()
    # gradients of barycentric coordinates and P1 mass moments on each triangle
    x, y = XY[:, :, 0], XY[:, :, 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / (2 * A)[:, None]
    cc = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / (2 * A)[:, None]
    G = b[:, :, None] * b[:, None, :] + cc[:, :, None] * cc[:, None, :]
    Ml = (A / 12)[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None]
    M1e = np.zeros((F, 3, 3))
    for a_, (i, j) in enumerate(le):                                        # W_ij = l_i grad l_j - l_j grad l_i
        for b_, (k, l) in enumerate(le):
            M1e[:, a_, b_] = (Ml[:, i, k] * G[:, j, l] - Ml[:, i, l] * G[:, j, k]
                              - Ml[:, j, k] * G[:, i, l] + Ml[:, j, l] * G[:, i, k])
    M1e *= sgn[:, :, None] * sgn[:, None, :]
    rows = np.repeat(eid[:, :, None], 3, axis=2).ravel(); cols = np.repeat(eid[:, None, :], 3, axis=1).ravel()
    M1 = sp.coo_matrix((M1e.ravel(), (rows, cols)), shape=(E, E)).tocsr()
    # 2-form mass: dof = integral over the triangle; |f dx^dy|_g^2 dA_g = f^2 / rho dx dy
    inv = np.zeros(F); uv = u[mesh.tri[sel]]
    for q, wq in zip(_QP, _QW):
        rq = np.where(kind == 0, 1.0 / (y @ q) ** 2, rho) * np.exp(2 * (uv @ q))
        inv += wq * A / rq
    M2 = sp.diags(inv / A ** 2).tocsr()
    nnB = mesh.nnodes
    M0 = restrict(mass(mesh.tri[sel], mesh.xy[sel], kind, rho, nnB, u), nB).tocsr()
    K = restrict(stiffness(mesh.tri[sel], mesh.xy[sel], nnB), nB).tocsr()
    rho_tri = np.zeros(F)                                   # metric area of each triangle (for a check)
    for q, wq in zip(_QP, _QW):
        rho_tri += wq * A * np.where(kind == 0, 1.0 / (y @ q) ** 2, rho) * np.exp(2 * (uv @ q))
    return dict(V=V, E=E, F=F, D0=D0, D1=D1, M0=M0, M1=M1, M2=M2, K=K, area_tri=rho_tri)


def shift_invert_on(Ablk, Bsub, n0, k, shift):
    """Eigenvalues of the block pencil (A, diag(0, Bsub)) nearest 'shift', via (A - shift B)^{-1} B restricted
    to the second block (size of Bsub)."""
    nb = Bsub.shape[0]
    Bfull = sp.block_diag([sp.csr_matrix((n0, n0)), Bsub]).tocsc()
    lu = spla.splu((Ablk - shift * Bfull).tocsc())

    def mv(yv):
        r = np.zeros(n0 + nb); r[n0:] = Bsub @ yv
        return lu.solve(r)[n0:]
    op = spla.LinearOperator((nb, nb), matvec=mv, dtype=float)
    mu, vec = spla.eigs(op, k=k, which='LM', tol=1e-12, maxiter=20000)
    lam = shift + 1.0 / mu
    o = np.argsort(lam.real)
    return lam.real[o], np.abs(lam.imag[o]).max(), vec[:, o].real


def run(h, n=7, seed=12, L0=1.0, T_ext=5.0, neig=60):
    t0 = time.time()
    surf, mesh, u, nB, liou = compact_metric(n, seed, h, L0, T_ext)
    C = complex_matrices(mesh, u, nB)
    D0, D1, M0, M1, M2, K = (C[k] for k in ('D0', 'D1', 'M0', 'M1', 'M2', 'K'))
    V, E, F = C['V'], C['E'], C['F']
    checks = dict(d1d0=float(abs(D1 @ D0).max()), faces_sum=float(np.abs(np.ones(F) @ D1).max()),
                  stiffness_identity=float(abs(D0.T @ M1 @ D0 - K).max() / abs(K).max()),
                  area_M0=float(M0.sum()), area_from_M2=float(np.sum(C['area_tri'] ** 2 * M2.diagonal())),
                  area_exact=4 * math.pi * (surf.g - 1))
    # cellular nullity of the unweighted L1 = D0 D0^T + D1^T D1 (combinatorial, same mesh)
    L1 = (D0 @ D0.T + D1.T @ D1).tocsc()
    z = np.sort(spla.eigsh(L1, k=12, sigma=-1e-3, which='LM', return_eigenvectors=False))
    b1_cell = int(np.sum(z < 1e-8))
    # scalar P1 spectrum (as run_bm, consistent M0)
    lam0 = np.sort(spla.eigsh(K.tocsc(), k=neig // 2 + 6, M=M0.tocsc(), sigma=-0.02, which='LM',
                              return_eigenvectors=False))
    # mixed 2-form Laplacian (sigma in V1, w in V2): [[M1, -D1^T M2], [M2 D1, 0]] vs diag(0, M2)
    A2 = sp.bmat([[M1, -D1.T @ M2], [M2 @ D1, None]]).tocsc()
    lam2, im2, _ = shift_invert_on(A2, M2, E, neig // 2 + 6, -0.1)
    # full 1-form Hodge Laplacian (sigma in V0, w in V1): [[M0, -D0^T M1], [M1 D0, D1^T M2 D1]] vs diag(0, M1)
    A1 = sp.bmat([[M0, -D0.T @ M1], [M1 @ D0, D1.T @ M2 @ D1]]).tocsc()
    lam1, im1, W = shift_invert_on(A1, M1, V, neig, -0.1)
    curlfrac = np.array([(w @ (D1.T @ (M2 @ (D1 @ w)))) / max(l * (w @ (M1 @ w)), 1e-300) for l, w in zip(lam1, W.T)])
    harm = lam1 < 1e-8
    exact = (~harm) & (curlfrac < 0.5); coex = (~harm) & (curlfrac >= 0.5)
    return dict(h=h, n=n, seed=seed, L0=L0, T_ext=T_ext, V=V, E=E, F=F, chi=V - E + F, genus=int(surf.g),
                liouville_residual=float(liou['residual']), checks=checks,
                b1_cellular_nullity=b1_cell, L1_lowest=z.tolist(),
                b1_hodge_nullity=int(harm.sum()), lambda1_forms=lam1.tolist(), max_imag=float(max(im1, im2)),
                curl_fraction=curlfrac.tolist(), exact=lam1[exact].tolist(), coexact=lam1[coex].tolist(),
                scalar_P1=lam0.tolist(), two_form_mixed=lam2.tolist(), seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', type=float, nargs='+', default=[0.08])
    ap.add_argument('--neig', type=int, default=60)
    ap.add_argument('--out')
    a = ap.parse_args()
    res = []
    for h in a.h:
        r = run(h, neig=a.neig); res.append(r)
        ex = np.array(r['exact']); co = np.array(r['coexact']); s = np.array(r['scalar_P1'])[1:]; t = np.array(r['two_form_mixed'])[1:]
        m = min(len(ex), len(co), 8)
        print('h=%.3f  V=%d E=%d F=%d chi=%d | b1: cellular %d, Hodge %d | d1d0=%.0e  D0^T M1 D0-K=%.0e | area M0 %.5f, M2 %.5f (8pi %.5f)'
              % (h, r['V'], r['E'], r['F'], r['chi'], r['b1_cellular_nullity'], r['b1_hodge_nullity'], r['checks']['d1d0'],
                 r['checks']['stiffness_identity'], r['checks']['area_M0'], r['checks']['area_from_M2'], r['checks']['area_exact']))
        print('   exact  :', np.round(ex[:m], 6), ' max|exact - P1| = %.1e' % np.abs(ex[:m] - s[:m]).max())
        print('   coexact:', np.round(co[:m], 6), ' max|coexact - 2-form| = %.1e' % np.abs(co[:m] - t[:m]).max())
        print('   (%.0f s)' % r['seconds'], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
