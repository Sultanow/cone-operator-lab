"""Flip-safe optimisation of a triangulated sphere: symmetric Dirichlet energy + orientation barrier, L-BFGS."""
import numpy as np

def mobius_center(X, idx, steps=200):
    for _ in range(steps):
        c = X[idx].mean(0)
        if np.linalg.norm(c) < 1e-6: break
        a = 0.5 * c
        d = X - a; nrm2 = (d * d).sum(1)
        X = ((1 - a @ a) * d - nrm2[:, None] * a) / (1 - 2 * X @ a + (a @ a))[:, None]
        X /= np.linalg.norm(X, axis=1)[:, None]
    return X

def orient(X, F):
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    return np.einsum('ij,ij->i', np.cross(b - a, c - a), a + b + c)

def energy_grad(X, F, Rinv, A, sgn):
    x0, x1, x2 = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    Em = np.stack([x1 - x0, x2 - x0], 2)                # (f,3,2)
    J = Em @ Rinv                                       # (f,3,2)
    G = np.transpose(J, (0, 2, 1)) @ J                  # (f,2,2)
    d = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] ** 2
    tr = G[:, 0, 0] + G[:, 1, 1]
    if np.any(d <= 1e-30) or np.any(orient(X, F) * sgn <= 0):
        return np.inf, None
    E = (A * tr * (1 + 1 / d)).sum()
    Ginv = np.stack([np.stack([G[:, 1, 1], -G[:, 0, 1]], 1), np.stack([-G[:, 1, 0], G[:, 0, 0]], 1)], 1) / d[:, None, None]
    dJ = 2 * A[:, None, None] * (J * (1 + 1 / d)[:, None, None] - (tr / d)[:, None, None] * (J @ Ginv))
    dEm = dJ @ np.transpose(Rinv, (0, 2, 1))
    g = np.zeros_like(X)
    np.add.at(g, F[:, 1], dEm[:, :, 0]); np.add.at(g, F[:, 2], dEm[:, :, 1])
    np.add.at(g, F[:, 0], -dEm[:, :, 0] - dEm[:, :, 1])
    return E, g

def optimize(X, F, ref_tris, A, free, iters=3000, verbose=True):
    """ref_tris: (f,3,2) reference 2D triangles; A: reference areas; free: bool mask of movable vertices."""
    R = np.stack([ref_tris[:, 1] - ref_tris[:, 0], ref_tris[:, 2] - ref_tris[:, 0]], 2)  # (f,2,2)
    Rinv = np.linalg.inv(R)
    sgn = np.sign(np.median(orient(X, F)))
    E, g = energy_grad(X, F, Rinv, A, sgn); assert np.isfinite(E)
    step = 1e-6
    for it in range(iters):
        g = g - (g * X).sum(1)[:, None] * X           # tangential
        g[~free] = 0
        gn = (g * g).sum()
        while True:
            Xn = X - step * g; Xn /= np.linalg.norm(Xn, axis=1)[:, None]
            En, gnew = energy_grad(Xn, F, Rinv, A, sgn)
            if En <= E - 1e-4 * step * gn:
                break
            step *= 0.5
            if step < 1e-16:
                return X
        X, E, g = Xn, En, gnew
        step *= 1.6
        if verbose and it % 500 == 0:
            print(f'  it {it:5d}  E={E:.6g}  step={step:.2e}')
    return X


def orient_barrier(X, F, w):
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    s = a + b + c
    n = np.cross(b - a, c - a)
    o = (n * s).sum(1)
    if np.any(o <= 0):
        return np.inf, None
    E = -(w * np.log(o)).sum()
    k = (-w / o)[:, None]
    g = np.zeros_like(X)
    np.add.at(g, F[:, 0], k * (np.cross(s, c - b) + n))
    np.add.at(g, F[:, 1], k * (np.cross(s, a - c) + n))
    np.add.at(g, F[:, 2], k * (np.cross(s, b - a) + n))
    return E, g


def lbfgs_sphere(X, F, ref_tris, A, free, iters=4000, m=12, verbose=True, extra=None, barrier_w=None):
    """L-BFGS on Y (X = Y/|Y|) with flip/degeneracy rejection by backtracking.
    extra(X) -> (E, grad) optional additional energy on X."""
    R = np.stack([ref_tris[:, 1] - ref_tris[:, 0], ref_tris[:, 2] - ref_tris[:, 0]], 2)
    Rinv = np.linalg.inv(R)
    sgn = np.sign(np.median(orient(X, F)))
    fr = np.where(free)[0]

    def fg(Y):
        nr = np.linalg.norm(Y, axis=1)
        Xs = Y / nr[:, None]
        E, g = energy_grad(Xs, F, Rinv, A, sgn)
        if not np.isfinite(E):
            return np.inf, None, Xs
        if extra is not None:
            E2, g2 = extra(Xs); E += E2; g = g + g2
        if barrier_w is not None:
            Fb = F if sgn > 0 else F[:, [0, 2, 1]]
            E3, g3 = orient_barrier(Xs, Fb, barrier_w)
            if not np.isfinite(E3):
                return np.inf, None, Xs
            E += E3; g = g + g3
        g = (g - (g * Xs).sum(1)[:, None] * Xs) / nr[:, None]
        E += 10.0 * ((nr[fr] ** 2 - 1) ** 2).sum()
        g[fr] += 40.0 * ((nr[fr] ** 2 - 1))[:, None] * Y[fr]
        G = np.zeros_like(g); G[fr] = g[fr]
        return E, G, Xs

    Y = X.copy()
    E, g, _ = fg(Y); assert np.isfinite(E)
    S, Yh = [], []
    for it in range(iters):
        q = g.ravel().copy(); al = []
        for s, y in reversed(list(zip(S, Yh))):
            rho = 1 / (y @ s); a = rho * (s @ q); q -= a * y; al.append((rho, a))
        if S:
            q *= (S[-1] @ Yh[-1]) / (Yh[-1] @ Yh[-1])
        for (s, y), (rho, a) in zip(zip(S, Yh), reversed(al)):
            b = rho * (y @ q); q += s * (a - b)
        d = -q.reshape(Y.shape)
        if (d.ravel() @ g.ravel()) >= 0:
            d = -g; S, Yh = [], []
        t = 1.0 if S else 1e-3 / max(np.abs(g).max(), 1e-12)
        gd = d.ravel() @ g.ravel()
        ok = False
        for _ in range(60):
            Yn = Y + t * d
            En, gn, _ = fg(Yn)
            if np.isfinite(En) and En <= E + 1e-4 * t * gd:
                ok = True; break
            t *= 0.5
        if not ok:
            if verbose: print('  line search failed at', it, 'gd', gd, 'E', E, 'En', En, 't', t, '|d|', np.abs(d).max())
            break
        s = (Yn - Y).ravel(); yv = (gn - g).ravel()
        if s @ yv > 1e-12:
            S.append(s); Yh.append(yv)
            if len(S) > m: S.pop(0); Yh.pop(0)
        if abs(E - En) < 1e-13 * abs(E) and it > 200:
            Y, E, g = Yn, En, gn
            if verbose: print('  converged at', it)
            break
        Y, E, g = Yn, En, gn
        if verbose and it % 200 == 0:
            print(f'  it {it:5d}  E={E:.6g} t={t:.2e}')
    return Y / np.linalg.norm(Y, axis=1)[:, None]
