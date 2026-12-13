"""Stage 3: spherical layout. Tutte map -> inverse stereographic -> Moebius centring ->
flip-free L-BFGS on a symmetric Dirichlet energy whose reference metric gives every corner
at a cusp of combinatorial length k the angle 2*pi/k (cusp neighbourhoods become round disks)."""
import numpy as np, pickle, sys
from bm_mesh import build, vertex_adjacency
from sphere_opt import lbfgs_sphere, orient, mobius_center
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
T = pickle.load(open('tutte.pkl', 'rb'))
Sc = T['S']; D = Sc['D']; DR = Sc['DR']; M = D['M']
allf, nTot, pos2, outer = T['allf'], T['nTot'], T['pos2'], T['outer']
# cap the outer hole too -> closed sphere triangulation
c_out = nTot; nTot += 1; n = len(outer)
F = np.vstack([allf, np.array([[outer[(i + 1) % n], outer[i], c_out] for i in range(n)])])
cones = dict(T['cones']); cones[c_out] = outer
kname = {}
for k, L in T['cusp_rim'].items():
    for c, LL in cones.items():
        if LL == L: kname[c] = ('cusp', k)
for j, H in enumerate(T['cut_holes']):
    for c, LL in cones.items():
        if LL == H: kname[c] = ('cut', j)
cone_set = set(cones)
bw = np.array([1e-3 if (set(f) & cone_set) else 1e-5 for f in F])
orig = np.arange(nTot)
for cyc, dup in Sc['cuts']:
    for v, w in zip(cyc, dup): orig[w] = v
# reference metric
D0 = build(M)
inv = [dict() for _ in range(14)]
for (t, b, c), v in D['local'].items(): inv[t][v] = (b, c)
face_tri = {frozenset(f): i // (M * M) for i, f in enumerate(D0['faces'])}
corner_xy = np.array([[0, 0], [M, 0], [M / 2, M * np.sqrt(3) / 2]])
u_ang = np.array([0, 2 * np.pi / 3, 4 * np.pi / 3])
corner_cusp = {(t, kk): D['k_of'][D['local'][(t, b, c)]] for t in range(14) for kk, (b, c) in enumerate([(0, 0), (M, 0), (0, M)])}
R_CUSP = {24: 0.34, 14: 0.27, 4: 0.18}; R_CUT = 0.12
def gk(rho, k, G):
    Gk = G * (k / 14) ** 0.15
    return R_CUSP[k] + (rho - DR) * (Gk - R_CUSP[k]) / (M / 2 - DR)
def build_ref(G):
    ref = np.zeros((len(F), 3, 2)); A = np.zeros(len(F))
    for i, f in enumerate(F):
        cs = set(f) & cone_set
        if cs:
            c = cs.pop(); t_, k = kname[c]
            rr = R_CUSP[k] if t_ == 'cusp' else R_CUT; mm = len(cones[c])
            e = 2 * np.sin(rr) * np.sin(np.pi / mm); h = np.sin(rr) * np.cos(np.pi / mm)
            ref[i] = [[0, 0], [e, 0], [e / 2, h]]; A[i] = 0.5 * e * h; continue
        of = [orig[v] for v in f]
        t = face_tri[frozenset(of)]
        P = np.array([inv[t][v][0] * np.array([1, 0]) + inv[t][v][1] * np.array([0.5, np.sqrt(3) / 2]) for v in of], float)
        kap = int(np.argmin(np.linalg.norm(corner_xy - P.mean(0), axis=1)))
        k = corner_cusp[(t, kap)]
        d = P - corner_xy[kap]
        rho = np.linalg.norm(d, axis=1)
        th = (np.arctan2(d[:, 1], d[:, 0]) - u_ang[kap]) % (2 * np.pi)
        th = np.where(th > np.pi, th - 2 * np.pi, th)
        thp = th * (6.0 / k); rp = gk(rho, k, G)
        Q = np.stack([rp * np.cos(thp), rp * np.sin(thp)], 1); ref[i] = Q
        A[i] = 0.5 * ((Q[1, 0] - Q[0, 0]) * (Q[2, 1] - Q[0, 1]) - (Q[1, 1] - Q[0, 1]) * (Q[2, 0] - Q[0, 0]))
    assert (A > 0).all()
    return ref, A
G = 1.0
for _ in range(25):
    ref, A = build_ref(G); G *= (4 * np.pi / A.sum()) ** 0.5
ref, A = build_ref(G)
# initial map: Tutte -> inverse stereographic -> Moebius centring
x, y = pos2[:, 0], pos2[:, 1]; r2 = x * x + y * y
X = np.zeros((nTot, 3)); X[:len(pos2)] = np.stack([2 * x, 2 * y, r2 - 1], 1) / (r2 + 1)[:, None]
X[c_out] = (0, 0, 1)
X = mobius_center(X, np.unique(F))
free = np.zeros(nTot, bool); free[np.unique(F)] = True
X = lbfgs_sphere(X, F, ref, A, free, iters=ITERS, barrier_w=bw)
o = orient(X, F); print('flips', int((o * np.sign(np.median(o)) <= 0).sum()))
for c, L in cones.items():
    dd = np.arccos(np.clip(X[L] @ X[c], -1, 1))
    print(kname[c], np.round(X[c], 2), 'rim %.3f sd %.3f' % (dd.mean(), dd.std()))
pickle.dump(dict(T=T, F=F, X=X, cones=cones, kname=kname, nTot=nTot, ref=ref, A=A, bw=bw, orig=orig,
                 R_CUSP=R_CUSP, R_CUT=R_CUT), open('layout.pkl', 'wb'))
