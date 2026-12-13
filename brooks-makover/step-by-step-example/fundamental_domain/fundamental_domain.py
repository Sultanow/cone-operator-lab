"""Exact fundamental domain of the Brooks-Makover surface (n = 7, seed = 12) in the Poincare disk.

Conventions follow bm_cusps/bmsurf.py: triangle v is the standard ideal triangle T = (0, 1, inf);
side 0 = 0->1, side 1 = 1->inf, side 2 = inf->0; dart 3v+s = side s = corner s, whose ideal vertex is
(1, inf, 0)[s].  Gluings are zero-shear: the neighbour across side s is the mirror image of T in that
side, so every gluing is a Moebius map fixed by three ideal points.

The 14 triangles are developed along a spanning tree of the ribbon graph into an ideal 16-gon; the 8
remaining side pairs generate pi_1 (free of rank 2g + V - 1 = 8).  Everything drawn is exact
(conformal model of H^2): canonical horoballs (height >= 1), truncation horocycles y = k/L0, the 21
ideal edges and the two shortest closed geodesics (trace 3).

    python fundamental_domain.py      ->  genus3_fundamental_domain.pdf / .png

Panel (b) unrolls the cusp neighbourhood {x in R/kZ, y >= 1} by u = (x - k/2) exp(-t), t = log y.  Since
du dt = exp(-t) dx dt = y^-2 dx dy, areas are exact; widths are exact horocycle lengths k/y.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Circle
import matplotlib.patheffects as pe

N_TRI = 14
TAU_PAIRS = [(0, 29), (1, 6), (2, 4), (3, 17), (5, 21), (7, 15), (8, 23), (9, 14), (10, 27), (11, 33),
             (12, 41), (13, 39), (16, 35), (18, 32), (19, 30), (20, 37), (22, 36), (24, 31), (25, 38),
             (26, 34), (28, 40)]
L0 = 1.0
INF = None
P = [0j, 1 + 0j, INF]                 # ideal vertices of T, side s runs P[s] -> P[s+1]
R = [0.5 + 0j, 2 + 0j, -1 + 0j]        # mirror image of the vertex opposite side s, across side s
MID = [0.5 + 0.5j, 1 + 1j, 1j]         # tangency point of the height-1 horocycles on side s
CENTRE = 0.5 + 0.5j * np.sqrt(3)       # symmetric centre of T
CUSP_COL = {24: '#2161a8', 14: '#db7821', 4: '#2e9452'}
HORO_FILL = {24: '#c9d9ee', 14: '#f6dcc1', 4: '#cbe8d4'}
TAIL_FILL = {24: '#e8eff8', 14: '#fbefe2', 4: '#e6f4ea'}


# ------------------------------------------------------------------ Moebius utilities
def hom(z):
    return np.array([1.0, 0.0], complex) if z is None else np.array([z, 1.0], complex)


def apply(M, z):
    v = M @ hom(z)
    return None if abs(v[1]) < 1e-14 * max(1.0, abs(v[0])) else v[0] / v[1]


def from_std(w):
    """Moebius map sending (0, 1, inf) to w = (w0, w1, w2)."""
    W0, W1, W2 = (hom(x) for x in w)
    lam = np.linalg.solve(np.stack([W2, W0], 1), W1)
    return np.stack([lam[0] * W2, lam[1] * W0], 1)


def from3(z, w):
    return from_std(w) @ np.linalg.inv(from_std(z))


def normalised(M):
    return M / np.sqrt(np.linalg.det(M))


def A_glue(s, sp):
    """Chart change: neighbour glued with its side sp to side s of T, in T's chart (zero shear)."""
    return from3((P[sp], P[(sp + 1) % 3], P[(sp + 2) % 3]), (P[(s + 1) % 3], P[s], R[s]))


# ------------------------------------------------------------------ combinatorics
tau = [-1] * (3 * N_TRI)
for a, b in TAU_PAIRS:
    tau[a], tau[b] = b, a
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    parent[find(a)] = find(b)
for a, b in TAU_PAIRS:                 # corner identifications induced by the side gluings
    v, s = divmod(a, 3); w, sp = divmod(b, 3)
    union((v, s), (w, (sp - 1) % 3))   # P[s+1] of v  ~  P[sp] of w
    union((v, (s - 1) % 3), (w, sp))   # P[s]   of v  ~  P[sp+1] of w
classes = {}
for v in range(N_TRI):
    for s in range(3):
        classes.setdefault(find((v, s)), []).append((v, s))
k_of_corner = {c: len(m) for m in classes.values() for c in m}
assert sorted(len(m) for m in classes.values()) == [4, 14, 24]

# spanning tree of the ribbon graph (13 of the 21 edges).  It contains one edge of each double edge,
# so that both trace-3 geodesics appear as single arcs; among ~4000 such trees it minimises the
# hyperbolic radius of the smallest disk containing the 14 triangle centres (layout_search.py).
TREE = [(1, 6), (3, 17), (5, 21), (7, 15), (9, 14), (10, 27), (11, 33), (12, 41), (16, 35), (18, 32),
        (24, 31), (25, 38), (26, 34)]
CENTRE_SHIFT = None      # disk automorphism applied after developing; computed below (minimax centre)
ROTATE = 0.0             # final rotation (radians)
edges = [(a, b, a // 3, b // 3) for a, b in TAU_PAIRS]
doubles = [e for e in edges if sum(frozenset((f[2], f[3])) == frozenset((e[2], e[3])) for f in edges) == 2]
tree = [e for e in edges if (e[0], e[1]) in TREE]
nontree = [e for e in edges if (e[0], e[1]) not in TREE]
assert len(tree) == N_TRI - 1 and len(nontree) == 8

# ------------------------------------------------------------------ development
g = {0: from_std([np.exp(1j * (np.pi / 2 + 2 * np.pi * j / 3)) for j in range(3)])}
adj = {v: [] for v in range(N_TRI)}
for a, b, v, w in tree:
    adj[v].append((a, b, w)); adj[w].append((b, a, v))
queue = [0]
while queue:
    v = queue.pop(0)
    for a, b, w in adj[v]:
        if w not in g:
            g[w] = g[v] @ A_glue(a % 3, b % 3)
            queue.append(w)

def hyperboloid(z):
    z = np.atleast_1d(z); r2 = np.abs(z) ** 2
    return np.stack([1 + r2, 2 * z.real, 2 * z.imag], -1) / (1 - r2)[..., None]


def minimax_centre(c):
    """Centre of the smallest hyperbolic disk containing the points c (Nelder-Mead on the max distance)."""
    from scipy.optimize import minimize
    X = hyperboloid(c)
    def obj(q):
        z = q[0] + 1j * q[1]
        if abs(z) >= 0.999:
            return 1e9
        Q = hyperboloid(z)[0]
        return np.max(np.arccosh(np.maximum(X[:, 0] * Q[0] - X[:, 1] * Q[1] - X[:, 2] * Q[2], 1)))
    r = min((minimize(obj, st, method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-9, maxiter=2000))
             for st in (np.zeros(2), np.array([np.mean(c).real, np.mean(c).imag]))), key=lambda r: r.fun)
    return r.x[0] + 1j * r.x[1], r.fun

centres0 = np.array([apply(g[v], CENTRE) for v in range(N_TRI)])
p0, RADIUS = minimax_centre(centres0)
SHIFT = np.array([[np.exp(0.5j * ROTATE), 0], [0, np.exp(-0.5j * ROTATE)]]) @ np.array([[1, -p0], [-np.conj(p0), 1]])
g = {v: SHIFT @ g[v] for v in g}
print('minimax radius of the triangle centres: %.4f' % RADIUS)
vert = {v: [apply(g[v], p) for p in P] for v in range(N_TRI)}
for v in range(N_TRI):
    assert all(abs(abs(z) - 1) < 1e-9 for z in vert[v])

# boundary of the domain and side pairings
pairings = []
for a, b, v, w in nontree:
    gam = normalised(g[v] @ A_glue(a % 3, b % 3) @ np.linalg.inv(g[w]))
    s, sp = a % 3, b % 3
    # gam maps side sp of w onto side s of v with reversed orientation
    assert abs(apply(gam, vert[w][sp]) - vert[v][(s + 1) % 3]) < 1e-9
    assert abs(apply(gam, vert[w][(sp + 1) % 3]) - vert[v][s]) < 1e-9
    tr = abs(np.trace(gam).real)
    pairings.append(dict(a=a, b=b, v=v, w=w, gam=gam, trace=tr, length=2 * np.arccosh(max(tr, 2.0) / 2)))
bsides = []
for p in pairings:
    bsides.append((p['v'], p['a'] % 3)); bsides.append((p['w'], p['b'] % 3))
angles = sorted({round(np.angle(z) % (2 * np.pi), 9) for v in range(N_TRI) for z in vert[v]})
assert len(angles) == 16, len(angles)
akey = lambda z: round(np.angle(z) % (2 * np.pi), 9)
vpar = {a: a for a in angles}                      # vertex cycles of the 16-gon under the side pairings
def vfind(a):
    while vpar[a] != a:
        a = vpar[a]
    return a
for e in nontree:
    v, s = divmod(e[0], 3); w, sp = divmod(e[1], 3)
    for z1, z2 in ((vert[w][sp], vert[v][(s + 1) % 3]), (vert[w][(sp + 1) % 3], vert[v][s])):
        vpar[vfind(akey(z1))] = vfind(akey(z2))
corners_at = {}
for v in range(N_TRI):
    for s in range(3):
        corners_at.setdefault(akey(vert[v][(s + 1) % 3]), []).append((v, s))
cycles = {}
for a in angles:
    cycles.setdefault(vfind(a), []).append(a)
cyc_info = sorted((sum(len(corners_at[a]) for a in c), len(c), {k_of_corner[x] for a in c for x in corners_at[a]})
                  for c in cycles.values())
assert len(cycles) == 3 and all(len(ks) == 1 and ks == {k} for k, _, ks in cyc_info), cyc_info
print('vertex cycles (corners, polygon vertices):', [(k, m) for k, m, _ in cyc_info])

# canonical horoballs (height >= 1) and truncation horocycles (height >= Y = k/L0), per corner
def circle3(z1, z2, z3):
    pts = [complex(z) for z in (z1, z2, z3)]
    A = np.array([[2 * (pts[1] - pts[0]).real, 2 * (pts[1] - pts[0]).imag],
                  [2 * (pts[2] - pts[0]).real, 2 * (pts[2] - pts[0]).imag]])
    bvec = np.array([abs(pts[1]) ** 2 - abs(pts[0]) ** 2, abs(pts[2]) ** 2 - abs(pts[0]) ** 2])
    c = np.linalg.solve(A, bvec); c = c[0] + 1j * c[1]
    return c, abs(pts[0] - c)


def corner_to_T(s, z):
    if z is None:
        return [1 + 0j, None, 0j][s]     # ideal vertex of corner s
    if s == 1:
        return z
    if s == 2:
        return 1.0 / (1.0 - z)
    return 1.0 - 1.0 / z


def horodisk(v, s, height):
    pts = [corner_to_T(s, z) for z in (height * 1j, 1 + height * 1j, None)]
    return circle3(*[apply(g[v], z) for z in pts])

horo, trunc = {}, {}
for v in range(N_TRI):
    for s in range(3):
        key = round(np.angle(vert[v][(s + 1) % 3]) % (2 * np.pi), 9)
        k = k_of_corner[(v, s)]
        c1, r1 = horodisk(v, s, 1.0); cY, rY = horodisk(v, s, k / L0)
        if key in horo:      # zero shear: all corners at the same ideal point give the same horoball
            assert abs(horo[key][0] - c1) < 1e-9 and abs(horo[key][1] - r1) < 1e-9
        horo[key] = (c1, r1, k); trunc[key] = (cY, rY, k)

# ------------------------------------------------------------------ geometry helpers for drawing
def geod(p, q, n=200):
    """Points on the geodesic between ideal points p, q (unit complex numbers)."""
    d = np.angle(q / p)
    if abs(abs(d) - np.pi) < 1e-9:
        return np.linspace(p, q, n)
    c = (p + q) / (1 + np.cos(d)); r = abs(np.tan(d / 2))
    a0, a1 = np.angle(p - c), np.angle(q - c)
    da = np.angle(np.exp(1j * (a1 - a0)))
    return c + r * np.exp(1j * (a0 + da * np.linspace(0, 1, n)))


def to_T(v, z):
    return apply(np.linalg.inv(g[v]), z)


def in_T(z, eps=1e-9):
    return z is not None and z.imag > 0 and -eps <= z.real <= 1 + eps and abs(z - 0.5) >= 0.5 - eps


def hyp_len(pts):
    z = np.asarray(pts); dz = np.abs(np.diff(z)); m = 0.5 * (z[1:] + z[:-1])
    return float(np.sum(2 * dz / (1 - np.abs(m) ** 2)))

# shortest closed geodesics: side pairings whose fundamental cycle is a double edge
short = []
for p in pairings:
    if frozenset((p['v'], p['w'])) in {frozenset((e[2], e[3])) for e in doubles}:
        a_, b_, c_, d_ = p['gam'].ravel()
        disc = np.sqrt((d_ - a_) ** 2 + 4 * b_ * c_)
        f1, f2 = ((a_ - d_) + disc) / (2 * c_), ((a_ - d_) - disc) / (2 * c_)
        pts = geod(f1 / abs(f1), f2 / abs(f2), 6000)
        keep = [z for z in pts if in_T(to_T(p['v'], z)) or in_T(to_T(p['w'], z))]
        short.append(dict(pair=(p['a'], p['b']), tri=(p['v'], p['w']), trace=p['trace'],
                          length=p['length'], arc=np.array(keep), arclen=hyp_len(keep)))

# ------------------------------------------------------------------ report
print('cusp classes (corners):', sorted(len(m) for m in classes.values()))
print('tree edges:', [(e[0], e[1]) for e in tree])
print('side pairings (dart pair, triangles, |trace|, translation length):')
for p in pairings:
    print('  ', (p['a'], p['b']), (p['v'], p['w']), round(p['trace'], 6), round(p['length'], 6))
for sg in short:
    print('closed geodesic', sg['pair'], 'triangles', sg['tri'], 'trace %.9f length %.9f, arc length in domain %.6f'
          % (sg['trace'], sg['length'], sg['arclen']))
area_cusp = sum(k for k in (24, 14, 4))
print('area of canonical cusp neighbourhoods %d of %.6f = %.4f (3/pi = %.4f); core %.6f'
      % (area_cusp, 14 * np.pi, area_cusp / (14 * np.pi), 3 / np.pi, 14 * (np.pi - 3)))

# ------------------------------------------------------------------ figure
Y_CUT = {24: 24.5325, 14: 14.0132, 4: 3.89619}     # truncation heights of Sec. 3.1 (h = 0.08)
for key in trunc:                                  # use the exact heights of the paper, not k/L0
    v, s = next((v, s) for v in range(N_TRI) for s in range(3)
                if round(np.angle(vert[v][(s + 1) % 3]) % (2 * np.pi), 9) == key)
    k = k_of_corner[(v, s)]
    trunc[key] = (*horodisk(v, s, Y_CUT[k]), k)
levels = {}
for key, (c, r, k) in horo.items():
    v, s = next((v, s) for v in range(N_TRI) for s in range(3)
                if round(np.angle(vert[v][(s + 1) % 3]) % (2 * np.pi), 9) == key)
    levels[key] = [(*horodisk(v, s, y), k) for y in (2, 4, 8, 16) if y < Y_CUT[k]]

plt.rcParams.update({'mathtext.fontset': 'cm', 'font.family': 'serif', 'font.serif': ['DejaVu Serif']})
FH = 8.75
fig = plt.figure(figsize=(6.5, FH))
ax = fig.add_axes([0.0, 2.15 / FH, 1.0, 6.6 / FH])
ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
ideal = [np.exp(1j * t) for t in angles]
poly = np.concatenate([geod(ideal[i], ideal[(i + 1) % 16], 90)[:-1] for i in range(16)])
ppath = Path(np.c_[poly.real, poly.imag], closed=True)
clip = PathPatch(ppath, transform=ax.transData)
ax.add_patch(Circle((0, 0), 1, fill=False, lw=0.6, ec='0.6'))
def disk(c, r, **kw):
    pc = Circle((c.real, c.imag), r, **kw); ax.add_patch(pc); pc.set_clip_path(clip)
for key, (c, r, k) in horo.items():
    disk(c, r, fc=HORO_FILL[k], ec=CUSP_COL[k], lw=0.8, zorder=1)
for key, lv in levels.items():
    for c, r, k in lv:
        disk(c, r, fc='none', ec=CUSP_COL[k], lw=0.35, alpha=0.75, zorder=2)
for key, (c, r, k) in trunc.items():
    disk(c, r, fc=TAIL_FILL[k], ec='#c62828', lw=0.9, zorder=2)
for v in range(N_TRI):
    for s in range(3):
        zz = geod(vert[v][s], vert[v][(s + 1) % 3])
        ax.plot(zz.real, zz.imag, color='0.3', lw=0.55, zorder=3)
ax.plot(np.r_[poly.real, poly[0].real], np.r_[poly.imag, poly[0].imag], color='black', lw=1.25, zorder=4)
for sg in short:
    z = sg['arc']; ax.plot(z.real, z.imag, color='#7b1fa2', lw=2.0, zorder=5, solid_capstyle='round')
for v in range(N_TRI):
    z = apply(g[v], CENTRE)
    ax.text(z.real, z.imag, r'$%d$' % v, fontsize=8, ha='center', va='center', zorder=6, color='0.15',
            path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])
letters = 'abcdefgh'
for i, p in enumerate(pairings):
    for (v, s) in ((p['v'], p['a'] % 3), (p['w'], p['b'] % 3)):
        z0, z1 = vert[v][s], vert[v][(s + 1) % 3]
        width = abs(np.angle(z1 / z0))
        m = apply(g[v], MID[s]); u = m / abs(m)
        r = 1.055 if width < np.deg2rad(16) else abs(m) + 0.5 * (1 - abs(m))
        lab = u * r
        ax.text(lab.real, lab.imag, r'$%s$' % letters[i], fontsize=10.5, ha='center', va='center', zorder=6,
                color='#7b1fa2' if (p['a'], p['b']) in [sg['pair'] for sg in short] else 'black')
ax.text(-1.08, 1.06, r'(a)', fontsize=12, ha='left', va='top')

# panel (b): the three canonical cusp neighbourhoods, unrolled to scale
bx = fig.add_axes([0.0, 0.0, 1.0, 2.05 / FH])
bx.set_aspect('equal'); bx.axis('off')
TAIL = 0.45
def funnel(k, u0, t0):
    tY = np.log(Y_CUT[k]); t = np.linspace(0, tY, 300); tt = np.linspace(tY, tY + TAIL, 60)
    w = lambda t: 0.5 * k * np.exp(-t)
    bx.fill_betweenx(t0 - t, u0 - w(t), u0 + w(t), fc=HORO_FILL[k], ec='none', zorder=1)
    bx.fill_betweenx(t0 - tt, u0 - w(tt), u0 + w(tt), fc=TAIL_FILL[k], ec='none', zorder=1)
    for j in range(1, k):
        tj = np.linspace(0, tY + TAIL, 300)
        bx.plot(u0 + (j - k / 2) * np.exp(-tj), t0 - tj, color='0.35', lw=0.3, zorder=2)
    for sgn in (-1, 1):
        bx.plot(u0 + sgn * w(t), t0 - t, color=CUSP_COL[k], lw=1.0, zorder=3)
        bx.plot(u0 + sgn * w(tt), t0 - tt, color=CUSP_COL[k], lw=1.0, ls=(0, (2, 2)), zorder=3)
    bx.plot([u0 - k / 2, u0 + k / 2], [t0, t0], color=CUSP_COL[k], lw=1.3, zorder=3)
    for y in (2, 4, 8, 16):
        if y < Y_CUT[k]:
            bx.plot([u0 - w(np.log(y)), u0 + w(np.log(y))], [t0 - np.log(y)] * 2, color=CUSP_COL[k], lw=0.4, zorder=3)
    bx.plot([u0 - w(tY), u0 + w(tY)], [t0 - tY] * 2, color='#c62828', lw=1.6, zorder=4)
    return tY
t1 = 0.0
tY = funnel(24, 0.0, t1)
bx.text(0, t1 + 0.25, r'$k=24$: horocycle $y=1$ of length $24$; cusp neighbourhood of area $24$',
        ha='center', va='bottom', fontsize=8.5, color=CUSP_COL[24])
bx.annotate(r'$y=Y$, length $L=%.3f$' % (24 / Y_CUT[24]), xy=(0.5 * 24 / Y_CUT[24], t1 - tY), xytext=(2.6, t1 - tY - 0.05),
            fontsize=8, color='#c62828', va='center', arrowprops=dict(arrowstyle='-', color='#c62828', lw=0.6))
t2 = -4.75
funnel(14, -5.0, t2)
bx.text(-5.0, t2 + 0.25, r'$k=14$', ha='center', va='bottom', fontsize=8.5, color=CUSP_COL[14])
funnel(4, 5.3, t2)
bx.text(5.3, t2 + 0.25, r'$k=4$', ha='center', va='bottom', fontsize=8.5, color=CUSP_COL[4])
a = np.sqrt(14 * (np.pi - 3))
bx.add_patch(plt.Rectangle((9.0, t2 - a), a, a, fc='white', ec='black', lw=0.9, zorder=3))
bx.text(9.0 + a + 0.35, t2 - 0.5 * a, r'core: $14(\pi-3)\approx%.2f$' % (14 * (np.pi - 3)), fontsize=8.5, va='center')
for t0, tm in ((t1, 3), (t2, 2)):                    # depth scale t = log y
    xs = -13.0
    bx.plot([xs, xs], [t0, t0 - tm], color='0.3', lw=0.6)
    for j in range(tm + 1):
        bx.plot([xs - 0.15, xs], [t0 - j] * 2, color='0.3', lw=0.6)
        bx.text(xs - 0.3, t0 - j, r'$%d$' % j, fontsize=7.5, ha='right', va='center', color='0.3')
    bx.text(xs - 1.05, t0 - tm / 2, r'$t=\log y$', fontsize=8, rotation=90, ha='center', va='center', color='0.3')
bx.plot([9.0, 11.0], [t2 - a - 0.55] * 2, color='0.3', lw=0.8)
bx.text(10.0, t2 - a - 0.7, r'length $2$', fontsize=7.5, ha='center', va='top', color='0.3')
bx.set_xlim(-15.6, 14.6); bx.set_ylim(t2 - 3.25, 1.0)
bx.text(-15.5, 1.0, r'(b)', fontsize=12, ha='left', va='top')
fig.savefig('genus3_fundamental_domain.pdf', bbox_inches='tight', pad_inches=0.03)
fig.savefig('genus3_fundamental_domain.png', dpi=250, bbox_inches='tight', pad_inches=0.03)
for k in (24, 14, 4):
    rr = [trunc[key][1] / horo[key][1] for key in trunc if trunc[key][2] == k]
    print('k=%d: largest truncation horodisk radius %.4f (disk radius 1), ratio to canonical %.3f'
          % (k, max(trunc[key][1] for key in trunc if trunc[key][2] == k), max(rr)))
print('saved genus3_fundamental_domain.pdf/.png')
