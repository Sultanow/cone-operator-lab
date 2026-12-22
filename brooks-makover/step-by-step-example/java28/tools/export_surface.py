"""Export the assembled genus-3 surface for the Java path tracer.

Run from step-by-step-example/vis3d/cusp_funnels after stage 4 (python run_all.py --from 4):
    python ../../java28/tools/export_surface.py ../../java28/data/surface.obj

Writes an OBJ file: groups core / handle / cusp24 / cusp14 / cusp4, plus polylines (l records)
    ideal_i    the 21 ideal edges (the wires of the ribbon graph),
    loop_4_13, loop_6_10   the two shortest closed loops (trace 3), one per double edge,
    cut_k      the truncation horocycle of each cusp.
Shape is illustrative; combinatorics and topology are exact (see the README of cusp_funnels).
"""
import pickle, sys
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else 'surface.obj'
A = pickle.load(open('assembled.pkl', 'rb'))
V, F = A['verts'].copy(), A['faces']
Sc = A['S']['T']['S']; D = Sc['D']; M = D['M']
local, cuts = D['local'], Sc['cuts']
partner = {}
for cyc, dup in cuts:
    for v, w in zip(cyc, dup):
        partner[v] = w; partner[w] = v

# ---- vertex classes
part = np.zeros(len(V), int)                                  # 0 core
for i, h in A['handle_info'].items():
    for r in h['rings'][1:-1]: part[r] = 1
for k, h in A['horn_info'].items():
    for r in h['rings'][1:]: part[r] = k
core = part == 0
V[core] /= np.linalg.norm(V[core], axis=1)[:, None]

# ---- curves: surface pieces plus the exact vertex columns of handles
base = F[(part[F] == 0).all(1)]
coarse_max = max(max(l['surface']) for l in A['ideal_lines'] if l) + 1


def handle_column(a, b):
    for h in A['handle_info'].values():
        Lp, R = h['Lp'], h['rings']
        if a in Lp and partner[a] == b: j = Lp.index(a); return [r[j] for r in R]
        if b in Lp and partner[b] == a: j = Lp.index(b); return [r[j] for r in R][::-1]
    raise RuntimeError('no handle column')


def copies(v): return [v] + ([partner[v]] if v in partner else [])


faces0 = Sc['faces']; nb = {}
for f in faces0:
    for i in range(3):
        a, b = int(f[i]), int(f[(i + 1) % 3]); nb.setdefault(a, set()).add(b); nb.setdefault(b, set()).add(a)


def lift(seq, closed):
    """Lift a closed walk on the glued surface to the drawn one, passing through handles where it crosses a cut."""
    n = len(seq); line = []
    cur = next(c for c in copies(seq[0]) if any(d in nb[c] for d in copies(seq[1])))
    start = cur; line.append(cur)
    for i in range(1, n + 1):
        v = seq[i % n]
        arr = next(c for c in copies(v) if c in nb[cur]); line.append(arr)
        w = seq[(i + 1) % n]
        dep = [c for c in copies(v) if any(d in nb[c] for d in copies(w))]
        if arr not in dep:
            line += handle_column(arr, dep[0])[1:]; arr = dep[0]
        cur = arr
    return line


def side(t, s, q): return local[(t,) + ((q, 0) if s == 0 else (M - q, q) if s == 1 else (0, M - q))]


def across(t, s1, s2):
    """Grid line from the midpoint of side s1 to the midpoint of side s2 inside triangle t."""
    h = M // 2; mid = {0: (h, 0), 1: (h, h), 2: (0, h)}
    (b0, c0), (b1, c1) = mid[s1], mid[s2]
    return [local[(t, b0 + (b1 - b0) * i // h, c0 + (c1 - c0) * i // h)] for i in range(h + 1)]


# exit darts (12, 39): enter 13 at dart 41 = (13, side 2), leave by 39 = (13, 0), enter 4 at 13 = (4, 1), leave by 12
loops = {'loop_4_13': across(13, 2, 0)[:-1] + across(4, 1, 0)[:-1],
         'loop_6_10': across(10, 2, 0)[:-1] + across(6, 1, 0)[:-1]}


def rim(key, loop):
    """A hole seen from its centre: axis, two tangent directions, and the rim angle as a function of azimuth."""
    c = A['centre'][key]; u = np.cross(c, [0.3, 0.5, 0.8]); u /= np.linalg.norm(u); v = np.cross(c, u)
    az = np.arctan2(V[loop] @ v, V[loop] @ u); ang = np.arccos(np.clip(V[loop] @ c, -1, 1)); o = np.argsort(az)
    return c, u, v, az[o], ang[o]


HOLES = [rim(key, loop) for key, loop in A['loops'].items()]     # mouths of horns and feet of handles


def smooth(P, on_sphere, closed, it, margin):
    """Shorten a curve on the sphere like a rubber band. Holes are obstacles, so the homotopy class is kept."""
    P = P.copy(); free = on_sphere.copy()
    if not closed: free[0] = free[-1] = False
    free &= np.roll(on_sphere, 1) & np.roll(on_sphere, -1)
    for _ in range(it):
        Q = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        Q[free] /= np.linalg.norm(Q[free], axis=1)[:, None]
        for c, u, v, az, ang in HOLES:
            angle = np.arccos(np.clip(Q @ c, -1, 1)); t = np.arctan2(Q @ v, Q @ u)
            keep = np.interp(t, az, ang, period=2 * np.pi) + margin
            hit = free & (angle < keep)
            if hit.any():
                e = np.cos(t[hit])[:, None] * u + np.sin(t[hit])[:, None] * v
                Q[hit] = np.cos(keep[hit])[:, None] * c + np.sin(keep[hit])[:, None] * e
        Q[~free] = P[~free]; P = Q
    return P


def refine(P, on, closed, step=0.02):
    """Subdivide until no segment is longer than step, so that chords do not dive below the sphere."""
    while True:
        N, Non = np.roll(P, -1, 0), np.roll(on, -1)
        long = np.linalg.norm(N - P, axis=1) > step
        if not closed: long[-1] = False
        if not long.any(): return P, on
        Q, qon = [], []
        for i in range(len(P)):
            Q.append(P[i]); qon.append(on[i])
            if long[i]:
                m = 0.5 * (P[i] + N[i]); s = on[i] and Non[i]
                Q.append(m / np.linalg.norm(m) if s else m); qon.append(s)
        P, on = np.array(Q), np.array(qon)


curves = {}
for i, l in enumerate(A['ideal_lines']):
    surf = l['surface']
    idx = list(l['horn_start'][::-1]) + list(surf[1:-1]) + list(l['horn_end'])
    idx = [v for j, v in enumerate(idx) if j == 0 or v != idx[j - 1]]
    curves[f'ideal_{i}'] = (idx, False)
for name, seq in loops.items():
    idx = lift(seq, True)
    if idx[0] == idx[-1]: idx = idx[:-1]
    curves[name] = (idx, True)
for k, h in A['horn_info'].items():
    j = int(np.argmin(abs(h['us'] - h['u_cut']))); curves[f'cut_{k}'] = (list(h['rings'][j]), True)

def crossings(P, Q):
    """Number of crossings of two curves on the sphere (great-circle segments)."""
    n = np.cross(P[:-1], P[1:]); m = np.cross(Q[:-1], Q[1:])
    s1 = np.sign(n @ Q[:-1].T); s2 = np.sign(n @ Q[1:].T); s3 = np.sign(m @ P[:-1].T).T; s4 = np.sign(m @ P[1:].T).T
    near = np.linalg.norm(P[:-1, None] - Q[None, :-1], axis=2) < 0.1
    return int((near & (s1 * s2 < 0) & (s3 * s4 < 0)).sum())


drawn = {}
with open(out, 'w') as f:
    f.write('# Genus-3 Brooks-Makover surface, n = 7, seed 12 (illustrative shape, exact topology)\n')
    for p in V: f.write('v %.5f %.5f %.5f\n' % tuple(p))
    n = len(V); recs = []
    for name, (idx, closed) in curves.items():
        P, on = V[idx], part[idx] == 0
        if not name.startswith('cut'):
            P, on = refine(P, on, closed)
            P = smooth(P, on, closed, 400, 0.05 if closed else 0.012)
        if not name.startswith('cut'): drawn[name] = (P, on)
        for p in P: f.write('v %.5f %.5f %.5f\n' % tuple(p))
        ids = list(range(n + 1, n + 1 + len(P))) + ([n + 1] if closed else [])
        recs.append((name, ids)); n += len(P)
    fp = part[F].max(1)
    fp = np.where((part[F] == 1).any(1), 1, fp)
    for g, name in ((0, 'core'), (1, 'handle'), (24, 'cusp24'), (14, 'cusp14'), (4, 'cusp4')):
        f.write(f'g {name}\n')
        for t in F[fp == g]: f.write('f %d %d %d\n' % tuple(t + 1))
    for name, ids in recs:
        f.write(f'g {name}\nl ' + ' '.join(map(str, ids)) + '\n')
print('wrote', out, 'faces', len(F), 'curves', len(recs), {n: len(i) for n, i in recs if n.startswith('loop')})
for name in loops: print(name, 'crosses handles:', sum(1 for a in curves[name][0] if part[a] == 1) // 88)

def on_sphere_runs(P, on):
    i = 0
    while i < len(P):
        j = i
        while j < len(P) and on[j]: j += 1
        if j - i > 1: yield P[i:j]
        i = j + 1


names = list(drawn); wires = [n for n in names if n.startswith('ideal')]
bad = {(a, b): sum(crossings(p, q) for p in on_sphere_runs(*drawn[a]) for q in on_sphere_runs(*drawn[b]))
       for i, a in enumerate(wires) for b in wires[i + 1:]}
print('wires crossing each other:', {k: v for k, v in bad.items() if v})
for loop in ('loop_4_13', 'loop_6_10'):
    P, on = drawn[loop]; P = np.vstack([P, P[:1]]); on = np.append(on, on[0])
    print(loop, 'length %.2f' % np.linalg.norm(np.diff(P, axis=0), axis=1).sum(), 'crosses wires:',
          {w: c for w in wires if (c := sum(crossings(p, q) for p in on_sphere_runs(P, on) for q in on_sphere_runs(*drawn[w])))})
