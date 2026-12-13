"""Stage 4: assemble the genus-3 surface: sphere part (subdivided, rims smoothed) + 3 handle tubes + 3 cusp horns;
trace the 21 ideal edges; verify chi = -7 with 3 open ends (genus 3); export OBJ/STL."""
import numpy as np, pickle, sys
from assemble import *
from bm_mesh import boundary_loops, euler

S = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else 'layout.pkl', 'rb'))
T = S['T']; Sc = T['S']; D = Sc['D']
F, X, cones, kname = S['F'], S['X'].copy(), S['cones'], S['kname']
R_CUSP, R_CUT = S['R_CUSP'], S['R_CUT']
cone_set = set(cones)
base = np.array([f for f in F if not (set(f) & cone_set)])

# ---- holes: keys ('cusp',k) / ('cut',i,'+'|'-') with loops and centres
cuts = Sc['cuts']
loops, centre, radius = {}, {}, {}
partner = {}
for c, L in cones.items():
    t, k = kname[c]
    if t == 'cusp':
        key = ('cusp', k); radius[key] = R_CUSP[k]
    else:
        H = set(L)
        for i, (cyc, dup) in enumerate(cuts):
            if H == set(cyc): key = ('cut', i, '+')
            elif H == set(dup): key = ('cut', i, '-')
        radius[key] = R_CUT
    loops[key] = list(L); centre[key] = X[c] / np.linalg.norm(X[c])
for cyc, dup in cuts:
    for v, w in zip(cyc, dup):
        partner[v] = w; partner[w] = v

coarse = base.copy()
# ---- subdivide twice on the sphere, then make every rim an exact circle by a radial remap
for lev in range(2):
    X, base, partner, loops, _ = subdivide(X, base, partner, loops)
from round_holes import smooth_remap
rim_info = {}
from sphere_opt import orient
s0 = np.sign(np.median(orient(X, base)))
inbase = np.zeros(len(X), bool); inbase[np.unique(base)] = True
for key in loops:
    L = loops[key]; n = centre[key]
    mask = inbase.copy(); mask[L] = False
    rr0 = np.arccos(np.clip(X[L] @ n, -1, 1))
    nh = 3 if key[0] == 'cusp' else 2
    nf0 = int((orient(X, base) * s0 <= 0).sum())
    for delta in (((0.22, 0.16) if key == ('cusp', 4) else (0.14, 0.10)) if key[0] == 'cusp' else (0.08, 0.05, 0.03)):
        Xn, rinfo = smooth_remap(X, mask, L, n, nharm=nh, delta=delta, shrink=(1.45 if key == ('cusp', 4) else 1.0))
        nf = int((orient(Xn, base) * s0 <= 0).sum())
        if nf <= nf0: break
    rr1 = np.arccos(np.clip(Xn[L] @ n, -1, 1))
    print(key, 'rim sd %.3f -> %.3f (mean %.3f), delta %.2f, flips %d' % (rr0.std(), rr1.std(), rr1.mean(), delta, nf))
    if nf <= nf0 or key[0] == 'cusp':
        X = Xn; rim_info[key] = rinfo
    radius[key] = float(rr1.mean())
# ---- untangle residual folds (on-sphere) by local spherical relaxation
from bm_mesh import vertex_adjacency as _va
nbb = [np.array(sorted(t), int) for t in _va(base, len(X))]
rimv = set(v for L in loops.values() for v in L)
for sweep in range(400):
    o = orient(X, base) * s0
    bad = np.where(o <= 0)[0]
    if len(bad) == 0: break
    vs = set(base[bad].ravel())
    for _ in range(2):
        vs |= set(w for v in list(vs) for w in nbb[v])
    vs = [v for v in vs if v not in rimv]
    Y = X.copy()
    for v in vs:
        m_ = X[nbb[v]].mean(0); Y[v] = m_ / np.linalg.norm(m_)
    if (orient(Y, base) * s0 <= 0).sum() <= len(bad):
        X = Y
print('remaining folds', int((orient(X, base) * s0 <= 0).sum()))
print('base: V', len(np.unique(base)), 'F', len(base), 'chi', euler(base), 'holes', len(boundary_loops(base)))

verts = [x for x in X]
faces = [tuple(f) for f in base]
part = np.zeros(len(X), int)            # 0 core, 1 handle, 2+ cusp horns
tcoord = np.zeros(len(X))                # 0 at rim .. 1 at tip (horns)
horn_info, handle_info = {}, {}


def add_ring_strip(prev, ring, flip=False):
    m = len(prev)
    for j in range(m):
        a, b, c, d = prev[j], prev[(j + 1) % m], ring[(j + 1) % m], ring[j]
        if flip:
            faces.extend([(a, c, b), (a, d, c)])
        else:
            faces.extend([(a, b, c), (a, c, d)])


def strip_orientation_ok(L):
    """True if strip (L -> outward ring) with default winding matches base orientation."""
    # base boundary loops are oriented with the surface on the left of L[i]->L[i+1];
    # the attached strip must traverse that edge as L[i+1]->L[i]
    return False


# ---- horns
KAPPA = 1.0
# Horn convention: the mouth is the canonical horocycle y = 1 (length k); with y = cosh(u) the horn
# horocycle length is k/y; for legibility the drawn radius is rho0 * y**(-1/2) (rings sit at the true heights y).
# Truncation heights Y = k/L of Sec. 3.1 (finest pilot mesh h = 0.08, cut lengths L ~ 1):
Y_CUT = {24: 24.5325, 14: 14.0132, 4: 3.89619}
TAIL = 0.5
for k in (24, 14, 4):
    key = ('cusp', k); L = loops[key]; n = centre[key]; r = radius[key]
    rho0, z0 = np.sin(r), np.cos(r)
    rel = X[L] - z0 * n
    u_cut = float(np.arccosh(Y_CUT[k])); u_max = u_cut + TAIL
    u_lev = [float(np.arccosh(2.0 ** j)) for j in range(1, 6) if 2.0 ** j < Y_CUT[k]]
    us = np.concatenate([np.linspace(0, 1.2, 14)[1:] ** 1.6 * 1.2 ** -0.6,
                         np.linspace(1.2, u_max, int(12 * (u_max - 1.2)) + 2)[1:], [u_cut], u_lev])
    us = np.unique(np.round(us, 9))
    us = us[us > 0]
    prev = list(L); rings = [list(L)]
    for ui, u in enumerate(us):
        rho = rho0 / np.sqrt(np.cosh(u)); z = z0 + KAPPA * rho0 * (u - np.tanh(u))
        beta = min(1.0, u / 0.9); beta = beta * beta * (3 - 2 * beta)
        relc = rel - (rel @ n)[:, None] * n
        relc = rho0 * relc / np.linalg.norm(relc, axis=1)[:, None]
        P = z * n + (rho / rho0) * ((1 - beta) * rel + beta * relc)
        ring = []
        for p in P:
            verts.append(p); ring.append(len(verts) - 1)
        add_ring_strip(prev, ring, flip=True)
        prev = ring; rings.append(ring)
    horn_info[k] = dict(rings=rings, axis=n, us=np.r_[0, us], rho0=rho0, z0=z0, kappa=KAPPA, u_cut=u_cut, Y=Y_CUT[k], u_lev=u_lev, tip=(z0 + KAPPA * rho0 * (us[-1] - np.tanh(us[-1]))) * n)

# ---- handles: route each arch to maximise clearance from horns and other handles
def rotate(vec, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return vec * np.cos(ang) + np.cross(axis, vec) * np.sin(ang) + axis * (axis @ vec) * (1 - np.cos(ang))

def arch_path(p, q, z0, longway, beta, hfac, N=400):
    th = np.arccos(np.clip(p @ q, -1, 1))
    k = np.cross(p, q); k /= np.linalg.norm(k)
    if longway: k = -k; th = 2 * np.pi - th
    t = np.linspace(0, 1, N)
    c = np.array([rotate(p, k, th * ti) for ti in t])
    c = c + beta * np.sin(np.pi * t)[:, None] * k
    c /= np.linalg.norm(c, axis=1)[:, None]
    h = hfac * (0.22 + 0.30 * th) * np.sin(np.pi * t) ** 0.55
    return (z0 + h)[:, None] * c, th

horn_axis = []
for k_, info in horn_info.items():
    us_ = info['us']; rr = info['rho0'] / np.sqrt(np.cosh(us_)); zz = info['z0'] + info['kappa'] * info['rho0'] * (us_ - np.tanh(us_))
    for z_, r_ in zip(zz, rr):
        horn_axis.append((z_ * info['axis'], r_))
HA = np.array([a for a, _ in horn_axis]); HR = np.array([r for _, r in horn_axis])

def clearance(C, rho, others):
    m = len(C); core = C[int(0.06 * m): int(0.94 * m)]
    d = np.linalg.norm(core[:, None, :] - HA[None], axis=2) - HR[None] - rho
    best = d.min()
    for C2, rho2 in others:
        c2 = C2[int(0.06 * len(C2)): int(0.94 * len(C2))]
        d2 = np.linalg.norm(core[:, None, :] - c2[None], axis=2) - rho - rho2
        best = min(best, d2.min())
    return best

chosen = []
order = sorted(range(3), key=lambda i: -np.arccos(np.clip(centre[('cut', i, '+')] @ centre[('cut', i, '-')], -1, 1)))
routes = {}
for i in order:
    npl, nmi = centre[('cut', i, '+')], centre[('cut', i, '-')]
    z0 = np.cos(radius[('cut', i, '+')])
    rho_b = 0.62 * np.sin(radius[('cut', i, '+')])
    best = None
    for longway in (False, True):
        for beta in np.linspace(-1.0, 1.0, 21):
            for hfac in (0.75, 0.9, 1.1, 1.35):
                C, th = arch_path(npl, nmi, z0, longway, beta, hfac, N=120)
                L_ = np.sum(np.linalg.norm(np.diff(C, axis=0), axis=1))
                score = 12 * min(clearance(C, rho_b, chosen), 0.14) - L_
                if best is None or score > best[0]:
                    best = (score, longway, beta, hfac)
    _, lw, be, hf = best
    C, _ = arch_path(npl, nmi, z0, lw, be, hf, N=120)
    print('handle', i, 'longway', lw, 'beta %.2f hfac %.1f clearance %.3f' % (be, hf, clearance(C, rho_b, chosen)))
    chosen.append((C, rho_b)); routes[i] = (lw, be, hf)

NSEG = 90
for i in range(3):
    Lp = loops[('cut', i, '+')]
    npl, nmi = centre[('cut', i, '+')], centre[('cut', i, '-')]
    r_p, r_m = radius[('cut', i, '+')], radius[('cut', i, '-')]
    z0 = np.cos(r_p)
    lw, be, hf = routes[i]
    Cd, _ = arch_path(npl, nmi, z0, lw, be, hf, N=3000)
    Cd[-1] = np.cos(r_m) * nmi
    sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Cd, axis=0), axis=1))])
    s_tar = np.linspace(0, sl[-1], NSEG + 1)
    C = np.stack([np.interp(s_tar, sl, Cd[:, j]) for j in range(3)], 1)
    Tg, U, V = rmf(C)
    rho_p, rho_m = np.sin(r_p), np.sin(r_m)
    rho_b = 0.62 * 0.5 * (rho_p + rho_m)
    lf = 0.09 + 1.2 * (0.5 * (rho_p + rho_m) - rho_b)
    def prof(s):
        f = lambda q: 1 - np.sqrt(np.clip(1 - (1 - np.clip(q, 0, 1)) ** 2, 0, 1))
        return rho_b + (rho_p - rho_b) * f(s / lf) + (rho_m - rho_b) * f((sl[-1] - s) / lf)
    rad = prof(s_tar)
    def az(Lv, k):
        d = X[Lv] - C[k]
        return np.arctan2(d @ V[k], d @ U[k])
    a_p = az(Lp, 0)
    Lm_matched = [partner[v] for v in Lp]
    a_m = az(Lm_matched, -1)
    dlt = np.angle(np.exp(1j * (a_m - a_p)))
    off = np.angle(np.mean(np.exp(1j * dlt)))
    dev = np.angle(np.exp(1j * (dlt - off)))
    # radial deviations of the rims from circles, blended out along the tube
    rp_act = np.linalg.norm(X[Lp] - C[0], axis=1); rm_act = np.linalg.norm(X[Lm_matched] - C[-1], axis=1)
    prev = list(Lp); rings = [list(Lp)]
    for kk in range(1, NSEG):
        t = kk / NSEG
        a = a_p + t * (off + dev)
        wp = max(0.0, 1 - t / 0.15); wm = max(0.0, 1 - (1 - t) / 0.15)
        scale = 1 + wp * (rp_act / rho_p - 1) + wm * (rm_act / rho_m - 1)
        ring = []
        for j in range(len(Lp)):
            p = C[kk] + rad[kk] * scale[j] * (np.cos(a[j]) * U[kk] + np.sin(a[j]) * V[kk])
            verts.append(p); ring.append(len(verts) - 1)
        add_ring_strip(prev, ring, flip=True)
        prev = ring; rings.append(ring)
    add_ring_strip(prev, Lm_matched, flip=True)
    rings.append(Lm_matched)
    handle_info[i] = dict(C=C, rings=rings, Lp=Lp)

# ---- ideal edges as index polylines (sphere part + over handles + down horns)
from bm_mesh import vertex_adjacency as _va2
cadj = _va2(coarse, int(coarse.max()) + 1)
def copies(v):
    return [v] + ([partner[v]] if v in partner else [])
def adj(a, b):
    return b < len(cadj) and b in cadj[a]
ideal_polys = []
M_ = D['M']; DRv = Sc['DR']
for E_ in D['ideal_edges']:
    seq = E_[DRv: M_ - DRv + 1]
    cur = [[c for c in copies(seq[0]) if any(adj(c, d) for d in copies(seq[1]))][0]]
    # recompute with crossing detection
    pieces = []; piece = [cur[0]]
    for i_ in range(1, len(seq)):
        v = seq[i_]
        prevc = piece[-1]
        nxtv = seq[i_ + 1] if i_ + 1 < len(seq) else None
        c_prev = [c for c in copies(v) if adj(prevc, c)][0]
        piece.append(c_prev)
        if nxtv is not None and v in partner:
            c_next = [c for c in copies(v) if any(adj(c, d) for d in copies(nxtv))]
            if c_prev not in c_next:
                pieces.append(('surf', piece)); pieces.append(('handle', c_prev, c_next[0])); piece = [c_next[0]]
    pieces.append(('surf', piece))
    ideal_polys.append(pieces)
def handle_path(a, b):
    for i, info in handle_info.items():
        Lp = info['Lp']; rings = info['rings']
        if a in Lp and partner.get(a) == b:
            j = Lp.index(a); return [r[j] for r in rings]
        if b in Lp and partner.get(b) == a:
            j = Lp.index(b); return [r[j] for r in rings][::-1]
    raise RuntimeError('handle path not found')
def horn_path(v):
    for k_, info in horn_info.items():
        if v in info['rings'][0]:
            j = info['rings'][0].index(v); return [r[j] for r in info['rings']], k_
    raise RuntimeError('horn path not found')
ideal_lines = []
for pieces in ideal_polys:
    line = []
    for pc in pieces:
        if pc[0] == 'surf': line += list(pc[1]) if not line else list(pc[1])[1:] if line[-1] == pc[1][0] else list(pc[1])
        else: line += handle_path(pc[1], pc[2])[1:]
    h0, _ = horn_path(line[0]); h1, _ = horn_path(line[-1])
    ideal_lines.append(dict(surface=line, horn_start=h0, horn_end=h1))
print('ideal edges traced:', len(ideal_lines), 'handle crossings:', sum(1 for p in ideal_polys for q in p if q[0] == 'handle'))
verts = np.array(verts); faces = np.array(faces)
chi_a, b_a = euler(faces), len(boundary_loops(faces))
print('assembled: V', len(verts), 'F', len(faces), 'chi', chi_a, 'boundary loops', b_a)
assert chi_a == -7 and b_a == 3 and (2 - chi_a - b_a) // 2 == 3, 'assembled surface is not genus 3 with 3 ends'
import pyvista as pv
_m = pv.PolyData(verts, np.hstack([np.full((len(faces), 1), 3), faces]).ravel()).clean()
_m.save('genus3_cusp_funnels.obj'); _m.save('genus3_cusp_funnels.stl')
pickle.dump(dict(rim_info=rim_info, ideal_lines=ideal_lines, verts=verts, faces=faces, horn_info=horn_info, handle_info=handle_info, loops=loops,
                 centre=centre, nbase=len(X), S=S), open('assembled.pkl', 'wb'))
