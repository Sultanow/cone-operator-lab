"""Search for the spanning tree used in fundamental_domain.py (about 40 s).

Random spanning trees of the ribbon graph, each containing one edge of each double edge, are developed
from triangle 0; the score is the hyperbolic radius of the smallest disk containing the 14 triangle
centres (smaller = more compact picture).  The best tree is hard-coded as TREE in fundamental_domain.py.
"""
import numpy as np
exec(open('fundamental_domain.py').read().split('# ------------------------------------------------------------------ development')[0])
from scipy.optimize import minimize
rng = np.random.default_rng(0)
dpairs = {}
for e in edges:
    dpairs.setdefault(frozenset((e[2], e[3])), []).append(e)
dbl = [v for v in dpairs.values() if len(v) == 2]
def random_tree():
    forced = [d[rng.integers(2)] for d in dbl]
    rest = [e for e in edges if e not in forced and not any(e in d for d in dbl)]
    rng.shuffle(rest)
    par = list(range(N_TRI))
    def f(x):
        while par[x] != x: x = par[x]
        return x
    tr = []
    for e in forced + rest:
        a, b = f(e[2]), f(e[3])
        if a != b: par[a] = b; tr.append(e)
    return tr
def develop(tr, root):
    adj = {v: [] for v in range(N_TRI)}
    for a, b, v, w in tr:
        adj[v].append((a, b, w)); adj[w].append((b, a, v))
    G = {root: from_std([np.exp(1j*(np.pi/2+2*np.pi*j/3)) for j in range(3)])}
    q = [root]
    while q:
        v = q.pop(0)
        for a, b, w in adj[v]:
            if w not in G:
                G[w] = G[v] @ A_glue(a % 3, b % 3); q.append(w)
    return G
def hyperboloid(z):
    r2 = np.abs(z)**2
    return np.stack([1+r2, 2*z.real, 2*z.imag], -1)/(1-r2)[..., None]
def minimax(c):
    X = hyperboloid(c)
    def obj(p):
        z = p[0]+1j*p[1]
        if abs(z) >= 0.999: return 1e9
        P = hyperboloid(np.array([z]))[0]
        ch = X[:, 0]*P[0]-X[:, 1]*P[1]-X[:, 2]*P[2]
        return np.max(np.arccosh(np.maximum(ch, 1)))
    best = None
    for st in [np.zeros(2), [np.mean(c).real, np.mean(c).imag]]:
        r = minimize(obj, st, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-6, maxiter=400))
        if best is None or r.fun < best.fun: best = r
    return best.fun, best.x[0]+1j*best.x[1]
res = []
seen = set()
for it in range(6000):
    tr = random_tree()
    key = frozenset((e[0], e[1]) for e in tr)
    if key in seen: continue
    seen.add(key)
    G = develop(tr, 0)
    c = np.array([apply(G[v], CENTRE) for v in range(N_TRI)])
    rad, p = minimax(c)
    res.append((rad, sorted((e[0], e[1]) for e in tr), p))
res.sort(key=lambda r: r[0])
print(len(res), 'distinct trees; best radii', [round(r[0], 3) for r in res[:10]], 'median', round(np.median([r[0] for r in res]), 3), 'worst', round(res[-1][0], 3))
for r in res[:5]: print(round(r[0], 4), r[1])
