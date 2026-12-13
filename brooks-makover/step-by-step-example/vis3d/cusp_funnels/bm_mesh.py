"""Combinatorial part: fine triangulation of the compactified surface from (sigma, tau)."""
import numpy as np
from collections import defaultdict, deque

N_TRI = 14
TAU_PAIRS = [(0, 29), (1, 6), (2, 4), (3, 17), (5, 21), (7, 15), (8, 23),
             (9, 14), (10, 27), (11, 33), (12, 41), (13, 39), (16, 35), (18, 32),
             (19, 30), (20, 37), (22, 36), (24, 31), (25, 38), (26, 34), (28, 40)]


def sigma(d):
    v, s = divmod(d, 3)
    return 3 * v + (s + 1) % 3


def tau_list():
    t = [-1] * (3 * N_TRI)
    for a, b in TAU_PAIRS:
        t[a], t[b] = b, a
    return t


def cycles(p):
    seen, out = [False] * len(p), []
    for i in range(len(p)):
        if not seen[i]:
            c, j = [], i
            while not seen[j]:
                seen[j] = True; c.append(j); j = p[j]
            out.append(c)
    return out


class UF:
    def __init__(self):
        self.p = {}

    def f(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def u(self, a, b):
        a, b = self.f(a), self.f(b)
        if a != b:
            self.p[b] = a


def side_point(s, q, M):
    """Barycentric (b, c) of the point with parameter q (0..M) on side s, running corner s -> corner s+1."""
    # corners: 0=(0,0), 1=(M,0), 2=(0,M) in (b,c)
    if s == 0:
        return (q, 0)
    if s == 1:
        return (M - q, q)
    return (0, M - q)


def build(M=10):
    tau = tau_list()
    phi = [tau[sigma(d)] for d in range(3 * N_TRI)]
    lens = sorted((len(c) for c in cycles(phi)), reverse=True)
    assert lens == [24, 14, 4], lens
    F, E, V = N_TRI, len(TAU_PAIRS), 3
    assert V - E + F == -4 and F - E == -7          # chi(Sbar), chi(S)  -> g = 3

    uf = UF()
    for a, b in TAU_PAIRS:
        t1, s1 = divmod(a, 3); t2, s2 = divmod(b, 3)
        for q in range(M + 1):
            uf.u((t1,) + side_point(s1, q, M), (t2,) + side_point(s2, M - q, M))
    gid, pts = {}, []

    def vid(t, b, c):
        r = uf.f((t, b, c))
        if r not in gid:
            gid[r] = len(gid)
        return gid[r]

    faces, local = [], {}
    for t in range(N_TRI):
        for b in range(M + 1):
            for c in range(M + 1 - b):
                local[(t, b, c)] = vid(t, b, c)
        for b in range(M):
            for c in range(M - b):
                faces.append((local[(t, b, c)], local[(t, b + 1, c)], local[(t, b, c + 1)]))
                if b + c <= M - 2:
                    faces.append((local[(t, b + 1, c)], local[(t, b + 1, c + 1)], local[(t, b, c + 1)]))
    nV = len(gid)
    faces = np.array(faces)
    edges = {tuple(sorted(e)) for f in faces for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    chi = nV - len(edges) + len(faces)
    assert chi == -4, chi

    # cusp classes and corner-distance of every vertex (within its ideal triangle)
    corner_vid = {}
    for t in range(N_TRI):
        for k, (b, c) in enumerate([(0, 0), (M, 0), (0, M)]):
            corner_vid[(t, k)] = local[(t, b, c)]
    cusp_ids = sorted(set(corner_vid.values()), key=lambda v: -sum(1 for x in corner_vid.values() if x == v))
    k_of = {v: sum(1 for x in corner_vid.values() if x == v) for v in cusp_ids}
    assert sorted(k_of.values(), reverse=True) == [24, 14, 4]
    cdist = np.full(nV, M, dtype=int); cusp_of = np.full(nV, -1, dtype=int)
    for (t, b, c), v in local.items():
        a = M - b - c
        for k, d in enumerate((b + c, M - b, M - c)):   # distance to corner 0,1,2
            if d < cdist[v]:
                cdist[v] = d; cusp_of[v] = corner_vid[(t, k)]
    # ideal edges: polylines from cusp to cusp
    ideal_edges = []
    for a, b in TAU_PAIRS:
        t1, s1 = divmod(a, 3)
        ideal_edges.append([local[(t1,) + side_point(s1, q, M)] for q in range(M + 1)])
    return dict(nV=nV, faces=faces, cusp_ids=cusp_ids, k_of=k_of, cdist=cdist,
                cusp_of=cusp_of, ideal_edges=ideal_edges, local=local, M=M)


# ---------------------------------------------------------------- mesh utilities
def boundary_loops(faces):
    """Oriented boundary loops (follow half-edges without twin)."""
    he = {(f[i], f[(i + 1) % 3]) for f in faces for i in range(3)}
    nxt = {}
    for a, b in he:
        if (b, a) not in he:
            assert a not in nxt, "non-manifold boundary vertex"
            nxt[a] = b
    loops, seen = [], set()
    for s in nxt:
        if s in seen:
            continue
        L, v = [], s
        while v not in seen:
            seen.add(v); L.append(v); v = nxt[v]
        loops.append(L)
    return loops


def euler(faces):
    V = len(np.unique(faces))
    E = len({tuple(sorted(e)) for f in faces for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))})
    return V - E + len(faces)


def vertex_adjacency(faces, nV):
    nb = [set() for _ in range(nV)]
    for f in faces:
        for i in range(3):
            nb[f[i]].update((f[(i + 1) % 3], f[(i + 2) % 3]))
    return nb


def face_components(faces, cut_edges=frozenset()):
    """Number of connected face components when crossing edges in cut_edges is forbidden."""
    emap = defaultdict(list)
    for i, f in enumerate(faces):
        for j in range(3):
            e = tuple(sorted((f[j], f[(j + 1) % 3])))
            if e not in cut_edges:
                emap[e].append(i)
    adj = defaultdict(list)
    for fs in emap.values():
        for x in fs:
            for y in fs:
                if x != y:
                    adj[x].append(y)
    seen, comps = set(), 0
    for i in range(len(faces)):
        if i in seen:
            continue
        comps += 1
        dq = deque([i]); seen.add(i)
        while dq:
            x = dq.popleft()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); dq.append(y)
    return comps


def cut_along(faces, cycle, nV):
    """Cut a consistently oriented triangle mesh along a simple vertex cycle.
    Faces on the left of the directed cycle get duplicated vertices. Returns new faces, nV, map."""
    orig = [list(f) for f in faces]
    faces = [list(f) for f in faces]
    he_face = {}
    for i, f in enumerate(orig):
        for j in range(3):
            he_face[(f[j], f[(j + 1) % 3])] = i
    n = len(cycle); dup = {}
    for i in range(n):
        v, w, u = cycle[i], cycle[(i + 1) % n], cycle[i - 1]
        left, x = [], w
        while x != u:
            fi = he_face[(v, x)]
            left.append(fi)
            f = orig[fi]; j = f.index(v)
            x = f[(j + 2) % 3]          # previous vertex of v in f -> next out-half-edge v->x
            assert len(left) < 200
        dup[v] = nV + i
        for fi in left:
            faces[fi] = [dup[v] if y == v else y for y in faces[fi]]
    return np.array(faces), nV + n, dup


def find_cut_cycle(faces, nV, allowed):
    """Shortest fundamental cycle (BFS trees from all allowed roots) that is simple and non-separating."""
    nb = vertex_adjacency(faces, nV)
    cand = set()
    roots = [v for v in range(nV) if allowed[v]]
    for r in roots[::3]:
        par, dep = {r: None}, {r: 0}
        dq = deque([r])
        while dq:
            x = dq.popleft()
            for y in nb[x]:
                if allowed[y] and y not in par:
                    par[y] = x; dep[y] = dep[x] + 1; dq.append(y)
        for x in par:
            for y in nb[x]:
                if y in par and x < y and par[x] != y and par[y] != x:
                    # cycle through tree paths
                    a, b, pa, pb = x, y, [x], [y]
                    while a != b:
                        if dep[a] >= dep[b]:
                            a = par[a]; pa.append(a)
                        else:
                            b = par[b]; pb.append(b)
                    cyc = tuple(pa + pb[-2::-1])
                    if len(cyc) >= 3:
                        k = min(range(len(cyc)), key=lambda i: cyc[i])
                        c2 = cyc[k:] + cyc[:k]
                        if c2[1] > c2[-1]:
                            c2 = (c2[0],) + tuple(reversed(c2[1:]))
                        cand.add(c2)
    for cyc in sorted(cand, key=len):
        cedges = frozenset(tuple(sorted((cyc[i], cyc[(i + 1) % len(cyc)]))) for i in range(len(cyc)))
        if face_components(faces, cedges) == 1:
            return list(cyc)
    return None
