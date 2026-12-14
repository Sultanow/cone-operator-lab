"""An explicit Sunada (Gassmann) pair of Brooks-Makover surfaces (n = 14).

Base: an n = 2 surface (four ideal triangles).  pi_1 of its ribbon graph is free on the three
non-tree edges; send them to a, b, c in G = GL(3,2) = PSL(2,7) (|G| = 168) with <a,b> = G.  The
degree-7 covers (n = 14) belonging to the stabiliser of a point (G acts on the 7 points of the Fano plane,
x -> A x) and of a line (w -> w A^{-1} on the 7 lines) are again Brooks-Makover surfaces with
28 ideal triangles.  The two stabilisers are almost conjugate but not conjugate, so the
permutation characters agree: every g has the same cycle type on points and on lines.  Hence the
covers have the same cusp widths and the same trace multiplicities (all lengths).  The script
checks this by exact enumeration and checks that the two ribbon graphs are not isomorphic
(neither orientation-preserving nor reversing).

    python gassmann_pair.py  -> prints the pair (21 dart pairs each) and the checks; writes gassmann_pair.json
"""
import itertools, json
import numpy as np
from ribbon import (cover, cusp_widths, trace_multiplicities, is_isomorphic, connected, has_loops,
                    double_edges)

VEC = [v for v in itertools.product((0, 1), repeat=3) if any(v)]       # 7 points / 7 lines


def mat(bits):
    return tuple(tuple(bits[3 * i:3 * i + 3]) for i in range(3))


def mul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2 for j in range(3)) for i in range(3))


def det(A):
    a = np.array(A)
    return int(round(np.linalg.det(a))) % 2


GL32 = [mat(b) for b in itertools.product((0, 1), repeat=9) if det(mat(b)) == 1]
assert len(GL32) == 168
I3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
INV = {A: next(B for B in GL32 if mul(A, B) == I3) for A in GL32}


def act_point(A, x):
    return tuple(sum(A[i][k] * x[k] for k in range(3)) % 2 for i in range(3))


def act_line(A, w):            # row vector w -> w A^{-1}
    B = INV[A]
    return tuple(sum(w[k] * B[k][j] for k in range(3)) % 2 for j in range(3))


def generated(a, b):
    S = {I3}; fr = [I3]
    while fr:
        x = fr.pop()
        for g in (a, b):
            y = mul(x, g)
            if y not in S:
                S.add(y); fr.append(y)
    return len(S)


def cycle_type(perm_fn, X):
    seen, ct = set(), []
    for x in X:
        if x not in seen:
            c, y = 0, x
            while y not in seen:
                seen.add(y); c += 1; y = perm_fn(y)
            ct.append(c)
    return sorted(ct)


# Gassmann check on the whole group: identical cycle types on points and lines for every g
assert all(cycle_type(lambda x: act_point(A, x), VEC) == cycle_type(lambda w: act_line(A, w), VEC)
           for A in GL32)
# ... while the stabilisers are not conjugate (no g maps the point action to the line action):
# a point stabiliser fixes a point; it fixes a line too, but the fixed point/line incidence differs.

# Base surfaces with n = 2 (four ideal triangles).  For the two n = 1 bases (theta graph) every
# point/line pair turned out to be isomorphic or mirror-isomorphic (the base is too symmetric),
# so the smallest non-trivial pairs found here have n = 14.
from ribbon import random_tau
_rng = np.random.default_rng(3)
BASES = {}
while len(BASES) < 40:
    t0 = random_tau(2, _rng)
    if connected(t0) and not has_loops(t0):
        BASES['n2-%d' % len(BASES)] = t0


def spanning_voltages(t0, gens):
    """Identity on a spanning tree (BFS from vertex 0), the generators on the remaining edges."""
    nv = len(t0) // 3; seen = {0}; tree = set(); q = [0]
    while q:
        v = q.pop(0)
        for s in range(3):
            d = 3 * v + s; w = t0[d] // 3
            if w not in seen:
                seen.add(w); tree.add(min(d, t0[d])); q.append(w)
    others = sorted(d for d in range(len(t0)) if d < t0[d] and d not in tree)
    assert len(others) == len(gens)
    return dict(zip(others, gens))
M_CHECK = 60

rng = np.random.default_rng(7)
found = None
for trial in range(4000):
    a, b, c = GL32[rng.integers(168)], GL32[rng.integers(168)], GL32[rng.integers(168)]
    if generated(a, b) != 168:
        continue
    for name, t0 in BASES.items():
        volt = spanning_voltages(t0, [a, b, c])
        tp = cover(t0, volt, act_point, VEC)
        tl = cover(t0, volt, act_line, VEC)
        if not (connected(tp) and connected(tl)) or has_loops(tp) or has_loops(tl):
            continue
        if is_isomorphic(tp, tl) or is_isomorphic(tp, tl, mirror=True):
            continue
        found = dict(base=name, a=a, b=b, c=c, tau_points=tp, tau_lines=tl)
        break
    if found:
        break
assert found, 'no pair found'
tp, tl = found['tau_points'], found['tau_lines']
print('base', found['base'], ' cusp widths of the base:', cusp_widths(BASES[found['base']]))
print('a, b, c =', found['a'], found['b'], found['c'])
for name, t in (('points', tp), ('lines', tl)):
    pairs = sorted((int(d), int(t[d])) for d in range(len(t)) if d < t[d])
    print('%-6s cusp widths %s, double edges %d, loops %s' % (name, cusp_widths(t), double_edges(t), has_loops(t)))
    print('       tau =', pairs)
cp = trace_multiplicities(tp, M_CHECK); cl = trace_multiplicities(tl, M_CHECK)
assert cusp_widths(tp) == cusp_widths(tl)
assert cp == cl
print('trace multiplicities agree for all traces 3..%d (%d geodesics); first values:' % (M_CHECK, sum(cp.values())),
      {m: cp[m] for m in range(3, 16)})
print('isomorphic as ribbon graphs: %s; as mirror images: %s' % (is_isomorphic(tp, tl), is_isomorphic(tp, tl, mirror=True)))
json.dump(dict(base=found['base'], base_tau=BASES[found['base']], a=found['a'], b=found['b'], c=found['c'],
               tau_points=[int(x) for x in tp], tau_lines=[int(x) for x in tl], cusp_widths=cusp_widths(tp),
               trace_multiplicities_up_to=M_CHECK, trace_multiplicities={str(k): v for k, v in cp.items()}),
          open(__import__('pathlib').Path(__file__).with_name('gassmann_pair.json'), 'w'), indent=1)

try:                                       # underlying trivalent multigraphs (forget the cyclic order)
    import networkx as nx
    def graph(t):
        G = nx.MultiGraph(); G.add_nodes_from(range(len(t) // 3))
        G.add_edges_from((d // 3, t[d] // 3) for d in range(len(t)) if d < t[d])
        return G
    print('underlying multigraphs isomorphic:', nx.is_isomorphic(graph(tp), graph(tl)))
except ImportError:
    pass
