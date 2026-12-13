"""Automorphisms of the triangulation K (used in the open question "Real or pseudo-real?").

Reads src/results.json (written by src/experiment.py), enumerates all simplicial automorphisms of K
by extending every image of one ordered triangle across shared edges, and reports their order and
whether they preserve or reverse the orientation. Pure Python, no dependencies.
Expected: 4 automorphisms; the two that reverse orientation have order 4, so there is no
orientation-reversing involution of K."""
import json, sys
from collections import deque
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results.json'
R = json.loads(path.read_text())
T = [tuple(t) for t in R['triangles']]
V = sorted({v for t in T for v in t})
tri_of = {frozenset(t): i for i, t in enumerate(T)}
E2T = {}
for i, t in enumerate(T):
    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
        E2T.setdefault(frozenset((a, b)), []).append(i)
assert len(T) == 56 and len(V) == 24 and all(len(x) == 2 for x in E2T.values())

def extend(src, img):
    """the unique automorphism sending the ordered triangle src to img, or None"""
    m = dict(zip(src, img)); q = deque([tri_of[frozenset(src)]]); seen = {q[0]}
    while q:
        t = T[q.popleft()]
        if frozenset(m[v] for v in t) not in tri_of: return None
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            j = [k for k in E2T[frozenset((a, b))] if T[k] != t][0]
            c = (set(T[j]) - {a, b}).pop()
            ji = [k for k in E2T[frozenset((m[a], m[b]))] if frozenset(T[k]) != frozenset(m[v] for v in t)][0]
            ci = (set(T[ji]) - {m[a], m[b]}).pop()
            if c in m and m[c] != ci: return None
            m[c] = ci
            if j not in seen: seen.add(j); q.append(j)
    if len(m) != len(V) or len(set(m.values())) != len(V): return None
    return m if all(frozenset(m[v] for v in t) in tri_of for t in T) else None

# coherent orientation of K
de = lambda t: [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
O = {0: T[0]}; q = deque([0])
while q:
    i = q.popleft()
    for a, b in de(O[i]):
        for j in E2T[frozenset((a, b))]:
            if j not in O: O[j] = (b, a, (set(T[j]) - {a, b}).pop()); q.append(j)
assert all((b, a) in de(O[j]) for i in O for a, b in de(O[i]) for j in E2T[frozenset((a, b))] if j != i), 'K not orientable?'
cyc = {frozenset(t): t for t in O.values()}

def preserves(m):
    img = tuple(m[v] for v in O[0]); t = cyc[frozenset(img)]
    return img in (t, t[1:] + t[:1], t[2:] + t[:2])
def order(m):
    k, cur = 1, dict(m)
    while any(cur[v] != v for v in V): cur = {v: m[cur[v]] for v in V}; k += 1
    return k

src = T[0]; auts = []
for t in T:
    for img in (t, (t[1], t[2], t[0]), (t[2], t[0], t[1]), (t[0], t[2], t[1]), (t[2], t[1], t[0]), (t[1], t[0], t[2])):
        m = extend(src, img)
        if m is not None and m not in auts: auts.append(m)
tau = {v: R['symmetry_perm'][v - 1] for v in V}
rows = [dict(order=order(m), orientation='preserving' if preserves(m) else 'reversing', is_power_of_tau=False) for m in auts]
p = {v: v for v in V}
for k in range(4):
    for r, m in zip(rows, auts):
        if m == p: r['is_power_of_tau'] = f'tau^{k}'
    p = {v: tau[p[v]] for v in V}
print(json.dumps(dict(automorphisms=len(auts), elements=rows), indent=1))
assert len(auts) == 4 and all(r['is_power_of_tau'] for r in rows)
assert all(r['order'] == 4 for r in rows if r['orientation'] == 'reversing')
print('K has exactly 4 automorphisms (the powers of tau); no orientation-reversing involution.')
