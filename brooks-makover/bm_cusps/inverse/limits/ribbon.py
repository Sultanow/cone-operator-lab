"""Ribbon-graph utilities for Brooks-Makover surfaces: trace-bounded geodesic enumeration,
cusp widths, ribbon-graph isomorphism, and finite covers by permutation voltages.

Conventions as in the paper (Step 1, Sec. 6.2): darts d = 3v+s, sigma(3v+s) = 3v+(s+1)%3, tau an
involution.  A closed walk is a cyclic sequence of exit darts d_0..d_{q-1}; after crossing to
a = tau(d_i) the walk exits at sigma(a) (turn L) or sigma^{-1}(a) (turn R).
L = [[1,1],[0,1]], R = [[1,0],[1,1]]; primitive hyperbolic classes <-> primitive closed
non-backtracking walks with mixed turns, length 2 arccosh(tr/2).
"""
from collections import Counter
import math
import numpy as np


def sigma(d):
    return 3 * (d // 3) + (d % 3 + 1) % 3


def sigma_inv(d):
    return 3 * (d // 3) + (d % 3 + 2) % 3


def cusp_widths(tau):
    """Cycle lengths of phi = tau o sigma (faces of the ribbon graph = cusps)."""
    n = len(tau); seen = [False] * n; out = []
    for d in range(n):
        if not seen[d]:
            c, x = 0, d
            while not seen[x]:
                seen[x] = True; c += 1; x = tau[sigma(x)]
            out.append(c)
    return sorted(out, reverse=True)


def trace_multiplicities(tau, M):
    """Number of primitive unoriented closed geodesics with trace m, for 3 <= m <= M (exact).

    DFS over exit darts with the canonical start d_0 = min dart of the walk; partial products are
    pruned when their trace exceeds M (tr(PQ) >= tr(P) for words in L, R).  Mixed words of length q
    have trace >= q+1, so depth <= M-1.  Each unoriented walk is found twice (both orientations).
    """
    n = len(tau)
    counts = Counter()
    # each step: (exit dart, matrix entries a,b,c,d) ; turn L multiplies by L on the right
    for d0 in range(n):
        stack = [(d0, (d0,), (1, 0, 0, 1), ())]
        while stack:
            d, path, (a, b, c, e), turns = stack.pop()
            x = tau[d]
            for t, nxt in ((1, sigma(x)), (2, sigma_inv(x))):
                if t == 1:
                    A = (a, a + b, c, c + e)
                else:
                    A = (a + b, b, c + e, e)
                tr = A[0] + A[3]
                if tr > M:
                    continue
                tt = turns + (t,)
                if nxt == d0:                          # closed
                    if len(set(tt)) == 1:
                        pass                           # parabolic (face of the ribbon graph)
                    else:
                        q = len(path)
                        # canonical: path is the lexicographically smallest rotation and primitive
                        rots = [path[i:] + path[:i] for i in range(q)]
                        if path == min(rots) and all(path != rots[i] for i in range(1, q)):
                            counts[tr] += 1
                if nxt < d0 or len(path) >= M - 1:
                    continue
                stack.append((nxt, path + (nxt,), A, tt))
    out = {}
    for m in range(3, M + 1):
        assert counts[m] % 2 == 0, (m, counts[m])
        out[m] = counts[m] // 2
    return out


def is_isomorphic(tau1, tau2, mirror=False):
    """Ribbon-graph isomorphism: bijection f with f sigma = sigma' f and f tau1 = tau2 f
    (mirror=True: f sigma = sigma'^{-1} f, i.e. orientation reversing)."""
    n = len(tau1)
    s2 = sigma_inv if mirror else sigma
    for img in range(n):
        f = {0: img}; stack = [0]; ok = True
        while stack and ok:
            x = stack.pop(); y = f[x]
            for xn, yn in ((sigma(x), s2(y)), (tau1[x], tau2[y])):
                if xn in f:
                    if f[xn] != yn:
                        ok = False; break
                else:
                    f[xn] = yn; stack.append(xn)
        if ok and len(f) == n and len(set(f.values())) == n:
            return True
    return False


def cover(tau0, voltage, action, X):
    """Permutation-voltage cover of the ribbon graph tau0.

    voltage: dict primary dart d -> group element g (for the edge {d, tau0[d]}); missing = identity.
    action(g, x): action on the finite set X (list).  Dart (d, x) -> index d*|X| + idx(x) ... renumbered
    so that the darts of cover vertex (v, x) are 3*(v*|X| + i) + s.
    """
    N = len(X); idx = {x: i for i, x in enumerate(X)}
    nv0 = len(tau0) // 3
    def D(d, i):
        v, s = divmod(d, 3)
        return 3 * (v * N + i) + s
    tau = [-1] * (len(tau0) * N)
    for d in range(len(tau0)):
        e = tau0[d]
        if d < e:
            g = voltage.get(d)
            for i, x in enumerate(X):
                j = idx[action(g, x)] if g is not None else i
                tau[D(d, i)] = D(e, j); tau[D(e, j)] = D(d, i)
    assert all(t >= 0 for t in tau)
    return tau


def connected(tau):
    n = len(tau); seen = {0}; st = [0]
    while st:
        x = st.pop()
        for y in (sigma(x), tau[x]):
            if y not in seen:
                seen.add(y); st.append(y)
    return len(seen) == n


def has_loops(tau):
    return any(tau[d] // 3 == d // 3 for d in range(len(tau)))


def double_edges(tau):
    c = Counter(frozenset((d // 3, tau[d] // 3)) for d in range(len(tau)) if d < tau[d])
    return sum(1 for v in c.values() if v >= 2)


def random_tau(n, rng):
    d = rng.permutation(6 * n); t = [-1] * (6 * n)
    for i in range(0, 6 * n, 2):
        t[int(d[i])] = int(d[i + 1]); t[int(d[i + 1])] = int(d[i])
    return t


SEED12 = [(0, 29), (1, 6), (2, 4), (3, 17), (5, 21), (7, 15), (8, 23), (9, 14), (10, 27), (11, 33),
          (12, 41), (13, 39), (16, 35), (18, 32), (19, 30), (20, 37), (22, 36), (24, 31), (25, 38),
          (26, 34), (28, 40)]


def tau_from_pairs(pairs):
    t = [-1] * (2 * len(pairs))
    for a, b in pairs:
        t[a], t[b] = b, a
    return t


if __name__ == '__main__':
    t = tau_from_pairs(SEED12)
    print('seed 12 cusp widths', cusp_widths(t))
    import time; t0 = time.time()
    tm = trace_multiplicities(t, 8)
    print('traces <= 8:', tm, '(%.2fs)' % (time.time() - t0))
    assert [tm[m] for m in range(3, 9)] == [2, 0, 3, 1, 3, 0], tm
    t0 = time.time(); tm = trace_multiplicities(t, 40)
    print('traces <= 40: total %d geodesics (%.1fs)' % (sum(tm.values()), time.time() - t0))


def canonical_word(turns):
    """Cyclic word in {1=L, 2=R} up to rotation and reversal (reverse order, swap L<->R)."""
    q = len(turns)
    rev = tuple(3 - t for t in reversed(turns))
    return min(min(w[i:] + w[:i] for i in range(q)) for w in (tuple(turns), rev))


def word_spectrum(tau, M):
    """Multiset of canonical turn words of primitive closed NB walks with trace <= M (mixed words),
    plus counts of simple vs. vertex-revisiting walks by walk length (unoriented)."""
    n = len(tau); words = Counter(); simple = Counter(); nonsimple = Counter()
    for d0 in range(n):
        stack = [(d0, (d0,), (1, 0, 0, 1), ())]
        while stack:
            d, path, (a, b, c, e), turns = stack.pop()
            x = tau[d]
            for t, nxt in ((1, sigma(x)), (2, sigma_inv(x))):
                A = (a, a + b, c, c + e) if t == 1 else (a + b, b, c + e, e)
                if A[0] + A[3] > M:
                    continue
                tt = turns + (t,)
                if nxt == d0 and len(set(tt)) > 1:
                    q = len(path); rots = [path[i:] + path[:i] for i in range(q)]
                    if path == min(rots) and all(path != rots[i] for i in range(1, q)):
                        words[canonical_word(tt)] += 1
                        (simple if len({p // 3 for p in path}) == q else nonsimple)[q] += 1
                if nxt < d0 or len(path) >= M - 1:
                    continue
                stack.append((nxt, path + (nxt,), A, tt))
    half = lambda C: {k: v // 2 for k, v in sorted(C.items())}
    return half(words), half(simple), half(nonsimple)


def word_trace(w):
    a, b, c, e = 1, 0, 0, 1
    for t in w:
        a, b, c, e = (a, a + b, c, c + e) if t == 1 else (a + b, b, c + e, e)
    return a + e


def word_classes_by_trace(M):
    """All mixed cyclic words (up to rotation and reversal) with trace m <= M, grouped by trace."""
    out = {m: set() for m in range(3, M + 1)}
    def rec(w, a, b, c, e):
        if len(w) >= 1 and len(set(w)) > 1 and a + e <= M:
            out[a + e].add(canonical_word(w))
        if len(w) >= M - 1:
            return
        for t in (1, 2):
            A = (a, a + b, c, c + e) if t == 1 else (a + b, b, c + e, e)
            if A[0] + A[3] <= M:
                rec(w + (t,), *A)
    rec((), 1, 0, 0, 1)
    return {m: sorted(v, key=lambda w: (len(w), w)) for m, v in out.items()}


def canonical_form(tau, mirror_invariant=True):
    """Canonical relabelling of a connected ribbon graph: BFS numbering from each start dart
    (sigma first, then tau), minimum over start darts (and over both orientations)."""
    n = len(tau); best = None
    for s_fn in ((sigma, sigma_inv) if mirror_invariant else (sigma,)):
        for start in range(n):
            lab = {start: 0}; order = [start]; i = 0
            while i < len(order):
                x = order[i]; i += 1
                for y in (s_fn(x), tau[x]):
                    if y not in lab:
                        lab[y] = len(order); order.append(y)
            code = tuple(lab[tau[x]] for x in order) + tuple(lab[s_fn(x)] for x in order)
            if best is None or code < best:
                best = code
    return best
