"""Sec. 6.8: Gaussian readout of the relative trace, and the search for all graphs that fit.

    python inverse/limits/gaussian_echo.py            # from bm_cusps; about 4 minutes on two cores

For a time t and a blur eps the test function h(r) = cos(r t) exp(-eps^2 r^2 / 2) turns the difference of the two
Dirichlet spectra into a sum of Gaussian bells at the lengths q l(m).  Scaled by 2 eps sqrt(2 pi) sinh(t/2) / t, the bell
at l(m) has height c_m(S) - c_m(R) plus 1/q for every q-fold repetition of a shorter geodesic.

Part 1 reads the heights at t = l(m) and rounds.  Part 2 varies blur, mesh and cutoff and also solves for the counts by
least squares.  Part 3 repeats the readout for two further graphs with coarse P1 spectra.  Part 4 enumerates every
connected cubic ribbon graph with 14 vertices and cusp widths (24, 14, 4), removes those that disagree with the readout,
and then shows without any spectrum that the exact counts up to trace 61 determine each of these graphs up to mirror
image.  Part 5 compares the weights h(r) of this window with those of the dual filters of Sec. 6.7.  Part 6 checks the
number of graphs by random sampling.
The counts of the target graph enter only the comparison; the decoder uses the reference graph and the cusp widths.
"""
from collections import Counter
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
from ribbon import trace_multiplicities, cusp_widths, sigma, sigma_inv      # noqa: E402

INV = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'gaussian_echo'
S, R = 12, 5946                                       # target and reference graph
EPS = 0.035                                           # exp(-eps^2 r^2 / 2) = 2e-3 at r = 100
LAST = 18                                             # last trace read directly
C_P1 = 0.092                                          # common P1 shift measured in Sec. 6.7


def tau_of_seed(seed):
    from bmsurf import BMSurface
    return [int(x) for x in BMSurface.random(7, np.random.default_rng(seed)).tau]


def ell(m): return 2 * np.arccosh(np.asarray(m) / 2)


def load(name): return np.array(json.loads((INV / name).read_text())['eigenvalues'])


def slepc(seed, h, L): return load(f'cluster_results_slepc/n7_s{seed}_P2_h{h}_d7.0_L{L}_slepc.json')


def cosine_sum(lam, t, eps):
    r = np.sqrt((lam - 0.25).astype(complex))         # imaginary below 1/4
    w = np.exp(-eps ** 2 * r ** 2 / 2)
    return np.array([(np.cos(x * r) * w).real.sum() for x in np.atleast_1d(t)])


def scale(t, eps): return 2 * eps * np.sqrt(2 * np.pi) * np.sinh(t / 2) / t


def predicted(counts, t, eps):
    """Echogram of a graph with these counts: a bell for every lap of every primitive geodesic."""
    out = np.zeros_like(t)
    for m, c in counts.items():
        for q in range(1, 8):
            u = q * ell(m)
            out += c * np.exp(-(t - u) ** 2 / (2 * eps ** 2)) * ell(m) / np.sinh(u / 2) * np.sinh(t / 2) / t
    return out


def heights(lam_S, lam_R, c_R, eps, last):
    """Peak heights at l(m) for the target, repeated laps removed in increasing order of the trace."""
    ms = np.arange(3, last + 1); t = ell(ms)
    H = (cosine_sum(lam_S, t, eps) - cosine_sum(lam_R, t, eps)) * scale(t, eps) + predicted(c_R, t, eps)
    H = dict(zip(ms.tolist(), H))
    for m in ms.tolist():
        c, before, power, q = round(H[m]), m, m * m - 2, 2
        while power <= last:
            H[power] -= c / q
            before, power, q = power, m * power - before, q + 1
    return H


def least_squares(lam_S, lam_R, c_R, eps, last):
    """All counts at once from the curve, bells of neighbouring traces separated by least squares."""
    t = np.arange(1.5, ell(last) + 0.05, 0.008); ms = range(3, last + 4)       # three extra unknowns for the edge
    D = (cosine_sum(lam_S, t, eps) - cosine_sum(lam_R, t, eps)) * scale(t, eps)
    B = np.array([predicted({m: 1}, t, eps) for m in ms]).T
    x = np.linalg.lstsq(B, D, rcond=None)[0]
    return {m: x[i] + c_R[m] for i, m in enumerate(ms) if m <= last}


def verdict(est, truth):
    """Largest error up to trace 18 and the last trace up to which every count rounds correctly."""
    e = {m: abs(est[m] - truth[m]) for m in est}; good = 2
    for m in sorted(e):
        if e[m] >= 0.5: break
        good = m
    return max(v for m, v in e.items() if m <= LAST), good


# ------------------------------------------------------------------ all graphs with given cusp widths
class Search:
    """Involutions tau such that sigma = tau phi consists of 3-cycles, for a fixed face permutation phi.

    Starts at the shortest cusp.  A cusp met for the first time is entered at its first dart, so every graph is found
    4 / |Aut| times.  If two corners of a triangle are known, the third gluing is forced."""

    def __init__(self, widths):
        self.phi, self.back, self.cusp, self.first = [], [], [], []
        for c, k in enumerate(sorted(widths)):
            o = len(self.phi); self.first.append(o)
            self.phi += [o + (i + 1) % k for i in range(k)]; self.back += [o + (i - 1) % k for i in range(k)]
            self.cusp += [c] * k
        self.n = len(self.phi); self.tau = [-1] * self.n; self.trail = []; self.k0 = min(widths)

    def glue(self, p, q):
        tau = self.tau
        if tau[p] == q: return True
        if p == q or tau[p] >= 0 or tau[q] >= 0: return False
        tau[p] = q; tau[q] = p; self.trail.append(p)
        return self.close(self.back[p]) and self.close(self.back[q])

    def close(self, x):
        tau, phi = self.tau, self.phi
        y = tau[phi[x]]
        if y == x: return False
        z = tau[phi[y]]
        if z >= 0: return z != x and self.glue(phi[z], x)
        return tau[x] < 0 or self.glue(phi[y], self.back[tau[x]])

    def solutions(self, touched=1):
        tau = self.tau
        p = next((d for d in range(self.n) if tau[d] < 0 and touched >> self.cusp[d] & 1), None)
        if p is None:
            if 2 * len(self.trail) == self.n: yield tuple(tau)
            return
        for q in range(self.n):
            c = self.cusp[q]
            if q == p or tau[q] >= 0 or (not touched >> c & 1 and q != self.first[c]): continue
            mark = len(self.trail)
            if self.glue(p, q): yield from self.solutions(touched | 1 << c)
            while len(self.trail) > mark:
                s = self.trail.pop(); tau[tau[s]] = -1; tau[s] = -1

    def standard(self, tau, start):
        """tau in the labels d = 3v + s, numbered by a walk from the given dart."""
        phi, label, order = self.phi, [-1] * self.n, []

        def visit(d):
            for _ in range(3): label[d] = len(order); order.append(d); d = tau[phi[d]]
        visit(start); code = []
        for d in order:                               # grows while we walk
            if label[tau[d]] < 0: visit(tau[d])
            code.append(label[tau[d]])
        return tuple(code)


def canonical(tau, mirror=False):
    """Smallest code over all starting darts; comparable between graphs given in any numbering."""
    s = sigma_inv if mirror else sigma; best = None
    for start in range(len(tau)):
        label, order, code = [-1] * len(tau), [], []

        def visit(d):
            for _ in range(3): label[d] = len(order); order.append(d); d = s(d)
        visit(start)
        for d in order:
            if label[tau[d]] < 0: visit(tau[d])
            code.append(label[tau[d]])
        best = min(best, tuple(code)) if best else tuple(code)
    return best


def counts26(tau): return tuple(trace_multiplicities(list(tau), 26).values())


def counts61(tau): return tuple(trace_multiplicities(list(tau), 61).values())


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n'); w.writeheader(); w.writerows(rows)


def weights(rmax=100.0, h=0.015):
    """Largest |h(r)| for 0 < r < rmax of the dual filter chosen in Sec. 6.7 and of the Gaussian window, both normalised
    to one closed geodesic of trace m, and the support T of the dual filter against the smallest collar depth."""
    import slepc_eval as se
    rq = se.rq
    for key, val in se.CAL.items(): setattr(rq, key, val)
    rq.ELEMENT = 'P2'; rq._BASIS.clear(); rq._DK.clear()
    sig, _ = rq.ensemble_sigma(nsurf=300); r = np.linspace(0.01, rmax, 20001); collar = np.log(4) + 7.0; rows = []
    print(f'5. trace, dual support T (smallest collar depth {collar:.3f}), largest weight: dual, Gaussian')
    for m in range(3, 12):
        designs = [(d, T) for T in (ell(m) + f * (ell(m + 1) - ell(m)) for f in se.FR) if (d := rq.design(m, T, h, rmax, sig))]
        d, T = min(designs, key=lambda x: x[0]['err']); t = float(ell(m))
        dual = float(np.abs(se.hvals(r ** 2 + 0.25, T, d['alpha'])).max())
        gauss = float(np.abs(scale(t, EPS) * np.cos(r * t) * np.exp(-EPS ** 2 * r ** 2 / 2)).max())
        assert T < collar                             # condition of Sec. 6.3
        rows.append(dict(trace=m, T=round(float(T), 4), collar=round(float(collar), 4), dual=dual, gauss=gauss))
        print(f'   {m:3d} {T:7.3f} {dual:12.3f} {gauss:8.3f}')
    write('weights.csv', rows)


def sample(size=6_000_000, chunk=250_000, seed=2026):
    """Sum of 1/|Aut| over the graphs of part 4, estimated from random pairings of the 42 darts."""
    rng = np.random.default_rng(seed); n = 42; hits = 0
    step = np.array([sigma(d) for d in range(n)]); want = (4, 14, 24)
    for _ in range(size // chunk):
        order = np.argsort(rng.random((chunk, n), dtype=np.float32), axis=1).astype(np.int8)
        tau = np.empty_like(order); rows = np.arange(chunk)[:, None]
        tau[rows, order[:, ::2]] = order[:, 1::2]; tau[rows, order[:, 1::2]] = order[:, ::2]
        x = np.zeros(chunk, np.int64); width = np.zeros(chunk, np.int64)       # cusp of dart 0
        for k in range(1, max(want) + 1):
            x = step[tau[np.arange(chunk), x]]; width[(x == 0) & (width == 0)] = k
        for t in tau[np.isin(width, want)].astype(int).tolist():
            if sorted(cusp_widths(t)) != list(want): continue
            seen, todo = {0}, [0]
            while todo:
                d = todo.pop()
                for y in (sigma(d), t[d]):
                    if y not in seen: seen.add(y); todo.append(y)
            hits += len(seen) == n
    pairings = math.prod(range(1, n, 2)); classes = math.factorial(14) * 3 ** 14
    mass = hits / size * pairings / classes; err = mass / math.sqrt(hits)
    print(f'6. {hits} of {size} random pairings: sum of 1/|Aut| = {mass:.0f} +- {err:.0f}')
    (OUT / 'sample.json').write_text(json.dumps(dict(size=size, seed=seed, hits=hits, mass=mass, standard_error=err), indent=1))


def main():
    tau = {s: tau_of_seed(s) for s in (S, R, 457, 10504)}
    assert all(cusp_widths(t) == [24, 14, 4] for t in tau.values())
    true = {s: trace_multiplicities(t, 48) for s, t in tau.items()}
    fine = {s: slepc(s, '0.015', 10000) for s in (S, R)}; coarse = {s: slepc(s, '0.02', 10000) for s in (S, R)}

    # 1. direct readout, one mesh, no extrapolation, no shift correction
    H = heights(fine[S], fine[R], true[R], EPS, LAST); heard = {m: round(v) for m, v in H.items()}
    print('1. trace, length, height, heard, true')
    for m, v in H.items(): print(f'   {m:3d} {ell(m):8.4f} {v:8.3f} {heard[m]:4d} {true[S][m]:4d}')
    t = np.arange(1.62, 5.8301, 0.005)
    E = (cosine_sum(fine[S], t, EPS) - cosine_sum(fine[R], t, EPS)) * scale(t, EPS) + predicted(true[R], t, EPS)
    write('echogram.csv', [dict(t=round(float(a), 4), echo=round(float(b), 5)) for a, b in zip(t, E)])

    # 2. sensitivity to blur, mesh and cutoff
    def rich(a, b, h1, h2): q = (h1 / h2) ** 4; n = min(len(a), len(b)); return (q * b[:n] - a[:n]) / (q - 1)
    mid = {s: slepc(s, '0.025', 2550) for s in (S, R)}; low = {s: slepc(s, '0.03', 2550) for s in (S, R)}
    sets = [('h = 0.015', 100, fine), ('h = 0.02', 100, coarse),
            ('Richardson 0.02/0.015', 100, {s: rich(coarse[s], fine[s], .02, .015) for s in (S, R)}),
            ('h = 0.025', 50, mid), ('Richardson 0.03/0.025', 50, {s: rich(low[s], mid[s], .03, .025) for s in (S, R)})]
    rows = []; print('2. mesh, r_max, eps | direct: max error to 18, correct to | least squares: the same')
    for name, rmax, lam in sets:
        for eps in ((0.03, 0.035, 0.04, 0.05) if rmax == 100 else (0.05, 0.06, 0.07, 0.08)):
            a, b = (lam[s][lam[s] <= rmax ** 2 + 0.25] for s in (S, R))
            d = verdict(heights(a, b, true[R], eps, 24), true[S]); l = verdict(least_squares(a, b, true[R], eps, 44), true[S])
            rows.append(dict(mesh=name, r_max=rmax, eps=eps, direct_max_error_18=d[0], direct_correct_to=d[1],
                             lsq_max_error_18=l[0], lsq_correct_to=l[1]))
            print(f'   {name:22s} {rmax:4d} {eps:6.3f} | {d[0]:7.4f} {d[1]:3d} | {l[0]:8.5f} {l[1]:3d}')
    write('sensitivity.csv', rows)

    # 3. controls: coarse P1 spectra of Sec. 6.3, corrected for the common P1 shift only
    fix = lambda lam, h=0.06: (np.sqrt(1 + 4 * C_P1 * h * h * lam) - 1) / (2 * C_P1 * h * h)
    rows = []; ctl = {}; print('3. controls, P1, h = 0.06, 2000 eigenvalues, eps = 0.10, least squares')
    for s in (457, 10504, S):
        a, b = (load(f'cluster_results/n7_s{x}_h0.06_d5.5_N2000.json') for x in (s, R)); top = min(a[-1], b[-1])
        c = least_squares(fix(a[a < top]), fix(b[b < top]), true[R], 0.10, 12); ctl[s] = {m: round(c[m]) for m in range(3, 11)}
        rows += [dict(seed=s, trace=m, heard=c[m], true=true[s][m]) for m in range(3, 11)]
        print(f'   seed {s:5d}:', ' '.join(f'{c[m]:5.2f}' for m in range(3, 11)), ' true', [true[s][m] for m in range(3, 11)])
    write('controls.csv', rows)

    # 4. every graph with these cusps
    search = Search((24, 14, 4)); leaves = 0; graphs = {}
    for sol in search.solutions():
        leaves += 1; codes = [search.standard(sol, d) for d in range(search.k0)]; key = min(codes)
        if key not in graphs: graphs[key] = codes.count(key)                   # number of automorphisms
    aut = Counter(graphs.values()); print(f'4. {leaves} rooted solutions, {len(graphs)} graphs, automorphisms {dict(aut)}')
    keys = list(graphs)
    with mp.Pool() as pool: C = np.array(pool.map(counts26, keys, chunksize=200))
    funnel = []
    for s, h, last in ((S, heard, LAST), (457, ctl[457], 10), (10504, ctl[10504], 10), (R, {m: true[R][m] for m in range(3, 19)}, 18)):
        left = np.ones(len(keys), bool); line = [len(keys)]
        for m in range(3, last + 1):
            left &= C[:, m - 3] == h[m]; line.append(int(left.sum()))
            funnel.append(dict(target=s, trace=m, count=h[m], graphs_left=line[-1]))
        rest = {canonical(list(keys[i])) for i in np.flatnonzero(left)}
        own = {canonical(tau[s]), canonical(tau[s], mirror=True)}
        print(f'   seed {s:5d}: {line}  target and mirror image among them: {own <= rest}, nothing else: {own == rest}')
    write('graphs_left.csv', funnel)
    mirror = {}
    for i, k in enumerate(keys): mirror[i] = canonical(list(k)) == canonical(list(k), mirror=True)
    rows = []
    for M in (7, 8, 10, 13, 15, 18, 20, 22, 26):
        n = Counter(map(tuple, C[:, :M - 2])); u = sum(n[tuple(C[i, :M - 2])] == (1 if mirror[i] else 2) for i in range(len(keys)))
        rows.append(dict(traces_up_to=M, graphs=len(keys), determined=u, share=u / len(keys)))
        print(f'   traces up to {M:2d}: {u} of {len(keys)} graphs determined up to mirror image ({100 * u / len(keys):.1f} %)')
    # the graphs still open at trace 26, with all traces up to 61 (exact integers; this proves the proposition of Sec. 6.8)
    open26 = [i for i in range(len(keys)) if n[tuple(C[i])] != (1 if mirror[i] else 2)]
    with mp.Pool() as pool: long = dict(zip(open26, pool.map(counts61, [keys[i] for i in open26], chunksize=8)))
    for M in (32, 40, 50, 60, 61):
        n = Counter(v[:M - 2] for v in long.values()); rest = [i for i, v in long.items() if n[v[:M - 2]] != (1 if mirror[i] else 2)]
        u = len(keys) - len(rest); rows.append(dict(traces_up_to=M, graphs=len(keys), determined=u, share=u / len(keys)))
        print(f'   traces up to {M:2d}: {u} of {len(keys)} graphs determined up to mirror image ({100 * u / len(keys):.2f} %)')
        if M == 60: last = [(list(keys[i]), long[i][-1]) for i in rest]
    write('determined.csv', rows)
    print('   open at trace 60, with the count at trace 61:', *last, sep='\n      ')
    (OUT / 'last_pair.json').write_text(json.dumps([dict(tau=t, count_61=c) for t, c in last]))
    (OUT / 'summary.json').write_text(json.dumps(dict(rooted=leaves, graphs=len(keys), automorphisms={int(k): v for k, v in aut.items()},
        achiral=sum(mirror.values()), eps=EPS, heights={int(k): float(v) for k, v in H.items()}, heard=heard,
        true={int(k): int(v) for k, v in true[S].items() if k <= LAST}), indent=1))
    print('   achiral graphs:', sum(mirror.values()))
    weights()                                         # 5
    sample()                                          # 6


if __name__ == '__main__':
    main()
