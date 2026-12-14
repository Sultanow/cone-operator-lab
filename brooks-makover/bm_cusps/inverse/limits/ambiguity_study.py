"""How much of a ribbon graph do the cusp widths and trace multiplicities determine? (n = 7)

N uniform random connected pairings tau (configuration model, as in the paper).  For each cutoff M
the observable data are D_M = (cusp widths, c_3, ..., c_M).  We count pairs of samples with equal
D_M that are NOT isomorphic ribbon graphs (orientation-preserving or mirror), giving the collision
probability p_M = #pairs / binom(N, 2).  Since there are about 41!!/(14! 3^14) = 3.1e7 labelled
pairings per relabelling class, p_M * 3.1e7 estimates how many other n = 7 ribbon graphs share the
data of a typical surface.

    python ambiguity_study.py [N] [M]   -> ambiguity_n7.json
"""
import sys, json, math, time
import numpy as np
from collections import defaultdict
from multiprocessing import Pool
from ribbon import random_tau, connected, trace_multiplicities, cusp_widths, canonical_form

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
MMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 50


def work(seed):
    rng = np.random.default_rng(seed)
    while True:
        t = random_tau(7, rng)
        if connected(t):
            break
    c = trace_multiplicities(t, MMAX)
    return hash(canonical_form(t)), tuple(cusp_widths(t)), tuple(c[m] for m in range(3, MMAX + 1))


if __name__ == '__main__':
    t0 = time.time()
    with Pool(2) as p:
        res = p.map(work, range(1000, 1000 + N), chunksize=200)
    print('enumerated %d surfaces in %.0f s' % (N, time.time() - t0))
    taus = [r[0] for r in res]
    pairs_total = N * (N - 1) / 2
    out = dict(N=N, MMAX=MMAX, cutoffs=[], labelled_classes=3.145e7)
    for M in list(range(3, 21)) + list(range(22, MMAX + 1, 2)):
        groups = defaultdict(list)
        for i, (t, k, c) in enumerate(res):
            groups[(k, c[:M - 2])].append(i)
        coll = iso = 0
        for g in groups.values():
            if len(g) < 2:
                continue
            allp = len(g) * (len(g) - 1) // 2
            cls = defaultdict(int)
            for i in g:
                cls[taus[i]] += 1                  # canonical-form hash (isomorphism up to orientation)
            same = sum(v * (v - 1) // 2 for v in cls.values())
            iso += same; coll += allp - same
        unique = sum(1 for g in groups.values() if len(g) == 1) / N
        out['cutoffs'].append(dict(M=M, ell=2 * math.acosh(M / 2), distinct=len(groups), unique_fraction=unique,
                                   noniso_pairs=coll, iso_pairs=iso, p_coll=coll / pairs_total,
                                   expected_other_graphs=coll / pairs_total * 3.145e7))
        r = out['cutoffs'][-1]
        print('M=%2d ell<=%.3f distinct=%6d unique=%.4f noniso_pairs=%9d iso_pairs=%4d p=%.2e  E[#other]=%.2e'
              % (M, r['ell'], r['distinct'], unique, coll, iso, r['p_coll'], r['expected_other_graphs']))
    json.dump(out, open(__import__('pathlib').Path(__file__).with_name('ambiguity_n7.json'), 'w'), indent=1)
