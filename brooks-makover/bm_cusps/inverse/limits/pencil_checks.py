"""Worked examples of Secs. 6.1a-6.1d: heat trace, Hodge, equilateral cone metric, blind genus (n = 7, seed 12).

Needs the compact spectra with 400 eigenvalues (created on first run with run_bm.py, ~30 s):
    python inverse/limits/pencil_checks.py        (from bm_cusps/)
"""
import json, math, subprocess, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from ribbon import tau_from_pairs, SEED12

HERE = Path(__file__).resolve().parent
BM = HERE.parents[1]


def hodge():
    tau = tau_from_pairs(SEED12); n = len(tau)
    par = list(range(n))
    def f(x):
        while par[x] != x:
            x = par[x]
        return x
    for a in range(n):                      # corner (v,s) <-> dart 3v+s; side s runs corner s-1 -> corner s
        b = tau[a]; v, s = divmod(a, 3); w, sp = divmod(b, 3)
        par[f(3 * v + s)] = f(3 * w + (sp - 1) % 3); par[f(3 * v + (s - 1) % 3)] = f(3 * w + sp)
    cid = {c: i for i, c in enumerate(sorted({f(x) for x in range(n)}))}
    edges = [(a, tau[a]) for a in range(n) if a < tau[a]]
    B1 = np.zeros((len(cid), len(edges))); B2 = np.zeros((len(edges), n // 3))
    for e, (a, b) in enumerate(edges):
        v, s = divmod(a, 3)
        B1[cid[f(a)], e] += 1; B1[cid[f(3 * v + (s - 1) % 3)], e] -= 1
        B2[e, a // 3] += 1; B2[e, b // 3] -= 1
    assert np.allclose(B1 @ B2, 0)
    L1 = B1.T @ B1 + B2 @ B2.T
    nul = int(np.sum(np.linalg.eigvalsh(L1) < 1e-10))
    print('Hodge: V=%d E=%d F=%d, rank B1=%d, rank B2=%d, dim ker L1=%d'
          % (len(cid), len(edges), n // 3, np.linalg.matrix_rank(B1), np.linalg.matrix_rank(B2), nul))
    return nul


def compact_spectrum(h):
    path = HERE / f'compact_s12_h{h}_neig400.json'
    if not path.exists():
        subprocess.run([sys.executable, str(BM / 'run_bm.py'), '--n', '7', '--seed', '12', '--h', str(h), '--L0', '1.0',
                        '--T-ext', '5.0', '--neig', '400', '--W', '8', '--out', str(path), '--quiet'], check=True, cwd=BM)
    d = json.loads(path.read_text())
    return np.sort(np.array(d['eigs_compact'])), d['liouville']['area_compact'] / (4 * math.pi)


def heat():
    D = {}
    for h in (0.08, 0.06):
        lam, a = compact_spectrum(h)
        D[h] = {t: np.exp(-t * lam).sum() + a * np.exp(-t * lam[-1]) / t - a / t for t in (0.10, 0.15, 0.20, 0.30)}
    print('Heat trace (a from the computed area):')
    for t in (0.10, 0.15, 0.20, 0.30):
        R = (0.08 ** 2 * D[0.06][t] - 0.06 ** 2 * D[0.08][t]) / (0.08 ** 2 - 0.06 ** 2)
        print('  t=%.2f D(.08)=%.3f D(.06)=%.3f Richardson=%.3f prediction=%.3f g=%.2f'
              % (t, D[0.08][t], D[0.06][t], R, -2 / 3 + 2 * t / 15, 1 - 3 * (R - 2 * t / 15)))
    print('Blind fits (a fitted):')
    gs = []
    for h in (0.08, 0.06):
        lam, _ = compact_spectrum(h); Lam = lam[-1]
        for t0, t1 in ((0.05, 0.25), (0.08, 0.30), (0.10, 0.40)):
            ts = np.linspace(t0, t1, 40); H = np.array([np.exp(-t * lam).sum() for t in ts])
            XA = np.c_[(1 - np.exp(-ts * Lam)) / ts, np.ones_like(ts), ts]
            for X in (XA, np.c_[XA, 1 / ts ** 2]):
                c0 = np.linalg.lstsq(X, H, rcond=None)[0][1]; gs.append(1 - 3 * c0)
    print('  g in [%.2f, %.2f] over 2 meshes x 3 windows x 2 models' % (min(gs), max(gs)))


def cones():
    terms = [F(1, 12) * (F(2) / F(k, 3) - F(k, 3) / F(2)) for k in (24, 14, 4)]   # alpha = k pi / 3
    c0 = sum(terms)
    print('Equilateral metric: cone terms %s, c0 = %s = %.4f, naive g = %s = %.3f, Gauss-Bonnet chi = %s'
          % ([str(x) for x in terms], c0, float(c0), 1 - 3 * c0, float(1 - 3 * c0), sum(1 - F(k, 6) for k in (24, 14, 4))))


if __name__ == '__main__':
    assert hodge() == 6
    heat()
    cones()
