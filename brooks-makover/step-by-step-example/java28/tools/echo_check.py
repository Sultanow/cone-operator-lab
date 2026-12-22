"""Independent NumPy check of the Java echo readout.

1. Seed 12 against reference 5946, certified P2 spectra up to r = 100 (h = 0.015 and Richardson with h = 0.02):
   all loop counts up to trace 44, by least squares on Gaussian peaks.
2. Controls: seeds 457, 10504 and 12 against 5946 with coarse P1 spectra (h = 0.06, 2000 eigenvalues).

Run from step-by-step-example/java28:   python tools/echo_check.py
The true counts of the unknown graph are used only for the comparison at the end.
"""
import json
import sys
from pathlib import Path
import numpy as np

BM = Path(__file__).resolve().parents[3] / 'bm_cusps'
if len(sys.argv) > 1: BM = Path(sys.argv[1])
sys.path[:0] = [str(BM / 'inverse' / 'limits'), str(BM)]
from ribbon import trace_multiplicities                  # noqa: E402
from bmsurf import BMSurface                             # noqa: E402


def graph(seed): return [int(x) for x in BMSurface.random(7, np.random.default_rng(seed)).tau]
def length(m): return 2 * np.arccosh(m / 2)
def eigenvalues(path): return np.array(json.loads((BM / 'inverse' / path).read_text())['eigenvalues'])


def sound(lam, t, eps):
    r = np.sqrt((lam - 0.25).astype(complex))            # imaginary below 1/4
    w = np.exp(-eps ** 2 * r ** 2 / 2)
    return np.array([(np.cos(x * r) * w).real.sum() for x in t])


def readout(target, reference, ref_counts, eps, last):
    """Loop counts of the target for traces 3 .. last."""
    t = np.arange(1.5, length(last) + 0.05, 0.008)
    diff = sound(target, t, eps) - sound(reference, t, eps)
    bell = lambda u: np.exp(-u ** 2 / (2 * eps ** 2)) / (2 * eps * np.sqrt(2 * np.pi))
    traces = range(3, last + 4)                          # three more unknowns absorb the edge of the window
    B = np.array([sum(length(m) / np.sinh(q * length(m) / 2) * bell(t - q * length(m)) for q in range(1, 6))
                  for m in traces]).T
    x = np.linalg.lstsq(B, diff, rcond=None)[0]
    return np.array([x[i] + ref_counts[m] for i, m in enumerate(traces) if m <= last])


LAST = 44
true = {s: trace_multiplicities(graph(s), LAST + 4) for s in (12, 5946, 457, 10504)}
S = 'cluster_results_slepc/n7_s%d_P2_h%s_d7.0_L10000_slepc.json'
fine = {s: eigenvalues(S % (s, '0.015')) for s in (12, 5946)}
coarse = {s: eigenvalues(S % (s, '0.02')) for s in (12, 5946)}
rich = {s: (lambda a, b: a + (a - b) / ((4 / 3) ** 4 - 1))(fine[s][:len(coarse[s])], coarse[s][:len(fine[s])]) for s in fine}
for name, lam in (('h = 0.015', fine), ('Richardson', rich)):
    for eps in (0.03, 0.035, 0.04):
        c = readout(lam[12], lam[5946], true[5946], eps, LAST)
        t = np.array([true[12][m] for m in range(3, LAST + 1)]); err = abs(c - t)
        wrong = [m for m in range(3, LAST + 1) if err[m - 3] >= 0.5]
        print(f'{name:11s} blur {eps:.3f}: largest error up to trace 18: {err[:16].max():.4f}, '
              f'up to trace {LAST}: {err.max():.4f}, wrong after rounding: {wrong or "none"}')

print('\nControls: P1, h = 0.06, 2000 eigenvalues, blur 0.10, corrected for the common P1 shift (C = 0.092)')
P = 'cluster_results/n7_s%d_h0.06_d5.5_N2000.json'
C, h = 0.092, 0.06
fix = lambda lam: (np.sqrt(1 + 4 * C * h * h * lam) - 1) / (2 * C * h * h)
for s in (457, 10504, 12):
    a, b = eigenvalues(P % s), eigenvalues(P % 5946); top = min(a[-1], b[-1])
    c = readout(fix(a[a < top]), fix(b[b < top]), true[5946], 0.10, 12)
    print(f'seed {s:5d}, traces 3-10: heard', ' '.join(f'{v:6.2f}' for v in c[:8]), ' true', [true[s][m] for m in range(3, 11)])
