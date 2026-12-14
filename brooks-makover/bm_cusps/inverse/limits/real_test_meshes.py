"""Dual filters on the three deep production pairs (T_ext = 7; h = 0.06, 0.04, 0.03; seed 12 vs 5946).

One filter per trace (designed for h = 0.03 at the common cutoff r <= 25) is applied to every mesh, so that
the estimates can be extrapolated in h^2: three-point fit c* + d h^2 and Richardson on h = 0.04, 0.03.
Raw P1 eigenvalues and dispersion-corrected eigenvalues (C = 0.119) are reported.  The decoder uses only
the reference counts; target counts are printed for evaluation.
"""
import json, math
from pathlib import Path
import numpy as np
from ribbon import trace_multiplicities
from chirp_model import tau_of_seed
from dual_filters import ell
import requirements as rq
from real_test import hvals

D = Path(__file__).resolve().parents[1] / 'cluster_results'
MESHES = [(0.06, 2000), (0.04, 4000), (0.03, 5000)]
RCUT = 25.0


def load(seed, h, N):
    return np.sort(np.array(json.loads((D / f'n7_s{seed}_h{h:.2f}_d7.0_N{N}.json').read_text())['eigenvalues']))


def correct(lam, h, C=rq.C_EFF):
    return (np.sqrt(1 + 4 * C * h * h * lam) - 1) / (2 * C * h * h)


if __name__ == '__main__':
    spectra = {h: (load(12, h, N), load(5946, h, N)) for h, N in MESHES}
    cS = trace_multiplicities(tau_of_seed(12), 20); cR = trace_multiplicities(tau_of_seed(5946), 20)
    sig, _ = rq.ensemble_sigma(nsurf=300)
    rows = []
    print(' m truth | raw h=.06   .04    .03 | fit c*  Richardson | corrected h=.06  .04  .03 | fit c*  Richardson | pred rms (h=.03)')
    for m in range(3, 9):
        best = None
        for f in (0.3, 0.55, 0.8):
            T = ell(m) + f * (ell(m + 1) - ell(m))
            r = rq.design(m, T, 0.03, RCUT, sig)
            if r and (best is None or r['err'] < best[0]['err']):
                best = (r, T)
        r, T = best
        est = {'raw': [], 'corr': []}
        for h, _ in MESHES:
            S, Rf = spectra[h]
            lam_cut = RCUT ** 2 + 0.25
            for name in ('raw', 'corr'):
                a, b = (S, Rf) if name == 'raw' else (correct(S, h), correct(Rf, h))
                a = a[a <= lam_cut]; b = b[b <= lam_cut]
                est[name].append(cR[m] + hvals(a, T, r['alpha']).sum() - hvals(b, T, r['alpha']).sum())
        hs = np.array([h for h, _ in MESHES]); out = dict(m=m, truth=cS[m], T=T, pred_rms_h003=r['err'])
        for name in ('raw', 'corr'):
            e = np.array(est[name])
            fit = np.polyfit(hs ** 2, e, 1)[1]
            rich = (hs[1] ** 2 * e[2] - hs[2] ** 2 * e[1]) / (hs[1] ** 2 - hs[2] ** 2)
            out[name] = dict(per_mesh=e.tolist(), fit=float(fit), richardson=float(rich))
        rows.append(out)
        print('%2d %4d | %7.3f %7.3f %7.3f | %7.3f %7.3f | %7.3f %7.3f %7.3f | %7.3f %7.3f | %.2f'
              % (m, cS[m], *out['raw']['per_mesh'], out['raw']['fit'], out['raw']['richardson'],
                 *out['corr']['per_mesh'], out['corr']['fit'], out['corr']['richardson'], r['err']))
    json.dump(rows, open(Path(__file__).with_name('real_test_meshes.json'), 'w'), indent=1, default=float)
