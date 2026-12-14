"""Dual Selberg filters on P2 spectra of the matched pair (seed 12 vs reference 5946, T_ext = 7, fixed domain).

One filter per trace (designed with the P2 error model at the common cutoff r <= 25) is applied to the
P2 spectra at h = 0.12 and 0.08; Richardson extrapolation in h^4.  Raw and dispersion-corrected
eigenvalues (lambda_h = lambda (1 + C2 lambda^2 h^4)).  Only reference counts enter the decoder.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
LIM = HERE.parent / 'inverse' / 'limits'
sys.path.insert(0, str(LIM))
import requirements as rq
from dual_filters import ell
from real_test import hvals
from ribbon import trace_multiplicities
from chirp_model import tau_of_seed

rq.ELEMENT = 'P2'
HS = (0.12, 0.08)
RCUT = 25.0


def load(seed, h):
    return np.sort(np.array(json.loads((HERE / 'results' / f'n7_s{seed}_P2_h{h:.2f}_d7.0.json').read_text())['eigenvalues']))


def correct(lam, h, C2=rq.C_P2):
    x = lam.copy()
    for _ in range(50):
        x = lam / (1 + C2 * x ** 2 * h ** 4)
    return x


if __name__ == '__main__':
    spectra = {h: (load(12, h), load(5946, h)) for h in HS}
    cS = trace_multiplicities(tau_of_seed(12), 20); cR = trace_multiplicities(tau_of_seed(5946), 20)
    sig, _ = rq.ensemble_sigma(nsurf=300)
    rows = []
    print(' m truth | raw h=.12   .08 | Richardson | corrected h=.12  .08 | Richardson | pred. rms (h=.08)')
    for m in range(3, 10):
        best = None
        for f in (0.3, 0.55, 0.8):
            T = ell(m) + f * (ell(m + 1) - ell(m))
            r = rq.design(m, T, HS[-1], RCUT, sig)
            if r and (best is None or r['err'] < best[0]['err']):
                best = (r, T)
        r, T = best
        est = {'raw': [], 'corr': []}
        lam_cut = RCUT ** 2 + 0.25
        for h in HS:
            S, Rf = spectra[h]
            for name in ('raw', 'corr'):
                a, b = (S, Rf) if name == 'raw' else (correct(S, h), correct(Rf, h))
                a = a[a <= lam_cut]; b = b[b <= lam_cut]
                est[name].append(cR[m] + hvals(a, T, r['alpha']).sum() - hvals(b, T, r['alpha']).sum())
        out = dict(m=m, truth=cS[m], T=T, pred_rms=r['err'])
        for name in ('raw', 'corr'):
            e = est[name]
            rich = (HS[0] ** 4 * e[1] - HS[1] ** 4 * e[0]) / (HS[0] ** 4 - HS[1] ** 4)
            out[name] = dict(per_mesh=e, richardson=rich)
        rows.append(out)
        print('%2d %4d | %7.3f %7.3f | %7.3f | %7.3f %7.3f | %7.3f | %.2f'
              % (m, cS[m], *out['raw']['per_mesh'], out['raw']['richardson'], *out['corr']['per_mesh'],
                 out['corr']['richardson'], r['err']))
    json.dump(rows, open(HERE / 'results' / 'p2_decoder_test.json', 'w'), indent=1, default=float)
