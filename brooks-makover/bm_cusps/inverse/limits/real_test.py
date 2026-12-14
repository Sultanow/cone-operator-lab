"""Apply dual Selberg filters to the existing production spectra (seed 12 vs reference 5946,
h = 0.06, T_ext = 7, 2000 modes each) and compare with the enumerated multiplicities.

Two variants: raw P1 eigenvalues, and dispersion-corrected eigenvalues
lambda = (sqrt(1 + 4 C h^2 lambda_h) - 1) / (2 C h^2) with the calibrated C = 0.119.
The decoder uses the reference counts (from the reference ribbon graph) but never the target graph.
"""
import json, math
from pathlib import Path
import numpy as np
from ribbon import trace_multiplicities
from chirp_model import tau_of_seed
from dual_filters import basis, ell
import requirements as rq

D = str(Path(__file__).resolve().parents[1] / 'cluster_results') + '/'
HMESH = 0.06


def load(f):
    return np.sort(np.array(json.load(open(D + f))['eigenvalues']))


def correct(lam, C=rq.C_EFF, h=HMESH):
    return (np.sqrt(1 + 4 * C * h * h * lam) - 1) / (2 * C * h * h)


def hvals(lam, T, alpha, nk=40):
    g, hfun, _ = basis(T, nk)
    out = np.zeros(len(lam))
    pos = lam >= 0.25
    out[pos] = hfun(np.sqrt(lam[pos] - 0.25)) @ alpha
    u = np.linspace(0, T, 20001); gu = g(u) @ alpha; du = u[1] - u[0]
    for i in np.nonzero(~pos)[0]:                       # imaginary r = i s: h = 2 int_0^T g cosh(s u) du
        s = math.sqrt(0.25 - lam[i])
        f = gu * np.cosh(s * u)
        out[i] = 2 * du * (f.sum() - 0.5 * (f[0] + f[-1]))
    return out


if __name__ == '__main__':
    S = load('n7_s12_h0.06_d7.0_N2000.json'); Rf = load('n7_s5946_h0.06_d7.0_N2000.json')
    lam_cut = min(S[-1], Rf[-1]); rmax = math.sqrt(lam_cut - 0.25)
    cS = trace_multiplicities(tau_of_seed(12), 20); cR = trace_multiplicities(tau_of_seed(5946), 20)
    sig, _ = rq.ensemble_sigma(nsurf=300)
    print('common cutoff r_max = %.2f' % rmax)
    print(' m  truth  ref | raw estimate (pred. rms) | dispersion-corrected (pred. rms) | T')
    rows = []
    for m in range(3, 9):
        best = None
        for f in (0.3, 0.55, 0.8):
            T = ell(m) + f * (ell(m + 1) - ell(m))
            for hdes in (HMESH, HMESH / 2):          # design assuming full / quarter residual chirp
                r = rq.design(m, T, hdes, rmax, sig)
                if r and (best is None or r['err'] < best[0]['err']):
                    best = (r, T, hdes)
        r, T, hdes = best
        est = {}
        for name, (a, b) in (('raw', (S, Rf)), ('corr', (correct(S), correct(Rf)))):
            cut = lam_cut if name == 'raw' else correct(np.array([lam_cut]))[0]
            a = a[a <= cut]; b = b[b <= cut]
            dc = hvals(a, T, r['alpha']).sum() - hvals(b, T, r['alpha']).sum()
            est[name] = cR[m] + dc
        pr_raw = rq.design(m, T, HMESH, rmax, sig)
        rows.append(dict(m=m, truth=cS[m], ref=cR[m], raw=est['raw'], corrected=est['corr'], T=T,
                         pred_raw=pr_raw['err'] if pr_raw else None, pred_corr=r['err']))
        print('%2d  %4d  %4d | %8.3f  (%.2f)          | %8.3f  (%.2f)                    | %.3f'
              % (m, cS[m], cR[m], est['raw'], rows[-1]['pred_raw'] or float('nan'), est['corr'], r['err'], T))
    grid = np.linspace(0.5, rmax, 500)
    rs = lambda l: np.sqrt(np.maximum(l - .25, 0))
    dN = np.array([np.sum(rs(S) <= x) - np.sum(rs(Rf) <= x) for x in grid])
    print('counting-function difference N_S - N_R up to r_max: max |.| = %d, rms = %.2f' % (np.abs(dN).max(), dN.std()))
    json.dump(rows, open(Path(__file__).with_name('real_test.json'), 'w'), indent=1, default=float)
