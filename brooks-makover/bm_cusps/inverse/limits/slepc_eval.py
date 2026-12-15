"""Evaluation of the certified SLEPc spectra (Sec. 6.7): dispersion calibration, non-common error,
depth test and dual-filter decoding of the primitive multiplicities.

Input:  inverse/cluster_results_slepc/*_slepc.json (inverse/slurm/slepc_calibration.sbatch tasks 1-12,
        inverse/slurm/slepc_trace8.sbatch tasks 1-4, and the merged windows of inverse/slurm/slepc_trace10.sbatch,
        see inverse/merge_windows.py; the r <= 100 part runs only once those are present).
Output: inverse/limits/slepc_eval/*.csv and slepc_eval.json, tables on stdout (about 2 min).

    python inverse/limits/slepc_eval.py          (from bm_cusps/)
"""
import csv, glob, json, math, sys
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as Pnp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requirements as rq
from dual_filters import ell
from ribbon import trace_multiplicities
from chirp_model import tau_of_seed
from real_test import hvals

OUT = HERE / 'slepc_eval'
OUT.mkdir(exist_ok=True)
S, R = 12, 5946                                          # target and reference graph
BANDS = [(5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 40)]
FR = (0.3, 0.55, 0.8, 0.9, 0.95, 0.98)                  # support T = ell(m) + f (ell(m+1) - ell(m))
CAL = dict(C_EFF=0.092, C_P2=1.3e-3, KAPPA_NC=0.02, D0=1e-5)   # calibrated below (Sec. 6.7)


def load():
    spec = {}
    for f in sorted(glob.glob(str(HERE.parent / 'cluster_results_slepc' / '*_slepc.json'))):
        d = json.loads(Path(f).read_text())
        assert d['certified'], f
        spec[(d['seed'], d.get('element', 'P1'), d['h'], d['T_ext'], d['interval'][1])] = np.sort(d['eigenvalues'])
    return spec


def rr(lam):
    return np.sqrt(np.maximum(lam - 0.25, 0))


def write(name, rows):
    with open(OUT / name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def calibration(spec):
    """Reference: P2 Richardson in h^4 over h = 0.06, 0.04 (T_ext = 7, lambda <= 1600)."""
    k = lambda s, el, h: (s, el, h, 7.0, 1600.0)
    ref, refP1 = {}, {}
    for s in (S, R):
        a, b = spec[k(s, 'P2', 0.06)], spec[k(s, 'P2', 0.04)]; n = min(len(a), len(b)); q = 1.5 ** 4
        ref[s] = (q * b[:n] - a[:n]) / (q - 1)
        c, d = spec[k(s, 'P1', 0.03)], spec[k(s, 'P1', 0.02)]; n = min(len(c), len(d)); q = 1.5 ** 2
        refP1[s] = (q * d[:n] - c[:n]) / (q - 1)
    disp, nonc = [], []
    for lo, hi in BANDS:
        for s in (S, R):
            lr = ref[s]; r = rr(lr); n1 = min(len(refP1[s]), len(lr))
            sel = np.where((r >= lo) & (r < hi))[0]; s1 = sel[sel < n1]
            e03 = spec[k(s, 'P1', 0.03)][s1] / lr[s1] - 1; e02 = spec[k(s, 'P1', 0.02)][s1] / lr[s1] - 1
            e06 = spec[k(s, 'P2', 0.06)][sel] / lr[sel] - 1
            disp.append(dict(seed=s, r_lo=lo, r_hi=hi, n=len(sel), C_P1_h003=np.median(e03 / (lr[s1] * 0.03 ** 2)),
                             C_P1_h002=np.median(e02 / (lr[s1] * 0.02 ** 2)), ratio_e003_e002=np.median(e03 / e02),
                             C2_P2=np.median(e06 / (lr[sel] ** 2 * 0.06 ** 4)),
                             P1rich_minus_P2rich=np.median(refP1[s][s1] / lr[s1] - 1)))
    for el, h in (('P1', 0.03), ('P1', 0.02), ('P2', 0.06), ('P2', 0.04)):
        X, Y = [], []
        for s in (S, R):
            m = min(len(ref[s]), len(spec[k(s, el, h)])); r = rr(ref[s][:m]); e = spec[k(s, el, h)][:m] / ref[s][:m] - 1
            X.append(r[r >= 3]); Y.append(e[r >= 3])
        coef = Pnp.polyfit(np.concatenate(X), np.concatenate(Y), 6)       # common smooth shift, both graphs
        for lo, hi in BANDS:
            dev, sh = [], []
            for s in (S, R):
                m = min(len(ref[s]), len(spec[k(s, el, h)])); r = rr(ref[s][:m]); sel = (r >= lo) & (r < hi)
                sm = ref[s][:m][sel] * (1 + Pnp.polyval(r[sel], coef))
                dev.append(rr(spec[k(s, el, h)][:m][sel]) - rr(sm)); sh.append(rr(sm) - r[sel])
            dev, sh = np.concatenate(dev), np.concatenate(sh); rms = float(np.sqrt(np.mean(dev ** 2)))
            nonc.append(dict(element=el, h=h, r_lo=lo, r_hi=hi, mean_shift_r=float(np.mean(sh)), rms_noncommon_r=rms,
                             kappa=rms / float(np.mean(sh)), old_model_rms=0.2 * float(np.mean(sh)) + 1e-3))
    return disp, nonc


def correct(lam, h, C2=CAL['C_P2']):
    x = lam.copy()
    for _ in range(60):
        x = lam / (1 + C2 * x ** 2 * h ** 4)
    return x


def decoder(spec, cS, cR, sig, hc, hf, lam_max, rmax, traces, depths=()):
    for key, val in CAL.items():
        setattr(rq, key, val)
    rq.ELEMENT = 'P2'; rq._BASIS.clear(); rq._DK.clear()
    q = (hc / hf) ** 4; lc = rmax ** 2 + 0.25; rows = []

    def est(r, T, m, h, T_ext, corr):
        a, b = spec[(S, 'P2', h, T_ext, lam_max)], spec[(R, 'P2', h, T_ext, lam_max)]
        if corr:
            a, b = correct(a, h), correct(b, h)
        return cR[m] + hvals(a[a <= lc], T, r['alpha']).sum() - hvals(b[b <= lc], T, r['alpha']).sum()

    for m in traces:
        best = None
        for f in FR:                                     # blind choice: smallest predicted rms
            T = ell(m) + f * (ell(m + 1) - ell(m))
            r = rq.design(m, T, hf, rmax, sig)
            if r and (best is None or r['err'] < best[0]['err']):
                best = (r, T, f)
        r, T, f = best
        ec, ef = est(r, T, m, hc, 7.0, True), est(r, T, m, hf, 7.0, True)
        rc, rf = est(r, T, m, hc, 7.0, False), est(r, T, m, hf, 7.0, False)
        row = dict(trace=m, truth=cS[m], f=f, T=T, pred_rms=r['err'], pred_shift=r['chirp_rms'], pred_cutoff=r['tail'],
                   pred_noncommon=r['noise'], corr_coarse=ec, corr_fine=ef,
                   corr_richardson=(q * ef - ec) / (q - 1), raw_richardson=(q * rf - rc) / (q - 1))
        for d in depths:
            row[f'corr_fine_Text{d}'] = est(r, T, m, hf, d, True)
        rows.append(row)
    return rows


def dispersion_high(spec, h1=0.02, h2=0.015, lam_max=10000.5):
    """P2 constant C2 from the mesh pair alone, per r band: (lam(h1) / lam(h2) - 1) / (lam^2 (h1^4 - h2^4))."""
    rows = []
    for s in (S, R):
        a, b = spec[(s, 'P2', h1, 7.0, lam_max)], spec[(s, 'P2', h2, 7.0, lam_max)]; n = min(len(a), len(b))
        a, b = a[:n], b[:n]; r = rr(b)
        for lo in range(10, 100, 10):
            sel = (r >= lo) & (r < lo + 10)
            rows.append(dict(seed=s, r_lo=lo, r_hi=lo + 10, n=int(sel.sum()),
                             C2_P2=float(np.median((a[sel] / b[sel] - 1) / (b[sel] ** 2 * (h1 ** 4 - h2 ** 4))))))
    return rows


def noncommon_high(spec, h1=0.02, h2=0.015, lam_max=10000.5):
    """Non-common error up to r = 100, as in calibration(): deviation of each eigenvalue from one smooth shift
    curve fitted to both graphs, against the Richardson reference in h^4 of the same pair (so only error
    components that scale like h^4 are seen)."""
    q = (h1 / h2) ** 4; ref = {}
    for s in (S, R):
        a, b = spec[(s, 'P2', h1, 7.0, lam_max)], spec[(s, 'P2', h2, 7.0, lam_max)]; n = min(len(a), len(b))
        ref[s] = (q * b[:n] - a[:n]) / (q - 1)
    rows = []
    for h in (h1, h2):
        lam = {s: spec[(s, 'P2', h, 7.0, lam_max)][:len(ref[s])] for s in (S, R)}
        X = np.concatenate([rr(ref[s]) for s in (S, R)]); Y = np.concatenate([lam[s] / ref[s] - 1 for s in (S, R)])
        fit = np.polynomial.Polynomial.fit(X[X >= 3], Y[X >= 3], 6)        # common smooth shift, both graphs
        for lo in range(10, 100, 10):
            dev, sh = [], []
            for s in (S, R):
                r = rr(ref[s]); sel = (r >= lo) & (r < lo + 10); sm = ref[s][sel] * (1 + fit(r[sel]))
                dev.append(rr(lam[s][sel]) - rr(sm)); sh.append(rr(sm) - r[sel])
            dev, sh = np.concatenate(dev), np.concatenate(sh); rms = float(np.sqrt(np.mean(dev ** 2)))
            rows.append(dict(element='P2', h=h, r_lo=lo, r_hi=lo + 10, mean_shift_r=float(np.mean(sh)), rms_noncommon_r=rms,
                             kappa=rms / float(np.mean(sh)), model_rms=CAL['KAPPA_NC'] * float(np.mean(sh)) + CAL['D0']))
    return rows


def show(title, rows, cols):
    print('\n' + title)
    print('  '.join('%10s' % c[:10] for c in cols))
    for r in rows:
        print('  '.join(('%10.4g' % r[c]) if isinstance(r[c], float) else '%10s' % r[c] for c in cols))


if __name__ == '__main__':
    spec = load()
    disp, nonc = calibration(spec)
    write('slepc_dispersion_calibration.csv', disp); write('slepc_noncommon_error.csv', nonc)
    show('dispersion constants (median per r band)', [d for d in disp if d['seed'] == S],
         ['r_lo', 'r_hi', 'C_P1_h003', 'C_P1_h002', 'ratio_e003_e002', 'C2_P2', 'P1rich_minus_P2rich'])
    show('non-common error in r', nonc, ['element', 'h', 'r_lo', 'r_hi', 'mean_shift_r', 'rms_noncommon_r', 'old_model_rms'])
    cS = trace_multiplicities(tau_of_seed(S), 20); cR = trace_multiplicities(tau_of_seed(R), 20)
    sig, _ = rq.ensemble_sigma(nsurf=300)
    d40 = decoder(spec, cS, cR, sig, 0.06, 0.04, 1600.0, 39.9, range(3, 10), depths=(5.5, 8.5))
    write('slepc_decoder_rmax40_refinedT.csv', d40)
    show('decoder, r <= 39.9, P2 h = 0.06 / 0.04 (+ depth test at h = 0.04)', d40,
         ['trace', 'truth', 'f', 'pred_rms', 'corr_coarse', 'corr_fine', 'corr_richardson', 'raw_richardson',
          'corr_fine_Text5.5', 'corr_fine_Text8.5'])
    d50 = decoder(spec, cS, cR, sig, 0.03, 0.025, 2550.0, 50.0, range(3, 11))
    write('slepc_decoder_rmax50_P2_h003_h0025.csv', d50)
    show('decoder, r <= 50, P2 h = 0.03 / 0.025', d50,
         ['trace', 'truth', 'f', 'pred_rms', 'corr_coarse', 'corr_fine', 'corr_richardson', 'raw_richardson'])
    extra = {}
    if all((s, 'P2', h, 7.0, 10000.5) in spec for s in (S, R) for h in (0.02, 0.015)):
        dh = dispersion_high(spec)
        write('slepc_dispersion_P2_h002_h0015.csv', dh)
        show('P2 constant C2 from the pair h = 0.02 / 0.015 alone (median per r band)', dh,
             ['seed', 'r_lo', 'r_hi', 'n', 'C2_P2'])
        nh = noncommon_high(spec)
        write('slepc_noncommon_P2_h002_h0015.csv', nh)
        show('non-common error in r up to r = 100 (reference: Richardson over h = 0.02 / 0.015)', nh,
             ['h', 'r_lo', 'r_hi', 'mean_shift_r', 'rms_noncommon_r', 'kappa', 'model_rms'])
        d100 = decoder(spec, cS, cR, sig, 0.02, 0.015, 10000.5, 100.0, range(3, 12))
        write('slepc_decoder_rmax100_P2_h002_h0015.csv', d100)
        show('decoder, r <= 100, P2 h = 0.02 / 0.015', d100,
             ['trace', 'truth', 'f', 'pred_rms', 'corr_coarse', 'corr_fine', 'corr_richardson', 'raw_richardson'])
        show('predicted rms by part (h = 0.015; the shift part is removed by the correction)', d100,
             ['trace', 'pred_rms', 'pred_shift', 'pred_cutoff', 'pred_noncommon'])
        extra = dict(dispersion_r100=dh, noncommon_r100=nh, decoder_r100=d100)
    (OUT / 'slepc_eval.json').write_text(json.dumps(dict(calibrated_model=CAL, dispersion=disp, noncommon=nonc,
                                                          decoder_r40=d40, decoder_r50=d50, **extra),
                                                     indent=1, default=float) + '\n')
