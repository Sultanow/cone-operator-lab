"""A-priori requirements for recovering the trace-m multiplicity with a dual Selberg filter.

Error model (validated on the trace-3 production data, see chirp_model.py):
 * P1 distortion common to target and reference: lambda_h = lambda (1 + C lambda h^2), C = 0.119
   (one constant, calibrated on h = 0.08/0.06/0.04; the h-ratios of the bias are reproduced).
   It turns the filter h into h~(r) = h(r~(r)); the decoder error is sum_m Dc_m [K_m(g~) - K_m(g)].
 * Non-common eigenvalue errors (meshes of target and reference are not congruent): rms
   KAPPA_NC * (P1 shift of r) + D0, with KAPPA_NC = 0.2, D0 = 1e-3 (assumed; checked on real data).
 * Unknown Dc_m = c_m(S) - c_m(R) of two independent random n = 7 surfaces: rms sigma_m from an ensemble.
 * Cut-off at r_max: int_{r_max}^inf h dDN = -h(r_max) DN(r_max) - int h' DN dr, with DN = N_S - N_R modelled
   as a stationary process (rms 1.3, slowly growing like r^0.2, correlation length 0.30; measured for
   seed 12 vs 5946 up to r = 25), giving an rms error.
Dual filter for trace m: even B-splines (degree 5) in [-T, T], response delta_{m m'} on all lattice
lengths ell(m') <= T (iterates included), coefficients minimise the quadratic surrogate of the
total error.  Requirement: total predicted rms error <= 0.15 (so 3 sigma < 1/2).

    python requirements.py  -> requirements.json (+ printed table)
"""
import json, math, time
import numpy as np
from ribbon import random_tau, connected, trace_multiplicities
from dual_filters import basis, response_matrix, ell, bspline

C_EFF = 0.119
P_DEG = 5
MM = 80                                     # traces entering the chirp error (ell(80) = 8.76)
RR = np.linspace(0, 400, 40001); DRR = RR[1] - RR[0]
WQ = np.full_like(RR, DRR); WQ[0] = WQ[-1] = DRR / 2
A_EFF = 41.5                                # effective area in N(r) ~ A r^2 / (4 pi) (from the h=0.06 spectra)


KAPPA_NC, D0 = 0.2, 1e-3       # non-common eigenvalue error: fraction of the P1 shift + absolute floor in r
SIG_N, LC = 1.3, 0.30          # rms and correlation length of N_S - N_R (seed 12 vs 5946, r <= 25)


def env(r):
    return SIG_N * (np.maximum(r, 1e-9) / 25.0) ** 0.2


ELEMENT = 'P1'                  # 'P2': lambda_h = lambda (1 + C_P2 lambda^2 h^4)
C_P2 = 1.2e-3                   # fitted on the fixed-domain P2 convergence study (p2/test_rates.py)


def chirp(r, h):
    lam = r ** 2 + 0.25
    rel = C_EFF * lam * h ** 2 if ELEMENT == 'P1' else C_P2 * lam ** 2 * h ** 4
    return np.sqrt(np.maximum(lam * (1 + rel) - 0.25, 0))


def lattice_points(umax):
    pts = []
    for m in range(3, MM + 1):
        for q in range(1, 40):
            if q * ell(m) > umax:
                break
            pts.append((m, q, q * ell(m)))
    return pts


def ensemble_sigma(nsurf=600, seed=11):
    rng = np.random.default_rng(seed); cs = []
    while len(cs) < nsurf:
        t = random_tau(7, rng)
        if connected(t):
            c = trace_multiplicities(t, MM); cs.append([c[m] for m in range(3, MM + 1)])
    cs = np.array(cs, float)
    return dict(zip(range(3, MM + 1), np.sqrt(2 * cs.var(axis=0)))), dict(zip(range(3, MM + 1), cs.mean(axis=0)))


_BASIS, _DK = {}, {}


def setup(T, h, nk=40):
    """Basis data cached per T (one entry), chirp-error operator cached per (T, h) (small)."""
    kT = round(T, 6)
    if kT not in _BASIS:
        _BASIS.clear(); _DK.clear()                       # keep memory bounded: one T at a time
        g, hfun, dh = basis(T, nk)
        ms, A = response_matrix(T, g)
        pts = lattice_points(umax=2.5 * T + 3)
        U = np.array([p[2] for p in pts])
        H = hfun(RR)
        cosm = np.cos(np.outer(RR, U)) * WQ[:, None] / math.pi
        G0 = cosm.T @ H
        exact = g(U)
        assert np.max(np.abs(G0 - exact)) < 1e-6 * max(1, np.abs(exact).max()), np.max(np.abs(G0 - exact))
        _BASIS[kT] = (g, hfun, ms, A, pts, U, H, np.gradient(H, RR, axis=0), cosm, G0)
    g, hfun, ms, A, pts, U, H, dH, cosm, G0 = _BASIS[kT]
    key = (kT, round(h, 6), ELEMENT)
    if key in _DK:
        return ms, A, _DK[key], H, dH
    G1 = cosm.T @ hfun(chirp(RR, h))
    # chirp-error operator: rows = primitive traces m <= MM, (K_m(g~) - K_m(g)) per basis function
    rows = {}
    for (m, q, L), d1, d0 in zip(pts, G1, G0):
        rows.setdefault(m, 0)
        rows[m] = rows[m] + ell(m) * (d1 - d0) / math.sinh(L / 2)
    dK = np.array([rows.get(m, np.zeros(H.shape[1])) for m in range(3, MM + 1)])
    _DK[key] = dK
    return ms, A, dK, H, dH


def design(mstar, T, h, rmax, sig):
    ms, A, dK, H, dH = setup(T, h)
    if mstar not in ms:
        return None
    S = np.array([sig[m] for m in range(3, MM + 1)])
    B = (dK * S[:, None] ** 2).T @ dK
    tail_w = (RR > rmax) * 2 * LC * env(RR) ** 2 * WQ
    dnc = KAPPA_NC * (chirp(RR, h) - RR) + D0                 # rms non-common error of r_j
    nc_w = (RR <= rmax) * dnc ** 2 * A_EFF / (2 * math.pi) * RR * WQ
    Q = B + (dH * tail_w[:, None]).T @ dH + (dH * nc_w[:, None]).T @ dH
    Q += 1e-14 * np.trace(Q) / len(Q) * np.eye(len(Q))
    e = np.array([1.0 if m == mstar else 0.0 for m in ms])
    K = np.block([[Q, A.T], [A, np.zeros((len(ms), len(ms)))]])
    alpha = np.linalg.lstsq(K, np.r_[np.zeros(len(Q)), e], rcond=None)[0][:len(Q)]
    if not np.allclose(A @ alpha, e, atol=1e-6):
        return None
    chirp_rms = float(np.sqrt(np.sum((S * (dK @ alpha)) ** 2)))
    hv = H @ alpha; hp = dH @ alpha
    i0 = np.searchsorted(RR, rmax)
    tail = float(math.sqrt((hv[i0] * env(rmax)) ** 2 + np.sum((hp ** 2 * 2 * LC * env(RR) ** 2 * WQ)[i0:])))
    noise = float(math.sqrt(np.sum(hp ** 2 * nc_w)))
    return dict(m=mstar, T=T, h=h, rmax=rmax, chirp_rms=chirp_rms, tail=tail, noise=noise,
                err=math.sqrt(chirp_rms ** 2 + tail ** 2 + noise ** 2), alpha=alpha)


if __name__ == '__main__':
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] == 'P2':
        ELEMENT = 'P2'
    t0 = time.time()
    sig, mean = ensemble_sigma()
    print('ensemble (600 random n=7 surfaces): mean c_m for m=3..12:', [round(mean[m], 2) for m in range(3, 13)])
    print('                                    rms of Dc_m          :', [round(sig[m], 2) for m in range(3, 13)])
    HS = np.geomspace(0.08, 0.003, 22) if ELEMENT == 'P1' else np.geomspace(0.16, 0.01, 22)
    RMAX = (25, 40, 60, 80, 120, 160)
    table = []
    for m in range(3, 11):
        Ts = [ell(m) + f * (ell(m + 1) - ell(m)) for f in (0.3, 0.55, 0.8)]
        res = {}                                     # (T, h, rmax) -> result
        now = None
        for T in Ts:
            r = design(m, T, 0.06 if ELEMENT == 'P1' else 0.12, 25.4, sig)
            if r and (now is None or r['err'] < now['err']):
                now = r
            for h in HS:
                for rmax in RMAX:
                    r = design(m, T, h, rmax, sig)
                    if r:
                        res[(T, h, rmax)] = r
        if now is None:
            print('m=%d: no admissible design at h=0.06' % m); continue
        row = dict(m=m, ell=ell(m), existing={k: v for k, v in now.items() if k != 'alpha'}, hmin={})
        for rmax in RMAX:
            ok = [r for (T, h, rm), r in res.items() if rm == rmax and r['err'] <= 0.15]
            row['hmin'][rmax] = ({k: v for k, v in max(ok, key=lambda r: (r['h'], -r['err'])).items() if k != 'alpha'}
                                 if ok else None)
        dof_ref = 17137 * (0.06 / 1) ** 2 if ELEMENT == 'P1' else 22755 * 0.12 ** 2      # DoF ~ dof_ref / h^2 (T_ext = 7)
        opts = [(dof_ref / v['h'] ** 2, A_EFF / (4 * math.pi) * k ** 2, k, v) for k, v in row['hmin'].items() if v]
        if opts:
            dof, nev, k, v = min(opts, key=lambda o: o[0] * o[1])
            row['cheapest'] = dict(rmax=k, h=v['h'], T=v['T'], dof_P1=dof, n_eig=nev, collar_depth_min=2 * v['T'])
        table.append(row)
        hm = ' '.join('%3d:%s' % (k, ('%.4f' % v['h']) if v else '  -   ') for k, v in row['hmin'].items())
        ch = row.get('cheapest') or {}
        print('m=%2d ell=%.3f | existing (h=.06/.12,r<=25.4): chirp %.2f cutoff %.2f noise %.2f | min h: %s | cheapest r_max=%s h=%s DoF=%s eig=%s  (%.0fs)'
              % (m, ell(m), now['chirp_rms'], now['tail'], now['noise'], hm, ch.get('rmax'), ch.get('h') and '%.4f' % ch['h'],
                 ch.get('dof_P1') and '%.1e' % ch['dof_P1'], ch.get('n_eig') and '%.0f' % ch['n_eig'], time.time() - t0),
              flush=True)
    json.dump(dict(C_eff=C_EFF, budget='sqrt(chirp_rms^2 + cutoff_rms^2) <= 0.15', spline_degree=P_DEG, A_eff=A_EFF,
                   sigma={str(k): v for k, v in sig.items()}, mean={str(k): v for k, v in mean.items()}, rows=table),
              open(__import__('pathlib').Path(__file__).with_name('requirements.json' if ELEMENT == 'P1' else 'requirements_P2.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
