"""Error model for the relative Selberg decoder with P1 spectra.

If target and reference eigenvalues carry the same distortion lambda_h = lambda (1 + C lambda h^2), the
measured relative trace of a filter h is exactly D(h~) with h~(r) = h(r~(r)), r~^2 + 1/4 = (r^2 + 1/4)(1 + C (r^2 + 1/4) h^2).
By the relative trace identity, D(h~) - D(h) = sum_m Dc_m [K_m(g~) - K_m(g)], g~ = inverse Fourier transform of h~.
Dc_m = c_m(target) - c_m(reference) is known exactly from the ribbon graphs (validation only).
"""
import json, math
from pathlib import Path
import numpy as np
from ribbon import tau_from_pairs, SEED12, trace_multiplicities

C_P1 = 0.087
RR = np.linspace(0, 800, 400001); DRR = RR[1] - RR[0]


def ell(m):
    return 2 * math.acosh(m / 2)


def chirp(r, h):
    lam = r ** 2 + 0.25
    return np.sqrt(np.maximum(lam * (1 + C_P1 * lam * h ** 2) - 0.25, 0))


def ift(hvals, u):
    """g(u) = (1/pi) int_0^inf h(r) cos(r u) dr  (h even, convention h = int g e^{iru} du)."""
    w = np.full_like(RR, DRR); w[0] = w[-1] = DRR / 2
    return np.array([np.sum(w * hvals * np.cos(RR * x)) for x in np.atleast_1d(u)]) / math.pi


def iterates(m, qmax=12):
    t = [2, m]
    for _ in range(qmax):
        t.append(m * t[-1] - t[-2])
    return t[1:qmax + 1]


def response(gfun_vals, dc, Mmax):
    """sum over primitive traces m and iterates q of dc_m ell(m) g(q ell(m)) / sinh(q ell(m)/2)."""
    tot = 0.0
    for m in range(3, Mmax + 1):
        if dc.get(m, 0) == 0:
            continue
        for q in range(1, 12):
            L = q * ell(m)
            if L > 2 * ell(Mmax):
                break
            tot += dc[m] * ell(m) * gfun_vals(L) / math.sinh(L / 2)
    return tot


def paper_h(r, a=1.8, b=0.75, p=4):
    return 2 * a * np.sinc(a * r / np.pi) * np.sinc(b * r / (p * np.pi)) ** p


def tau_of_seed(seed, n=7):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # bm_cusps
    from bmsurf import BMSurface
    return [int(x) for x in BMSurface.random(n, np.random.default_rng(seed)).tau]


if __name__ == '__main__':
    from ribbon import trace_multiplicities
    from ribbon import cusp_widths
    t12, tR = tau_of_seed(12), tau_of_seed(5946)
    assert t12 == tau_from_pairs(SEED12) and cusp_widths(t12) == cusp_widths(tR) == [24, 14, 4]
    MM = 150
    c12, cR = trace_multiplicities(t12, MM), trace_multiplicities(tR, MM)
    dc = {m: c12[m] - cR[m] for m in range(3, MM + 1)}
    w = 0.4972325992250564
    us = np.linspace(0, 2 * ell(MM), 6000)
    g0 = ift(paper_h(RR), us); gi0 = lambda L: np.interp(L, us, g0)
    print('exact relative trace / w = %.6f (enumerated count 2)' % (response(gi0, dc, MM) / w))
    for C in (0.087, 0.119):
        C_P1 = C
        for h, obs in ((0.08, 0.146386), (0.06, 0.078305), (0.04, 0.034185)):
            g1 = ift(paper_h(chirp(RR, h)), us); gi1 = lambda L: np.interp(L, us, g1)
            pred = (response(gi1, dc, MM) - response(gi0, dc, MM)) / w
            print('C=%.3f h=%.2f: predicted trace-3 bias %.4f, observed %.4f' % (C, h, pred, obs))
