"""Dual Selberg filters: B-spline basis, length lattice and geometric response (library).

For a target trace m* the dual filter is an even g supported in [-T, T] whose geometric response is the
Kronecker delta on the integer-trace length lattice ell(m) = 2 arcosh(m/2):

    K_m(g) = sum_{q >= 1, q ell(m) <= T} ell(m) g(q ell(m)) / sinh(q ell(m)/2) = delta_{m m*}
    for every primitive trace m with ell(m) <= T                         (iterates included).

By the relative trace identity, D_h = sum_m (c_m(S) - c_m(R)) K_m(g) = c_{m*}(S) - c_{m*}(R) exactly.
The coefficients are chosen in requirements.py (error model) and applied in real_test.py.
Fourier convention h(r) = int g(u) e^{iru} du, as in relative_decoder.py.
"""
import json, math
import numpy as np

P = 5                             # B-spline degree: h(r) = O(r^-(P+1))



def ell(m):
    return 2 * math.acosh(m / 2)


def iterate_traces(m, qmax):
    t = [2, m]
    for _ in range(qmax):
        t.append(m * t[-1] - t[-2])
    return t[1:qmax + 1]                           # traces of A^q, q = 1..qmax


def basis(T, nk):
    """Even B-splines of degree P with knot spacing du, all supported in [-T, T]."""
    du = T / (nk + (P + 1) / 2)
    centres = du * np.arange(nk)                    # u_k = k du, support [u_k - (P+1)du/2, u_k + (P+1)du/2]
    def g(u):
        u = np.atleast_1d(np.abs(u))[:, None]
        x = (u - centres[None, :]) / du; y = (u + centres[None, :]) / du
        return bspline(x) + np.where(centres[None, :] > 0, bspline(y), 0.0)
    def hfun(r):
        r = np.atleast_1d(r)[:, None]
        s = np.sinc(r * du / (2 * np.pi)) ** (P + 1) * du       # FT of one B-spline, ∫ e^{iru}
        return np.where(centres[None, :] > 0, 2 * s * np.cos(r * centres[None, :]), s)
    def dh(r):
        eps = 1e-4
        return (hfun(r + eps) - hfun(r - eps)) / (2 * eps)
    return g, hfun, dh


def bspline(x):
    """Centred cardinal B-spline of degree P (support [-(P+1)/2, (P+1)/2])."""
    n = P + 1; x = x + n / 2
    out = np.zeros_like(x, dtype=float)
    for k in range(n + 1):
        out += (-1) ** k * math.comb(n, k) * np.maximum(x - k, 0) ** P
    out /= math.factorial(P)
    return np.where((x > 0) & (x < n), out, 0.0)


def response_matrix(T, g):
    ms = [m for m in range(3, 200) if ell(m) <= T]
    rows = []
    for m in ms:
        row = 0
        for q, tq in enumerate(iterate_traces(m, 20), start=1):
            if q * ell(m) > T:
                break
            row = row + ell(m) * g(q * ell(m))[0] / math.sinh(q * ell(m) / 2)
        rows.append(row)
    return ms, np.array(rows)


