"""Intervals that provably contain an eigenvalue of an ellipsoid, in
rational arithmetic from end to end.

The ellipsoid is given by the rational numbers x = (1/a^2, 1/b^2,
1/c^2). In coordinates of the unit ball, -Laplace becomes
    A(x) = -x_1 d1^2 - x_2 d2^2 - x_3 d3^2 .
If u vanishes on the sphere, some eigenvalue of A(x) lies within
|A(x) u - lam u| / |u| of any number lam, and if u belongs to a
parity class, so does that eigenvalue. For a polynomial u with
rational coefficients both norms are rational up to a common factor.
Polynomials are dictionaries from exponents to coefficients."""

import math
from fractions import Fraction
from functools import lru_cache
from itertools import product

from flint import arb_mat, ctx, fmpq


def odd_factorial(n):
    return math.prod(range(n, 0, -2))


@lru_cache(maxsize=None)
def moment(i, j, k):
    """The mean of x^i y^j z^k over the unit ball."""
    if i % 2 or j % 2 or k % 2:
        return fmpq(0)
    top = 3 * math.prod(odd_factorial(n - 1) for n in (i, j, k))
    return fmpq(top, odd_factorial(i + j + k + 3))


def mean(p, q):
    """The mean of the product of two polynomials."""
    return sum((s * t * moment(a + d, b + e, c + f)
                for (a, b, c), s in p.items()
                for (d, e, f), t in q.items()), fmpq(0))


def apply(p, x):
    """A(x) p"""
    out = {}
    for e, s in p.items():
        for i in range(3):
            if e[i] > 1:
                f = e[:i] + (e[i] - 2,) + e[i + 1:]
                out[f] = (out.get(f, fmpq(0))
                          - s * e[i] * (e[i] - 1) * x[i])
    return out


def enclose(u, x):
    """(low, high) around an eigenvalue. This is the part that has
    to be right."""
    Au, size = apply(u, x), mean(u, u)
    lam = mean(Au, u) / size
    square = mean(Au, Au) / size - lam**2  # of the residual
    ratio = Fraction(int(square.p), int(square.q))
    r = Fraction(math.isqrt(
        ratio.numerator * 10**80 // ratio.denominator) + 1, 10**40)
    lam = Fraction(int(lam.p), int(lam.q))
    return lam - r, lam + r


def candidate(x, odd, near, degree):
    """A polynomial of the parity class `odd`, zero on the sphere,
    close to the eigenfunction with an eigenvalue close to `near`,
    by inverse iteration. It needs no proof."""
    basis = []
    for e in product(range(degree // 2 + 1), repeat=3):
        f = tuple(2 * i + o for i, o in zip(e, odd))
        if sum(f) <= degree:
            u = {f: fmpq(1)}  # times 1 - X^2 - Y^2 - Z^2
            for i in range(3):
                u[f[:i] + (f[i] + 2,) + f[i + 1:]] = fmpq(-1)
            basis.append(u)
    ctx.prec = 600
    images = [apply(u, x) for u in basis]
    n, shift = len(basis), fmpq(round(near * 10**6), 10**6)
    M = [[mean(u, v) for v in basis] for u in basis]
    A = [[mean(w, v) for v in basis] for w in images]
    H = arb_mat(n, n, [A[i][j] - shift * M[i][j]
                       for i in range(n) for j in range(n)])
    M = arb_mat(n, n, [m for row in M for m in row])
    v = arb_mat(n, 1, [1] * n)
    for _ in range(4):
        v = H.solve(M * v)
        largest = max((abs(v[i, 0]) for i in range(n)), key=float)
        v = v * (1 / largest)
    out = {}
    for i, u in enumerate(basis):
        c = fmpq((v[i, 0] * 10**60).mid().floor().unique_fmpz(),
                 10**60)
        for e, s in u.items():
            out[e] = out.get(e, fmpq(0)) + c * s
    return out
