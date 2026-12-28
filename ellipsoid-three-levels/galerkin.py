"""Dirichlet eigenvalues of ellipsoids without a mesh.

x = a X, y = b Y, z = c Z maps the unit ball to the ellipsoid, and
the energy of a function u on the ball becomes
    |u_X|^2 / a^2 + |u_Y|^2 / b^2 + |u_Z|^2 / c^2 .
So three matrices that do not depend on the ellipsoid give the
spectra of all ellipsoids. The basis functions are polynomials,
    (1 - R^2) R^l P_n(2 R^2 - 1) Y_lm,
orthonormal on the ball and zero on its boundary. Reflections in the
coordinate planes split them into eight classes that do not mix."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_jacobi, roots_legendre

CLASSES = list(product((0, 1), repeat=3))  # odd in x, y, z?


def radial(degree):
    """For every l: the radial parts f of the basis functions and
    what a derivative makes of them: f' - l f / R belongs to
    harmonics of order l + 1, f' + (l + 1) f / R to order l - 1.
    Each row holds one function at Gauss nodes, times the root of
    its weight, so that products of rows are exact integrals."""
    t, w = roots_legendre(degree + 5)
    R, w = (t + 1) / 2, w / 2
    f, up, down = [], [], []
    for l in range(degree + 1):
        n = np.arange((degree - l) // 2 + 1)[:, None]
        P = eval_jacobi(n, 2, l + 0.5, 2 * R**2 - 1)
        dP = np.where(n > 0, eval_jacobi(
            np.maximum(n - 1, 0), 3, l + 1.5, 2 * R**2 - 1), 0)
        dP = dP * (n + l + 3.5) / 2
        g = (1 - R**2) * R**l * P
        u = R**l * (4 * R * (1 - R**2) * dP - 2 * R * P)
        scale = R * np.sqrt(w)
        size = np.linalg.norm(g * scale, axis=1)
        scale = scale / size[:, None]
        f.append(g * scale)
        up.append(u * scale)
        down.append((u + (2 * l + 1) * g / R) * scale)
    return f, up, down


def dz(l, m):
    """Y_lm -> coefficients of orders l + 1 and l - 1."""
    def up(l):
        return np.sqrt((l * l - m * m) / (4 * l * l - 1))
    return up(l + 1), up(l) if l else 0.0


def dplus(l, m):
    """The same for d/dx + i d/dy, which raises m by one."""
    return (-np.sqrt((l + m + 1) * (l + m + 2)
                     / ((2 * l + 1) * (2 * l + 3))),
            np.sqrt((l - m) * (l - m - 1) / (4 * l * l - 1))
            if l else 0.0)


def dminus(l, m):
    """The same for d/dx - i d/dy, which lowers m by one."""
    up, down = dplus(l, -m)
    return -up, -down


@lru_cache(maxsize=None)
def matrices(degree, odd):
    """The energies in x, y, and z for one class of functions."""
    _, up, down = radial(degree)
    # cos(m phi) is even in y, sin(m phi) odd; m gives the rest
    first = 1 if odd[1] else 0
    size, start = 0, {}
    for m in range(first, degree + 1):
        for l in range(m, degree + 1):
            fits = (m + odd[0] + odd[1], l + m + odd[2])
            if fits[0] % 2 == fits[1] % 2 == 0:
                start[l, m] = size
                size += len(up[l])
    total, z, mixed = np.zeros((3, size, size))

    def energy(l, c, k, d):
        """Integral of two derivatives with these coefficients."""
        if l == k:
            return (c[0] * d[0] * up[l] @ up[l].T
                    + c[1] * d[1] * down[l] @ down[l].T)
        if k == l + 2:
            return c[0] * d[1] * up[l] @ down[k].T
        return c[1] * d[0] * down[l] @ up[k].T

    for (l, m), i in start.items():
        rows = slice(i, i + len(up[l]))
        total[rows, rows] = (
            (l + 1) * up[l] @ up[l].T
            + l * down[l] @ down[l].T) / (2 * l + 1)
        for k in (l - 2, l, l + 2):
            if (k, m) in start:
                j = start[k, m]
                cols = slice(j, j + len(up[k]))
                z[rows, cols] = energy(l, dz(l, m), k, dz(k, m))
                if m == 1:  # the order -1 is the same function
                    mixed[rows, cols] = (-1)**first * -0.5 * energy(
                        l, dplus(l, -1), k, dminus(k, 1))
            if (k, m + 2) in start:
                j = start[k, m + 2]
                cols = slice(j, j + len(up[k]))
                part = (0.5 if m else 0.5**0.5) * energy(
                    l, dplus(l, m), k, dminus(k, m + 2))
                mixed[rows, cols] = part
                mixed[cols, rows] = part.T
    return (total - z + mixed) / 2, (total - z - mixed) / 2, z


def spectrum(axes, degree, top=None):
    """All eigenvalues of the ellipsoid that these polynomials give,
    or those up to `top`. They are upper bounds, up to rounding."""
    levels = []
    for odd in CLASSES:
        parts = zip(matrices(degree, odd), axes)
        H = sum(K / s**2 for K, s in parts)
        levels.append(eigh(
            H, eigvals_only=True, overwrite_a=True,
            subset_by_value=None if top is None else (0, top)))
        if degree > 40:
            matrices.cache_clear()  # they fill the memory
    return np.sort(np.concatenate(levels))


def lowest(axes, count, degree=20):
    """The first levels, their derivatives with respect to the
    logarithms of the semi-axes, and their classes."""
    found = []
    for odd in CLASSES:
        parts = [K / s**2
                 for K, s in zip(matrices(degree, odd), axes)]
        last = min(count, len(parts[0])) - 1
        lam, V = eigh(sum(parts), driver="evr",
                      subset_by_index=(0, last))
        slope = [-2 * np.sum(V * (P @ V), axis=0) for P in parts]
        found += zip(lam, np.transpose(slope), [odd] * len(lam))
    found.sort(key=lambda item: item[0])
    lam, slope, odd = zip(*found[:count])
    return np.array(lam), np.array(slope), odd
