"""From eigenvalues ("levels") back to the semi-axes a <= b <= c."""

import numpy as np
from scipy.linalg import eigh

from galerkin import lowest, matrices

# The four vibrations of the story: their parity in x, y, z (1 means
# odd) and their number within the parity class.
FIRST = (0, 0, 0), 0   # no nodal surface: always level 1
LONG = (0, 0, 1), 0    # odd along the longest axis: level 2
SHORT = (1, 0, 0), 0   # odd along the shortest axis
EVEN = (0, 0, 0), 1    # even in all directions, not the first


def branch(axes, which, degree=26):
    """The eigenvalue of one vibration, wherever it is in the list,
    and its derivatives by the logarithms of the semi-axes."""
    odd, k = which
    parts = [K / s**2 for K, s in zip(matrices(degree, odd), axes)]
    lam, V = eigh(sum(parts), driver="evr", subset_by_index=(k, k))
    v = V[:, 0]
    return lam[0], np.array([-2 * v @ P @ v for P in parts])


def chart(axes, which, degree=26):
    """Logarithms of three vibrations and their Jacobian matrix."""
    lam, slope = zip(*(branch(axes, w, degree) for w in which))
    return np.log(lam), np.array(slope) / np.array(lam)[:, None]


def solve(value, start, target, steps=60):
    """Newton's method in the logarithms of the semi-axes."""
    p = np.log(np.asarray(start, float))
    for _ in range(steps):
        now, slope = value(np.exp(p))
        step = np.linalg.lstsq(slope, target - now, 1e-14)[0]
        p += step * min(1, 0.2 / np.abs(step).max())
        if np.abs(p).max() > 4:
            return None
        if np.abs(step).max() < 1e-11:
            return np.exp(p)
    return None


def ear(axes, which, degree=26):
    """Logarithms of the levels with these numbers (from 1), and
    their Jacobian matrix."""
    lam, slope, _ = lowest(axes, max(which), degree)
    pick = np.array(which) - 1
    return np.log(lam[pick]), slope[pick] / lam[pick, None]


def crease(b, degree=26):
    """The shape (1, b, c) where SHORT and EVEN have one level."""
    low, high = b, 1.9
    for _ in range(50):
        c = (low + high) / 2
        short, even = (branch((1, b, c), w, degree)[0]
                       for w in (SHORT, EVEN))
        low, high = (c, high) if short < even else (low, c)
    return np.array([1, b, c])


def twin(axes, degree=26):
    """The other body with the same levels 1, 2, and 4, or None.
    Newton's method starts at the crease."""
    a, b, c = axes
    if branch(axes, SHORT, degree)[0] < branch(axes, EVEN, degree)[0]:
        here, there = SHORT, EVEN
    else:
        here, there = EVEN, SHORT
    target = chart(axes, (FIRST, LONG, here), degree)[0]
    found = solve(lambda x: chart(x, (FIRST, LONG, there), degree),
                  a * crease(min(b / a, 1.65), degree), target)
    if found is None or np.any(np.diff(found) < 0):
        return None
    same = ear(found, (1, 2, 4), degree)[0] - target
    return found if np.abs(same).max() < 1e-9 else None
