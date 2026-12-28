"""Checks of the proof: known answers, and claims that must fail."""

import unittest
from fractions import Fraction as Q
from math import pi

import numpy as np
from flint import fmpq
from scipy.optimize import brentq
from scipy.special import spherical_jn

import count
import theorem
from certificate import candidate, enclose, mean
from galerkin import CLASSES, lowest
from inverse import EVEN, FIRST, LONG, chart


def ball(top):
    """Eigenvalues of the unit ball up to `top`, with the order l."""
    out = []
    for l in range(12):
        grid = np.linspace(0.5, top**0.5, 400)
        f = spherical_jn(l, grid)
        out += [(brentq(lambda r: spherical_jn(l, r), a, b)**2, l)
                for a, b, s, t in zip(grid, grid[1:], f, f[1:])
                if s * t < 0]
    return sorted(out)


def members(odd, l):
    """How many of the 2 l + 1 harmonics are in a parity class."""
    count = 0
    for m in range(l + 1):  # cos(m phi) and, for m > 0, sin(m phi)
        for sine in range(2 if m else 1):
            parity = (m + sine) % 2, sine, (l + m) % 2
            count += parity == odd
    return count


class Proof(unittest.TestCase):
    def test_ball_is_enclosed(self):
        one = [fmpq(1)] * 3
        for odd, true in (((0, 0, 0), pi**2),
                          ((0, 0, 1), 20.190728556426629)):
            low, high = enclose(candidate(one, odd, true, 18), one)
            self.assertTrue(low <= true <= high or  # rounding of `true`
                            abs(float(low) - true) < 1e-13)
            self.assertLess(high - low, 1e-8)

    def test_candidates_vanish_on_the_sphere(self):
        u = candidate([fmpq(1), fmpq(2), fmpq(3)], (0, 0, 1), 20, 8)
        for p in np.random.default_rng(0).normal(size=(5, 3)):
            p /= np.linalg.norm(p)
            self.assertAlmostEqual(sum(
                float(s) * np.prod(p**np.array(e))
                for e, s in u.items()), 0, 9)
        self.assertGreater(mean(u, u), 0)

    def test_count_is_never_too_small(self):
        levels = ball(80)
        for threshold in (9, 12, 25, 35, 45, 70):
            bound = count.at_most((1, 1, 1), threshold, 10)[0]
            for odd in CLASSES:
                self.assertGreaterEqual(bound[odd], sum(
                    members(odd, l) for lam, l in levels
                    if lam < threshold))

    def test_count_against_galerkin(self):
        for axes in ((1, 1.3, 1.69), (0.9, 1.6, 1.7), (1, 1.1, 3)):
            lam, _, odd = lowest(axes, 40, 30)
            for threshold in (12, 17, 24):
                bound = count.at_most(axes, threshold, 12)[0]
                for c in CLASSES:
                    self.assertGreaterEqual(bound[c], sum(
                        o == c for x, o in zip(lam, odd)
                        if x < threshold))

    def test_slopes_contain_the_derivatives(self):
        axes = [float(s)**-0.5 for s in theorem.TWIN]
        lam, by_log = chart(axes, (FIRST, LONG, (EVEN[0], 1)))
        true = by_log * np.exp(lam)[:, None] * -0.5 / np.array(
            [float(s) for s in theorem.TWIN])
        rows = [theorem.slopes(lambda x: theorem.numbered(
            x, theorem.EVEN)[0]), theorem.slopes(
            lambda x: theorem.numbered(x, theorem.LONG)[0])]
        for row, exact in zip(rows, true):
            for (low, high), d in zip(row, exact):
                self.assertTrue(low < d < high)

    def fails(self, **changes):
        old = {k: getattr(theorem, k) for k in changes}
        try:
            for k, v in changes.items():
                setattr(theorem, k, v)
            with self.assertRaises(AssertionError):
                theorem.prove()
        finally:
            for k, v in old.items():
                setattr(theorem, k, v)

    def test_a_wrong_body_is_refused(self):
        self.fails(BODY=(Q(1), Q(100, 169), Q(1000, 2857)))

    def test_a_wrong_twin_is_refused(self):
        x = theorem.TWIN
        self.fails(TWIN=(x[0] + Q(1, 10**5), x[1], x[2]))

    def test_a_threshold_above_level_six_is_refused(self):
        self.fails(THRESHOLD=17.2)


if __name__ == "__main__":
    unittest.main()
