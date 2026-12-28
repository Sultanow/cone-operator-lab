"""Computer-assisted proof: the ellipsoid with semi-axes 1, 1.3, 1.69
and another one, not congruent to it, have the same first, second,
and fourth Dirichlet eigenvalue.

Ellipsoids are given by x = (1/a^2, 1/b^2, 1/c^2). Every eigenvalue
of A(x) = -sum x_i d_i^2 on the unit ball increases in each x_i, and
the lowest one of a parity class, and the sum of its lowest two, are
concave in x. So a few certified values bound all derivatives."""

import time
from fractions import Fraction as Q

import numpy as np
from flint import fmpq

from certificate import candidate, enclose
from count import at_most
from galerkin import lowest

NAMES = {(0, 0, 0): "even", (0, 0, 1): "odd in z",
         (0, 1, 0): "odd in y", (0, 1, 1): "odd in y, z",
         (1, 0, 0): "odd in x"}
BODY = Q(1), Q(100, 169), Q(10000, 28561)     # 1, 1.3, 1.69
TWIN = tuple(Q(round(1 / s**2 * 10**13), 10**13) for s in (
    0.897831607867, 1.655134375918, 1.685568057272))
RADIUS = Q(2, 10**7)  # of the box around TWIN, in x
STEP = Q(1, 10**4)    # for the differences
THRESHOLD = 15.78     # above level 5, below level 6 of the twin


def value(x, odd, k, degree=18, cache={}):
    """An interval that contains an eigenvalue of a parity class. It
    is number k (from 0) as soon as the count confirms it."""
    key = x, odd, k
    if key not in cache:
        axes = [float(s)**-0.5 for s in x]
        lam, _, parity = lowest(axes, 8, 26)
        near = [s for s, o in zip(lam, parity) if o == odd][k]
        exact = [fmpq(s.numerator, s.denominator) for s in x]
        cache[key] = enclose(
            candidate(exact, odd, near, degree), exact)
    return cache[key]


def show(name, interval):
    low, high = interval
    print(f"  {name:22}{float((low + high) / 2):.10f} "
          f"+- {float((high - low) / 2):.0e}", flush=True)


def confirm(smallest, largest, expected, threshold, n=24):
    """All ellipsoids with smallest <= x <= largest have exactly the
    expected number of eigenvalues below the threshold, per class."""
    for (odd, k) in expected:  # at least: they increase in x
        assert value(largest, odd, k)[1] < threshold
    for odd in {o for o, _ in expected}:  # not the same one twice
        own = [value(largest, o, k) for o, k in expected if o == odd]
        assert all(p[1] < q[0] for p, q in zip(own, own[1:]))
    axes = [float(s)**-0.5 * (1 + 1e-9) for s in smallest]
    bound, elements, h, loss = at_most(axes, threshold, n)
    print(f"  at most {sum(bound.values())} eigenvalues below "
          f"{threshold}: {elements} elements, h = {h:.3f}, "
          f"loss {100 * loss:.1f} %")
    for odd in bound:
        assert bound[odd] == sum(o == odd for o, _ in expected)


def shift(x, r, i=None, step=0):
    return tuple(s + r + (step if j == i else 0)
                 for j, s in enumerate(x))


def numbered(x, odd):
    """The first eigenvalue of a class, or the first two of the even
    class, at a point where the count holds: as many eigenvalues are
    below the threshold as there are disjoint intervals."""
    found = [value(x, odd, k) for k in range(2 if odd == EVEN else 1)]
    assert found[-1][1] < THRESHOLD
    assert all(p[1] < q[0] for p, q in zip(found, found[1:]))
    return found


def slopes(function):
    """Intervals for the derivatives of an increasing concave
    function on the whole box, from its values at seven points."""
    top = function(shift(TWIN, RADIUS))[1]
    out = []
    for i in range(3):
        up = function(shift(TWIN, -RADIUS, i, STEP))[0]
        down = function(shift(TWIN, -RADIUS, i, -STEP))[0]
        out.append(((up - top) / STEP, (top - down) / STEP))
    return out


def times(p, q):
    ends = [a * b for a in p for b in q]
    return min(ends), max(ends)


def plus(*terms):
    return sum(t[0] for t in terms), sum(t[1] for t in terms)


EVEN, LONG, SHORT, MIDDLE, BOTH = (
    (0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 1, 1))

def prove():
    start = time.time()
    print("body, semi-axes 1, 1.3, 1.69")
    levels = [(EVEN, 0), (LONG, 0), (MIDDLE, 0), (SHORT, 0),
              (EVEN, 1)]
    confirm(BODY, BODY, levels, 16.11)
    found = [value(BODY, *w) for w in levels]
    for number, (w, interval) in enumerate(zip(levels, found), 1):
        show(f"level {number}, {NAMES[w[0]]}", interval)
    assert all(p[1] < q[0] for p, q in zip(found, found[1:]))
    target = found[0], found[1], found[3]

    print("box around the twin, semi-axes",
          *(f"{float(s)**-0.5:.10f}" for s in TWIN))
    levels = [(EVEN, 0), (LONG, 0), (MIDDLE, 0), (EVEN, 1),
              (BOTH, 0)]
    # the count covers all points at which a value is used below
    confirm(shift(TWIN, -RADIUS - STEP), shift(TWIN, RADIUS + STEP),
            levels, THRESHOLD)
    ends = [(value(shift(TWIN, -RADIUS), *w)[0],
             value(shift(TWIN, RADIUS), *w)[1]) for w in levels]
    for number, (w, interval) in enumerate(zip(levels, ends), 1):
        show(f"level {number}, {NAMES[w[0]]}", interval)
    assert all(p[1] < q[0] for p, q in zip(ends, ends[1:]))

    first = slopes(lambda x: numbered(x, EVEN)[0])
    second = slopes(lambda x: numbered(x, LONG)[0])
    pair = slopes(lambda x: plus(*numbered(x, EVEN)))
    fourth = [(p[0] - q[1], p[1] - q[0])
              for p, q in zip(pair, first)]
    J = [first, second, fourth]
    middle = np.array([[float(p + q) / 2 for p, q in row]
                       for row in J])
    print("Jacobian matrix of levels 1, 2, 4 on the box")
    for row, exact in zip(middle, J):
        print("  " + "".join(f"{m:10.4f}" for m in row)
              + "   +- " + f"{max(float(q - p) for p, q in exact) / 2:.4f}")
    C = [[Q(round(c * 10**9), 10**9) for c in row]
         for row in np.linalg.inv(middle)]

    # Krawczyk: |C (F(TWIN) - target)| + |1 - C J| r < r
    (one, four), (two,) = numbered(TWIN, EVEN), numbered(TWIN, LONG)
    here = one, two, four
    miss = [(p[0] - q[1], p[1] - q[0]) for p, q in zip(here, target)]
    worst = 0
    for i in range(3):
        move = plus(*(times((C[i][k],) * 2, miss[k])
                      for k in range(3)))
        spread = Q(0)
        for j in range(3):
            e = plus(*(times((C[i][k],) * 2, J[k][j])
                       for k in range(3)))
            unit = int(i == j)
            spread += max(abs(e[0] - unit), abs(e[1] - unit))
        size = max(map(abs, move)) / RADIUS + spread
        print(f"  x_{i + 1}: shift {float(max(map(abs, move))):.1e}, "
              f"contraction {float(spread):.3f}, "
              f"together {float(size):.3f} of the radius")
        worst = max(worst, size)
    assert worst < 1
    print("PROVED: exactly one x in the box has the levels 1, 2, 4 of"
          f"\nthe body   ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    prove()
