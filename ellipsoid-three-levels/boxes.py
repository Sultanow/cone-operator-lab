"""Boxes, by hand: an exact pair with the same levels 1, 2, and 4.

A box with sides pi / sqrt(A) >= pi / sqrt(B) >= pi / sqrt(C) has the
eigenvalues l^2 A + m^2 B + n^2 C with l, m, n = 1, 2, 3, ..."""

from fractions import Fraction as Q
from itertools import product


def levels(box, count=6):
    return sorted(sum(n * n * s for n, s in zip(way, box))
                  for way in product(range(1, 9), repeat=3))[:count]


def twin(A, B, C):
    return A, C - A, A + B


if __name__ == "__main__":
    pair = Q(1), Q(2), Q(5, 2)
    for box in (pair, twin(*pair)):
        print("A, B, C =", *map(float, box),
              "  levels", *map(float, levels(box)))
    tried = 0
    for a, b, c in product(range(1, 41), repeat=3):
        A, B, C = Q(1), Q(b, 12), Q(c, 12)
        if a == 1 and B <= C and 2 * A <= C < A + B and (
                3 * C < 8 * A):
            p, q = levels((A, B, C)), levels(twin(A, B, C))
            assert p[0] == q[0] and p[1] == q[1] and p[3] == q[3]
            assert sorted(twin(A, B, C)) != [A, B, C]
            tried += 1
    print(f"{tried} further boxes checked: levels 1, 2, 4 agree")
    print("three levels are not enough for long boxes:")
    for box in ((Q(1), Q(3), Q(5)), (Q(1), Q(4), Q(4))):
        print("A, B, C =", *map(float, box),
              "  levels", *map(float, levels(box)))
