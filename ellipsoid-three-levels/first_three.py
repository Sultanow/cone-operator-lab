"""Do the levels 1, 2, 3 determine an ellipsoid? Two experiments."""

from itertools import product

import numpy as np

from galerkin import lowest
from inverse import ear, solve

if __name__ == "__main__":
    shapes = [(1, b, b * q) for b, q in product(
        np.linspace(1.01, 4, 40), np.linspace(1.01, 5, 40))]
    for which in ((1, 2, 3), (1, 2, 4)):
        det = np.array([np.linalg.det(ear(x, which)[1])
                        for x in shapes])
        print(f"levels {which}: {np.sum(det < 0)} of {len(shapes)} "
              f"shapes with a negative determinant, smallest "
              f"absolute value {np.abs(det).min():.0e}")
    rng = np.random.default_rng(0)
    same = other = lost = 0
    for _ in range(200):
        axes = np.sort(np.exp(rng.uniform(0, np.log(3), 3)))
        target = np.log(lowest(axes, 3, 20)[0])
        for _ in range(5):
            start = np.sort(axes * np.exp(rng.normal(0, 0.3, 3)))
            found = solve(lambda x: ear(x, (1, 2, 3), 20), start,
                          target)
            if found is None:
                lost += 1
            elif np.allclose(np.sort(found), axes, rtol=1e-5):
                same += 1
            else:
                other += 1
    print(f"200 random ellipsoids, 5 starts each: {same} times the "
          f"same axes, {other} times others, {lost} times no "
          "convergence")
