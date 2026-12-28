"""An upper bound for the number of eigenvalues of an ellipsoid below
a threshold, with Crouzeix-Raviart elements.

Let P be a polyhedron with a mesh of tetrahedra of diameter <= h, and
mu_1 <= mu_2 <= ... the eigenvalues of the Crouzeix-Raviart elements.
Then the k-th Dirichlet eigenvalue of P satisfies
    lambda_k >= mu_k / (1 + kappa^2 h^2 mu_k),
    kappa^2 = 1/pi^2 + 1/120,
and an ellipsoid inside P has eigenvalues that are at least as large.
The same holds for each parity class on one octant, where a function
is free (even) or zero (odd) on the planes of symmetry."""

from itertools import permutations, product

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

KAPPA2 = 1 / np.pi**2 + 1 / 120
CLASSES = list(product((0, 1), repeat=3))


def octant(n):
    """Tetrahedra that cover the part of the unit ball with positive
    coordinates: vertices and corners."""
    index, points = {}, []

    def vertex(s):
        if s not in index:
            index[s] = len(points)
            p = np.array([s[0] - s[1], s[1] - s[2], s[2]], float)
            r = np.linalg.norm(p)
            points.append(p * p.sum() / (n * r) if r else p)
        return index[s]
    corners = []
    for cube in product(range(n), repeat=3):
        for way in permutations(range(3)):
            s, path = list(cube), [tuple(cube)]
            for i in way:
                s[i] += 1
                path.append(tuple(s))
            if all(q[0] >= q[1] >= q[2] for q in path):
                if way in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):
                    path[0], path[1] = path[1], path[0]
                corners.append([vertex(q) for q in path])
    return np.array(points), np.array(corners)


def polyhedron(axes, n):
    """The mesh, stretched so that it contains the octant of the
    ellipsoid: every outer triangle lies in a plane that does not
    meet the open unit ball."""
    p, t = octant(n)
    faces = np.sort(np.concatenate([
        np.delete(t, i, axis=1) for i in range(4)]), axis=1)
    faces, place, times = np.unique(
        faces, axis=0, return_inverse=True, return_counts=True)
    assert times.max() == 2
    place = place.reshape(4, -1).T  # face opposite to each corner
    rim = times == 1
    plane = np.array([rim & np.all(p[faces, i] == 0, axis=1)
                      for i in range(3)])
    outer = rim & ~plane.any(axis=0)
    a, b, c = p[faces[outer]].swapaxes(0, 1)
    normal = np.cross(b - a, c - a)
    distance = np.abs(np.sum(normal * a, axis=1)) / np.linalg.norm(
        normal, axis=1)
    p = p / (distance.min() * (1 - 1e-12))
    return p * axes, t, place, plane, outer


def matrices(p, t, place, size):
    """Stiffness and mass matrix of the elements."""
    edges = p[t[:, 1:]] - p[t[:, :1]]
    volume = np.linalg.det(edges) / 6
    assert volume.min() > 0  # no tetrahedron is folded over
    inverse = np.linalg.inv(edges).swapaxes(1, 2)
    grad = np.concatenate([-inverse.sum(axis=1, keepdims=True),
                           inverse], axis=1) * -3
    K = np.einsum("tid,tjd,t->tij", grad, grad, volume)
    M = np.einsum("ij,t->tij", 0.45 * np.eye(4) - 0.05, volume)
    row = np.repeat(place, 4, axis=1).ravel()
    col = np.tile(place, (1, 4)).ravel()
    return (sp.csc_matrix((X.ravel(), (row, col)), (size, size))
            for X in (K, M)), volume


def negative(A, slack):
    """The number of negative eigenvalues of A + slack is at most
    the number returned. A = L D L^T + E is computed, and the norm of
    E, with all rounding errors, has to be below the slack."""
    f = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0,
             options={"SymmetricMode": True})
    assert np.array_equal(f.perm_r, f.perm_c)
    order = np.argsort(f.perm_c)
    D = f.U.diagonal()
    LD = f.L @ sp.diags(D)
    E = abs(A[order][:, order] - LD @ f.L.T)
    size = abs(f.L) @ sp.diags(abs(D)) @ abs(f.L.T) + abs(
        A[order][:, order])
    longest = np.diff(f.L.tocsr().indptr).max()
    E = E + (longest + 10) * 2.0**-52 * size + 1e-12 * abs(
        A[order][:, order])  # the last term: errors in A itself
    norm = E.sum(axis=0).max()
    if not norm < slack:
        raise ArithmeticError(f"rounding {norm:.0e} > {slack:.0e}")
    return int(np.sum(D < 0))


def at_most(axes, threshold, n):
    """For each parity class, an upper bound for the number of
    eigenvalues below the threshold."""
    p, t, place, plane, outer = polyhedron(np.array(axes, float), n)
    (K, M), volume = matrices(p, t, place, len(outer))
    corner = p[t]
    h2 = max(np.sum((corner[:, i] - corner[:, j])**2, axis=1).max()
             for i in range(4) for j in range(i))
    loss = KAPPA2 * h2 * threshold
    sigma = threshold / (1 - loss) * (1 + 1e-9)
    more = 0.001  # K - (sigma + more) M is factorized instead
    slack = more * 0.25 * volume.min()
    bound = {}
    for odd in CLASSES:
        zero = outer | np.any(plane[np.array(odd) == 1], axis=0)
        A = (K - (sigma + more) * M)[~zero][:, ~zero]
        bound[odd] = negative(A.tocsc(), slack)
    return bound, len(t), h2**0.5, loss
