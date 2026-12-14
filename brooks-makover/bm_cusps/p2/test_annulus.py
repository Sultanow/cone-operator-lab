"""Exact test: cusp annulus {x in R/kZ, 1 <= y <= e^2}, density 1/y^2, Dirichlet at both ends.
For k = 0.5 the lowest eigenvalues are the x-independent modes lambda_n = 1/4 + (n pi / 2)^2."""
import math, sys
from pathlib import Path
import numpy as np
import scipy.sparse.linalg as spla
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmp2 import p2_enrich, assemble_p2, restrict_free, assemble_p1

def annulus(nx, ny, k=0.5, logb=2.0):
    """Structured periodic mesh in (x, t = log y): nodes (i, j), i mod nx."""
    idx = lambda i, j: (i % nx) + nx * j
    tri, xy = [], []
    for j in range(ny):
        for i in range(nx):
            y0, y1 = math.exp(logb * j / ny), math.exp(logb * (j + 1) / ny)
            x0, x1 = k * i / nx, k * (i + 1) / nx
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tri += [[a, b, c], [a, c, d]]
            xy += [[(x0, y0), (x1, y0), (x1, y1)], [(x0, y0), (x1, y1), (x0, y1)]]
    nn = nx * (ny + 1)
    dirichlet = np.array([idx(i, 0) for i in range(nx)] + [idx(i, ny) for i in range(nx)])
    return dict(nn=nn, tri=np.array(tri), xy=np.array(xy, float), central=np.zeros(len(tri), bool),
                curved={}, dirichlet=dirichlet)

exact = np.array([0.25 + (n * math.pi / 2) ** 2 for n in range(1, 6)])
print('exact      ', np.round(exact, 8))
for ny in (8, 16, 32):
    m = annulus(nx=4, ny=ny)
    p2 = p2_enrich(m); K, M = assemble_p2(p2)
    K, M, _ = restrict_free(K, M, p2['nn'], p2['dirichlet'])
    v2 = np.sort(spla.eigsh(K, 5, M, sigma=0, which='LM')[0])
    K1, M1 = assemble_p1(m); K1, M1, _ = restrict_free(K1, M1, m['nn'], m['dirichlet'])
    v1 = np.sort(spla.eigsh(K1, 5, M1, sigma=0, which='LM')[0])
    print('ny=%2d  P1 rel.err %s   P2 rel.err %s' % (ny, np.array2string(v1 / exact - 1, precision=2), np.array2string(v2 / exact - 1, precision=2)))
