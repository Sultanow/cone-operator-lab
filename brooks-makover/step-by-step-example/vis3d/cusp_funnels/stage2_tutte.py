"""Stage 2: Tutte (barycentric) embedding of the capped genus-0 surface."""
import numpy as np, pickle
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from bm_mesh import *
S = pickle.load(open('cut.pkl', 'rb')); D = S['D']; faces = S['faces']; nV = S['nV']
loops = boundary_loops(faces)
cusp_rim = {}
for L in loops:
    c = D['cusp_of'][L[0]] if L[0] < D['nV'] else -1
    if L[0] < D['nV'] and all(D['cdist'][v] == S['DR'] for v in L if v < D['nV']):
        cusp_rim[D['k_of'][D['cusp_of'][L[0]]]] = L
cut_holes = [L for L in loops if L not in cusp_rim.values()]
print('cusp rims', {k: len(L) for k, L in cusp_rim.items()}, 'cut holes', [len(L) for L in cut_holes])
# cap every hole except the outer one with a cone vertex
outer = cusp_rim[24]
allf = [list(f) for f in faces]; cones = {}
nTot = nV
for L in loops:
    if L is outer: continue
    c = nTot; nTot += 1; cones[c] = L
    n = len(L)
    for i in range(n):            # loops are oriented along boundary half-edges; cap with reversed orientation
        allf.append([L[(i + 1) % n], L[i], c])
allf = np.array(allf)
used = np.unique(allf)
nb = vertex_adjacency(allf, nTot)
# Tutte: outer loop on unit circle (orientation-consistent), others barycentric
pos = np.zeros((nTot, 2)); fixed = np.zeros(nTot, bool)
n = len(outer)
for i, v in enumerate(outer):
    a = -2 * np.pi * i / n
    pos[v] = (np.cos(a), np.sin(a)); fixed[v] = True
idx = {v: i for i, v in enumerate([v for v in used if not fixed[v]])}
A = lil_matrix((len(idx), len(idx))); b = np.zeros((len(idx), 2))
for v, i in idx.items():
    A[i, i] = len(nb[v])
    for w in nb[v]:
        if fixed[w]: b[i] += pos[w]
        else: A[i, idx[w]] -= 1
sol = spsolve(csr_matrix(A), b)
for v, i in idx.items(): pos[v] = sol[i]
# flip check
def signed_area(P, f):
    a, b_, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]
    return 0.5 * ((b_[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b_[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
sa = signed_area(pos, allf)
print('tutte areas: pos', (sa > 0).sum(), 'neg', (sa < 0).sum(), 'min |a|', np.abs(sa).min())
pickle.dump(dict(S=S, allf=allf, nTot=nTot, cones=cones, outer=outer, cusp_rim=cusp_rim,
                 cut_holes=cut_holes, pos2=pos), open('tutte.pkl', 'wb'))
