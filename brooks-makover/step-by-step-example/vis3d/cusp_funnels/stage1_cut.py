"""Stage 1: fine triangulation of the compactified surface from (sigma,tau), puncture cusps, cut along 3 handle curves."""
import numpy as np, pickle
from bm_mesh import *
D = build(10); M = D['M']; DR = 2
cd = D['cdist']
faces = np.array([f for f in D['faces'] if min(cd[f]) >= DR])
nV = D['nV']
print('punctured chi', euler(faces), 'loops', [len(l) for l in boundary_loops(faces)])
allowed = np.zeros(nV + 200, bool); allowed[:nV] = cd >= DR + 2
cuts = []
for it in range(3):
    cyc = find_cut_cycle(faces, nV, allowed)
    print('cut', it, 'len', len(cyc))
    faces, nV2, dup = cut_along(faces, cyc, nV)
    nb = vertex_adjacency(faces, nV2)
    allowed = np.concatenate([allowed[:nV], np.zeros(nV2 - nV, bool)])
    for v in cyc:                       # keep later cuts away from this one
        allowed[v] = False
        for w in nb[v]: allowed[w] = False
        allowed[dup[v]] = False
        for w in nb[dup[v]]: allowed[w] = False
    cuts.append((cyc, [dup[v] for v in cyc])); nV = nV2
loops = boundary_loops(faces)
print('after cuts chi', euler(faces), 'loops', sorted(len(l) for l in loops))
pickle.dump(dict(D=D, faces=faces, nV=nV, cuts=cuts, DR=DR), open('cut.pkl', 'wb'))
