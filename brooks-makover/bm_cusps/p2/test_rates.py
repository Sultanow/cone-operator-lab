"""Convergence by eigenvalue index (first NEIG eigenvalues, sliced) on the fixed domain, seed 12."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from bmsurf import BMSurface
from bmp2 import build_mesh_fixed, p2_enrich, assemble_p2, assemble_p1, restrict_free, dirichlet_spectrum

T_EXT, LAMMAX = 5.5, 420.0
surf = BMSurface.random(7, np.random.default_rng(12))
spec = {}
for order, h in (('P2', 0.06), ('P2', 0.08), ('P2', 0.12), ('P2', 0.16), ('P1', 0.04), ('P1', 0.06), ('P1', 0.08)):
    t0 = time.time()
    m = build_mesh_fixed(surf, h, T_ext=T_EXT)
    if order == 'P1':
        K, M = assemble_p1(m); nn, dr = m['nn'], m['dirichlet']
    else:
        p2 = p2_enrich(m); K, M = assemble_p2(p2); nn, dr = p2['nn'], p2['dirichlet']
    K, M, free = restrict_free(K, M, nn, dr)
    lam, info = dirichlet_spectrum(K, M, LAMMAX, slice_size=300, log=None)
    spec[(order, h)] = lam
    print('%s h=%.2f DoF=%6d  N(lam<=%.0f)=%d  inertia check %s  (%.0fs)' % (order, h, len(free), LAMMAX, len(lam), info, time.time() - t0), flush=True)
ref = spec[('P2', 0.06)]
bands = [(1, 30), (100, 200), (400, 500), (700, 800)]
print('mean relative error vs P2 h=0.06, by index band:')
for key, lam in spec.items():
    if key == ('P2', 0.06):
        continue
    row = []
    for a, b in bands:
        b2 = min(b, len(lam), len(ref))
        row.append(np.mean(np.abs(lam[a:b2] / ref[a:b2] - 1)) if b2 > a else np.nan)
    print('  %s h=%.2f  ' % key + '  '.join('[%d,%d): %.2e' % (a, b, r) for (a, b), r in zip(bands, row)))
json.dump({'%s_%.2f' % k: v.tolist() for k, v in spec.items()}, open(HERE / 'rates_s12.json', 'w'))
