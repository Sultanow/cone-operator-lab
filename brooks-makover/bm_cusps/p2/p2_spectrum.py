#!/usr/bin/env python3
"""Truncated Dirichlet spectrum of a BM surface with isoparametric P2 elements (fixed domain).

Output schema bm-relative-dirichlet-v1 (as inverse/dirichlet_spectrum.py), readable by the decoders.
The domain is cut exactly at Y_c = k_c / L0 with the Dirichlet horocycle at Y_c e^{T_ext}, so target
and reference with equal cusp widths have identical collars and meshes of different h discretise the
same domain.

    python p2/p2_spectrum.py --seed 12 --h 0.12 --T-ext 7 --lam-max 650 --out p2/results/n7_s12_P2_h0.12_d7.0.json
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from bmsurf import BMSurface
from bmp2 import build_mesh_fixed, p2_enrich, assemble_p2, assemble_p1, restrict_free, dirichlet_spectrum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=7); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--h', type=float, required=True); ap.add_argument('--L0', type=float, default=1.0)
    ap.add_argument('--T-ext', type=float, default=7.0); ap.add_argument('--lam-max', type=float, default=650.0)
    ap.add_argument('--order', choices=('P1', 'P2'), default='P2'); ap.add_argument('--slice', type=int, default=300)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    surf = BMSurface.random(a.n, np.random.default_rng(a.seed))
    m = build_mesh_fixed(surf, a.h, L0=a.L0, T_ext=a.T_ext)
    if a.order == 'P2':
        p2 = p2_enrich(m); K, M = assemble_p2(p2); nn, dr = p2['nn'], p2['dirichlet']
        extra = dict(curved_mid_nodes=p2['n_curved'], fallback_elements=p2['n_fallback'])
    else:
        K, M = assemble_p1(m); nn, dr = m['nn'], m['dirichlet']; extra = {}
    K, M, free = restrict_free(K, M, nn, dr)
    print('seed=%d %s h=%g T_ext=%g DoF=%d' % (a.seed, a.order, a.h, a.T_ext, len(free)), flush=True)
    lam, info = dirichlet_spectrum(K, M, a.lam_max, slice_size=a.slice, log=lambda s: print(s, flush=True))
    out = dict(schema='bm-relative-dirichlet-v1', n=a.n, seed=a.seed, h=a.h, L0=a.L0, T_ext=a.T_ext,
               element=a.order, domain='fixed: Y_c = k_c/L0, Dirichlet at Y_c exp(T_ext)', mesher='triangle',
               boundary='Dirichlet', area_complete=2 * a.n * math.pi, cusp_widths=m['cusp_widths'],
               depths=[float(math.log(y) + a.T_ext) for y in sorted(m['Y'])], dof=int(len(free)),
               n_eigenvalues=int(len(lam)), eigenvalues=lam.tolist(), lam_max=a.lam_max,
               completeness=info, certified=bool(info.get('complete')),
               certificate='Sylvester inertia from a symmetric no-pivot SuperLU factorisation (discrete problem)',
               seconds=time.monotonic() - t0, solver='scipy eigsh shift-invert slices', **extra,
               source_hashes={p: hashlib.sha256((HERE.parent / p).read_bytes()).hexdigest() for p in ('bmsurf.py', 'bmfem.py')} |
                             {'p2/bmp2.py': hashlib.sha256((HERE / 'bmp2.py').read_bytes()).hexdigest()})
    path = Path(a.out); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + '\n')
    print('done: %d eigenvalues <= %g, %s, %.0f s' % (len(lam), a.lam_max, info, out['seconds']), flush=True)


if __name__ == '__main__':
    main()
