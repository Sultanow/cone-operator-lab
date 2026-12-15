"""Join the pieces of inverse/slurm/slepc_trace10.sbatch into one certified spectrum per (seed, h).

A piece is a window (..._L10000_w2_slepc.json) or a slice of a window (..._L10000_w4_s07_slepc.json). Each
piece [a, b] is certified by itself (number of eigenvalues found = nu(b) - nu(a), Sylvester inertia from a
sequential LDL^T). The union is certified only if, in addition, neighbouring pieces computed the same
inertia nu at their common end independently (two separate processes, same shift), the pieces tile
[lambda_lo, lambda_max] without gap or overlap, and every piece lists only eigenvalues inside its own
interval. Counts then telescope, so no eigenvalue can be missing or listed twice (exact multiplicities are
allowed).

    python inverse/merge_windows.py            (from bm_cusps/; writes ..._L10000_slepc.json into cluster_results_slepc/)
"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WIN = HERE / 'cluster_results_slepc' / 'trace10_windows'
OUT = HERE / 'cluster_results_slepc'
LO, HI = -0.01, 10000.5
PAT = re.compile(r'n7_s(\d+)_P2_h([0-9.]+)_d([0-9.]+)_L10000_(w\d(?:_s\d\d)?)_slepc\.json$')


def main():
    groups = defaultdict(dict)
    for f in sorted(glob.glob(str(WIN / '*_slepc.json'))):
        m = PAT.search(f)
        if m:
            groups[(int(m.group(1)), m.group(2), m.group(3))][m.group(4)] = json.loads(Path(f).read_text())
    ok_all = True
    for (seed, h, text), ps in sorted(groups.items()):
        names = sorted(ps, key=lambda k: ps[k]['interval'][0])
        problems = []
        for k in names:
            d = ps[k]
            if not d['certified']:
                problems.append('%s not certified (found %d, inertia %s)' % (k, d['n_eigenvalues'], d['inertia']))
            v = np.asarray(d['eigenvalues']); a, b = d['interval']
            if len(v) and (v.min() < a - 1e-9 * abs(a) - 1e-12 or v.max() > b + 1e-9 * abs(b)):
                problems.append('%s lists eigenvalues outside [%g, %g]' % (k, a, b))
        if ps[names[0]]['interval'][0] != LO or ps[names[-1]]['interval'][1] != HI:
            problems.append('pieces cover [%g, %g], need [%g, %g]' % (ps[names[0]]['interval'][0],
                                                                    ps[names[-1]]['interval'][1], LO, HI))
        for a, b in zip(names[:-1], names[1:]):
            ea, sb = ps[a]['interval'][1], ps[b]['interval'][0]
            if ea != sb:
                problems.append('%s ends at %g but %s starts at %g' % (a, ea, b, sb))
            elif ps[a]['inertia'][1] != ps[b]['inertia'][0]:
                problems.append('inertia at %g: %d (%s) vs %d (%s)' % (ea, ps[a]['inertia'][1], a, ps[b]['inertia'][0], b))
        lam = np.sort(np.concatenate([np.asarray(ps[k]['eigenvalues']) for k in names]))
        total = ps[names[-1]]['inertia'][1] - ps[names[0]]['inertia'][0]
        if total != len(lam):
            problems.append('union: %d eigenvalues, inertia %d' % (len(lam), total))
        certified = not problems
        ok_all &= certified
        first = ps[names[0]]
        drop = ('eigenvalues', 'n_eigenvalues', 'interval', 'inertia', 'inertia_parallel_diagnostic',
                'max_relative_residual', 'seconds', 'seconds_solve', 'certified', 'partitions', 'mpi_size')
        out = {k: v for k, v in first.items() if k not in drop}
        resid = [ps[k]['max_relative_residual'] for k in names if ps[k]['max_relative_residual'] is not None]
        out.update(n_eigenvalues=int(len(lam)), eigenvalues=lam.tolist(),
                   interval=[first['interval'][0], ps[names[-1]]['interval'][1]],
                   inertia=[first['inertia'][0], ps[names[-1]]['inertia'][1]],
                   certified=certified, merge_problems=problems,
                   pieces=[dict(piece=k, interval=ps[k]['interval'], inertia=ps[k]['inertia'], n=ps[k]['n_eigenvalues'],
                                max_relative_residual=ps[k]['max_relative_residual'], seconds=ps[k]['seconds'])
                           for k in names],
                   max_relative_residual=float(max(resid)) if resid else None,
                   seconds_total=float(sum(ps[k]['seconds'] for k in names)),
                   certificate=first['certificate'] + '; pieces joined with equal inertia at common ends')
        path = OUT / ('n7_s%d_P2_h%s_d%s_L10000_slepc.json' % (seed, h, text))
        path.write_text(json.dumps(out, indent=2) + '\n')
        print('seed %5d h %s: %d pieces, %d eigenvalues in [%g, %g], inertia %d -> certified=%s %s'
              % (seed, h, len(names), len(lam), out['interval'][0], out['interval'][1], total, certified,
                 '; '.join(problems[:5])))
    sys.exit(0 if ok_all and groups else 1)


if __name__ == '__main__':
    main()
