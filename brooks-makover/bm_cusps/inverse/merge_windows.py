"""Join the lambda windows of inverse/slurm/slepc_trace10.sbatch into one certified spectrum per (seed, h).

Each window [a, b] is certified by itself (number of eigenvalues found = nu(b) - nu(a), Sylvester inertia
from a sequential LDL^T). The union is certified only if, in addition, neighbouring windows computed the
same inertia nu at their common end independently (two separate jobs, same shift), every window lists only
eigenvalues inside its own interval, and the windows cover [lambda_lo, lambda_max] without gaps. Counts then
telescope, so no eigenvalue can be missing or listed twice (exact multiplicities are allowed).

    python inverse/merge_windows.py            (from bm_cusps/; writes ..._L10000_slepc.json next to the windows' parent)
"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WIN = HERE / 'cluster_results_slepc' / 'trace10_windows'
OUT = HERE / 'cluster_results_slepc'


def main():
    groups = defaultdict(dict)
    for f in sorted(glob.glob(str(WIN / '*_w[0-9]_slepc.json'))):
        m = re.search(r'n7_s(\d+)_P2_h([0-9.]+)_d([0-9.]+)_L10000_w(\d)_slepc\.json$', f)
        groups[(int(m.group(1)), m.group(2), m.group(3))][int(m.group(4))] = json.loads(Path(f).read_text())
    ok_all = True
    for (seed, h, text), ws in sorted(groups.items()):
        keys = sorted(ws)
        problems = []
        if keys != list(range(1, len(keys) + 1)) or len(keys) != 4:
            problems.append('windows present: %s (need 1-4)' % keys)
        vals, edges, resid, secs = [], [], [], []
        for i in keys:
            d = ws[i]
            if not d['certified']:
                problems.append('window %d not certified (found %d, inertia %s)' % (i, d['n_eigenvalues'], d['inertia']))
            vals.append(np.asarray(d['eigenvalues'])); edges.append(d['interval']); resid.append(d['max_relative_residual'])
            secs.append(d['seconds'])
        for a, b in zip(keys[:-1], keys[1:]):
            if ws[a]['interval'][1] != ws[b]['interval'][0]:
                problems.append('gap between windows %d and %d' % (a, b))
            if ws[a]['inertia'][1] != ws[b]['inertia'][0]:
                problems.append('inertia at %g differs: %d (window %d) vs %d (window %d)'
                                % (ws[a]['interval'][1], ws[a]['inertia'][1], a, ws[b]['inertia'][0], b))
        for i, v in zip(keys, vals):                        # each window lists only its own eigenvalues
            a, b = ws[i]['interval']
            if len(v) and (v.min() < a - 1e-9 * abs(a) - 1e-12 or v.max() > b + 1e-9 * abs(b)):
                problems.append('window %d lists eigenvalues outside [%g, %g]' % (i, a, b))
        lam = np.sort(np.concatenate(vals)) if vals else np.array([])
        first, last = ws[keys[0]], ws[keys[-1]]
        total = last['inertia'][1] - first['inertia'][0]
        if total != len(lam):
            problems.append('union: %d eigenvalues, inertia %d' % (len(lam), total))
        certified = not problems
        ok_all &= certified
        out = {k: v for k, v in first.items() if k not in ('eigenvalues', 'n_eigenvalues', 'interval', 'inertia',
                                                           'inertia_parallel_diagnostic', 'max_relative_residual',
                                                           'seconds', 'seconds_solve', 'certified')}
        out.update(n_eigenvalues=int(len(lam)), eigenvalues=lam.tolist(),
                   interval=[first['interval'][0], last['interval'][1]], inertia=[first['inertia'][0], last['inertia'][1]],
                   certified=certified, merge_problems=problems,
                   windows=[dict(window=i, interval=ws[i]['interval'], inertia=ws[i]['inertia'], n=ws[i]['n_eigenvalues'],
                                 max_relative_residual=ws[i]['max_relative_residual'], seconds=ws[i]['seconds'])
                            for i in keys],
                   max_relative_residual=float(max(r for r in resid if r is not None)) if resid else None,
                   seconds_total=float(sum(secs)),
                   certificate=first['certificate'] + '; windows joined with equal inertia at common ends')
        path = OUT / ('n7_s%d_P2_h%s_d%s_L10000_slepc.json' % (seed, h, text))
        path.write_text(json.dumps(out, indent=2) + '\n')
        print('seed %5d h %s: %d windows, %d eigenvalues in [%g, %g], inertia %d -> certified=%s %s'
              % (seed, h, len(keys), len(lam), out['interval'][0], out['interval'][1], total, certified,
                 '; '.join(problems)))
    sys.exit(0 if ok_all and groups else 1)


if __name__ == '__main__':
    main()
