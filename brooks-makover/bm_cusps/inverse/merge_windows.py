"""Join the pieces of inverse/slurm/slepc_trace10.sbatch into one certified spectrum per (seed, h).

The interval [-0.01, 10000.5] is split into four windows at 2500, 5000, 7500. A window is computed either in
one run (..._L10000_w2_slepc.json, SLEPc partitions) or as one-process slices (..._L10000_w4_s07_slepc.json).
Each piece [a, b] is certified by itself (number of eigenvalues found = nu(b) - nu(a), Sylvester inertia from
a sequential LDL^T). A window built from slices is accepted only if its slices tile it without gap or overlap
and neighbouring slices computed the same inertia at their common end. If a window exists in both forms, the
two independent computations are compared (count and eigenvalues) and the whole-window run is used.
The union is certified only if all four windows are, and neighbouring windows agree on the inertia at their
common end. Counts then telescope, so no eigenvalue can be missing or listed twice (exact multiplicities
are allowed).

    python inverse/merge_windows.py     (from bm_cusps/; writes ..._L10000_slepc.json into cluster_results_slepc/)
"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WIN = HERE / 'cluster_results_slepc' / 'trace10_windows'
OUT = HERE / 'cluster_results_slepc'
EDGES = (-0.01, 2500.0, 5000.0, 7500.0, 10000.5)
PAT = re.compile(r'n7_s(\d+)_P2_h([0-9.]+)_d([0-9.]+)_L10000_w(\d)(?:_s(\d\d))?_slepc\.json$')


def inside(d):
    v = np.asarray(d['eigenvalues']); a, b = d['interval']
    return not len(v) or (v.min() >= a - 1e-9 * abs(a) - 1e-12 and v.max() <= b + 1e-9 * abs(b))


def from_slices(w, sl):
    """Window w from its slices, or (None, problems)."""
    probs = []
    names = sorted(sl, key=lambda k: sl[k]['interval'][0])
    for k in names:
        if not sl[k]['certified']:
            probs.append('w%d_s%s not certified' % (w, k))
        if not inside(sl[k]):
            probs.append('w%d_s%s lists eigenvalues outside its interval' % (w, k))
    if sl[names[0]]['interval'][0] != EDGES[w - 1] or sl[names[-1]]['interval'][1] != EDGES[w]:
        probs.append('slices of w%d cover [%g, %g]' % (w, sl[names[0]]['interval'][0], sl[names[-1]]['interval'][1]))
    for a, b in zip(names[:-1], names[1:]):
        if sl[a]['interval'][1] != sl[b]['interval'][0]:
            probs.append('w%d: s%s ends at %g, s%s starts at %g' % (w, a, sl[a]['interval'][1], b, sl[b]['interval'][0]))
        elif sl[a]['inertia'][1] != sl[b]['inertia'][0]:
            probs.append('w%d: inertia at %g %d (s%s) vs %d (s%s)' % (w, sl[a]['interval'][1], sl[a]['inertia'][1], a,
                                                                  sl[b]['inertia'][0], b))
    lam = np.sort(np.concatenate([np.asarray(sl[k]['eigenvalues']) for k in names]))
    first, last = sl[names[0]], sl[names[-1]]
    if last['inertia'][1] - first['inertia'][0] != len(lam):
        probs.append('w%d slices: %d eigenvalues, inertia %d' % (w, len(lam), last['inertia'][1] - first['inertia'][0]))
    resid = [sl[k]['max_relative_residual'] for k in names if sl[k]['max_relative_residual'] is not None]
    d = dict(first, eigenvalues=lam.tolist(), n_eigenvalues=int(len(lam)),
             interval=[first['interval'][0], last['interval'][1]], inertia=[first['inertia'][0], last['inertia'][1]],
             certified=not probs, max_relative_residual=max(resid) if resid else None,
             seconds=float(sum(sl[k]['seconds'] for k in names)), form='%d slices' % len(names))
    return d, probs


def main():
    groups = defaultdict(lambda: defaultdict(dict))
    for f in sorted(glob.glob(str(WIN / '*_slepc.json'))):
        m = PAT.search(f)
        if m:
            key = (int(m.group(1)), m.group(2), m.group(3)); w = int(m.group(4))
            groups[key][w][m.group(5) or 'whole'] = json.loads(Path(f).read_text())
    ok_all = True
    for (seed, h, text), wins in sorted(groups.items()):
        problems, chosen, checks = [], {}, []
        for w in range(1, 5):
            pieces = wins.get(w, {})
            whole = pieces.get('whole')
            sl = {k: v for k, v in pieces.items() if k != 'whole'}
            cand_whole = whole if whole and whole['certified'] and inside(whole) and \
                list(whole['interval']) == [EDGES[w - 1], EDGES[w]] else None
            cand_sl, sl_probs = from_slices(w, sl) if sl else (None, [])
            if cand_sl is not None and not cand_sl['certified']:
                cand_sl = None
            if cand_whole and cand_sl:
                a, b = np.asarray(cand_whole['eigenvalues']), np.asarray(cand_sl['eigenvalues'])
                same_n = len(a) == len(b)
                diff = float(np.max(np.abs(a - b) / np.maximum(a, 1))) if same_n else None
                checks.append(dict(window=w, whole=len(a), slices=len(b), max_rel_diff=diff,
                                   inertia_whole=cand_whole['inertia'], inertia_slices=cand_sl['inertia']))
                if not same_n or cand_whole['inertia'] != cand_sl['inertia']:
                    problems.append('w%d: whole run and slices disagree (%d vs %d eigenvalues)' % (w, len(a), len(b)))
            if cand_whole:
                chosen[w] = dict(cand_whole, form='whole window')
            elif cand_sl:
                chosen[w] = cand_sl
            else:
                problems.append('w%d missing or not certified%s' % (w, (': ' + '; '.join(sl_probs[:3])) if sl_probs else ''))
        for w in range(1, 4):
            if w in chosen and w + 1 in chosen and chosen[w]['inertia'][1] != chosen[w + 1]['inertia'][0]:
                problems.append('inertia at %g: %d (w%d) vs %d (w%d)' % (EDGES[w], chosen[w]['inertia'][1], w,
                                                                       chosen[w + 1]['inertia'][0], w + 1))
        if not chosen:
            continue
        ws = sorted(chosen)
        lam = np.sort(np.concatenate([np.asarray(chosen[w]['eigenvalues']) for w in ws]))
        total = chosen[ws[-1]]['inertia'][1] - chosen[ws[0]]['inertia'][0]
        if len(ws) == 4 and total != len(lam):
            problems.append('union: %d eigenvalues, inertia %d' % (len(lam), total))
        certified = not problems and len(ws) == 4
        ok_all &= certified
        first = chosen[ws[0]]
        drop = ('eigenvalues', 'n_eigenvalues', 'interval', 'inertia', 'inertia_parallel_diagnostic', 'form',
                'max_relative_residual', 'seconds', 'seconds_solve', 'certified', 'partitions', 'mpi_size')
        out = {k: v for k, v in first.items() if k not in drop}
        resid = [chosen[w]['max_relative_residual'] for w in ws if chosen[w]['max_relative_residual'] is not None]
        out.update(n_eigenvalues=int(len(lam)), eigenvalues=lam.tolist(),
                   interval=[first['interval'][0], chosen[ws[-1]]['interval'][1]],
                   inertia=[first['inertia'][0], chosen[ws[-1]]['inertia'][1]], certified=certified,
                   merge_problems=problems, cross_checks=checks,
                   windows=[dict(window=w, form=chosen[w]['form'], interval=chosen[w]['interval'],
                                 inertia=chosen[w]['inertia'], n=chosen[w]['n_eigenvalues'],
                                 max_relative_residual=chosen[w]['max_relative_residual'], seconds=chosen[w]['seconds'])
                            for w in ws],
                   max_relative_residual=float(max(resid)) if resid else None,
                   seconds_total=float(sum(chosen[w]['seconds'] for w in ws)),
                   certificate=first['certificate'] + '; windows joined with equal inertia at common ends')
        path = OUT / ('n7_s%d_P2_h%s_d%s_L10000_slepc.json' % (seed, h, text))
        path.write_text(json.dumps(out, indent=2) + '\n')
        print('seed %5d h %s: windows %s, %d eigenvalues, inertia %d -> certified=%s %s'
              % (seed, h, ','.join('%d(%s)' % (w, chosen[w]['form']) for w in ws), len(lam), total, certified,
                 '; '.join(problems[:4])))
        for c in checks:
            print('    cross-check w%d: whole run %d vs slices %d eigenvalues, inertia %s vs %s, max rel. diff %s'
                  % (c['window'], c['whole'], c['slices'], c['inertia_whole'], c['inertia_slices'],
                     '%.1e' % c['max_rel_diff'] if c['max_rel_diff'] is not None else '-'))
    sys.exit(0 if ok_all and groups else 1)


if __name__ == '__main__':
    main()
