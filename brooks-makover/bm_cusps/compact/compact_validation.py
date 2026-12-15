"""Systematic scalar-spectrum estimators on the compactified surface (Sec. 6.1, 6.1a): Weyl slope and heat-trace
constant over nested spectral cutoffs N, several fitting windows and four mesh widths, with Richardson in h^2.

Input: native v0.4.5 runs with 1000 compact eigenvalues,
    python run_bm.py --n 7 --seed 12 --h H --L0 1.0 --T-ext 5.0 --neig 1000 --W 8 \
        --out results_native/genus3_n7_seed12_hH_neig1000.json            (H = 0.10, 0.08, 0.06, 0.05)
Output: compact/compact_weyl.csv, compact_heat.csv, compact_heat_blind.csv, compact_validation.json.

    python compact/compact_validation.py          (from bm_cusps/; a few seconds)

Estimators (no genus enters any of them; the area enters only where stated):
 * Weyl: least-squares slope a of j = a lambda_j + b over j = 1..N; g_W = 1 + a (needs K = -1).
 * Heat, area supplied (a = computed area / 4 pi): D(t) = H_N(t) + (a/t) e^{-t lambda_N} - a/t; the identity term
   gives D = chi/6 + a t / 15 + O(t^2) (Sec. 6.1a), so c0 = D - a t / 15 and g_H = 1 - 3 c0.
 * Heat, area heard: as above, but a = Weyl slope of the same (Richardson) spectrum; nothing but the spectrum and
   the smooth-surface expansion enters (the constant chi/6 holds for every smooth metric).
 * Heat, area fitted: H_N(t) ~ A (1 - e^{-t lambda_N}) / t + c0 + c1 t (+ c2 / t^2) on [t0, t1]; g = 1 - 3 c0.
 * Hodge cross-check (if compact/hodge1.json exists): Richardson limits of the scalar P1 eigenvalues (from above)
   and of the coexact one-form eigenvalues (mixed Whitney/P0, from below) must agree.
Richardson: P1 eigenvalues shift like lambda (1 + C lambda h^2) (Sec. 6.5), so every estimate X(h) is extrapolated
as (h1^2 X(h2) - h2^2 X(h1)) / (h1^2 - h2^2) over the pairs (0.08, 0.06) and (0.06, 0.05).
"""
import csv, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results_native'
HS = (0.10, 0.08, 0.06, 0.05)
NS = (50, 100, 200, 400, 600, 1000)
TS = (0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
WINDOWS = ((0.05, 0.25), (0.08, 0.30), (0.10, 0.40))
PAIRS = ((0.08, 0.06), (0.06, 0.05))


def load():
    spec, area = {}, {}
    for h in HS:
        d = json.loads((RES / ('genus3_n7_seed12_h%.2f_neig1000.json' % h)).read_text())
        assert d['quality']['compact_analysis_eligible'] and d['provenance']['kind'] == 'native_run'
        spec[h] = np.sort(np.array(d['eigs_compact'])); area[h] = d['liouville']['area_compact']
    return spec, area


def rich(x1, x2, h1, h2):
    return (h1 ** 2 * x2 - h2 ** 2 * x1) / (h1 ** 2 - h2 ** 2)


def weyl(lam, N):
    l = lam[1:N + 1]; j = np.arange(1, N + 1)
    a, b = np.polyfit(l, j, 1)
    return a, b


def heat_D(lam, N, a, t):
    l = lam[:N + 1]                                       # zero mode + N positive eigenvalues
    return np.exp(-t * l).sum() + a * np.exp(-t * l[-1]) / t - a / t


def blind(lam, N, t0, t1, cube):
    l = lam[:N + 1]; L = l[-1]; ts = np.linspace(t0, t1, 40)
    H = np.array([np.exp(-t * l).sum() for t in ts])
    X = np.c_[(1 - np.exp(-ts * L)) / ts, np.ones_like(ts), ts]
    if cube:
        X = np.c_[X, 1 / ts ** 2]
    c = np.linalg.lstsq(X, H, rcond=None)[0]
    return c[0], c[1]


def write(name, rows):
    with open(HERE / name, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    spec, area = load()
    wrows, hrows, brows = [], [], []
    for N in NS:
        r = dict(N=N, lambda_N_h005=float(spec[0.05][N]))
        for h in HS:
            r['gW_h%.2f' % h] = 1 + weyl(spec[h], N)[0]
        for h1, h2 in PAIRS:
            lr = rich(spec[h1][:N + 1], spec[h2][:N + 1], h1, h2)
            r['gW_rich_%.2f_%.2f' % (h1, h2)] = 1 + weyl(lr, N)[0]
        wrows.append(r)
    for N in (200, 400, 1000):
        for t in TS:
            r = dict(N=N, t=t, f_h005=float(t * spec[0.05][N]))
            for h in HS:
                a = area[h] / (4 * math.pi)
                r['gH_h%.2f' % h] = 1 - 3 * (heat_D(spec[h], N, a, t) - a * t / 15)
            for h1, h2 in PAIRS:
                r['gH_rich_%.2f_%.2f' % (h1, h2)] = rich(r['gH_h%.2f' % h1], r['gH_h%.2f' % h2], h1, h2)
            hrows.append(r)
    for N in (200, 400, 1000):
        for t0, t1 in WINDOWS:
            for cube in (False, True):
                r = dict(N=N, t0=t0, t1=t1, model='a/t+c0+c1 t' + (' + c2/t^2' if cube else ''))
                for h in HS:
                    A, c0 = blind(spec[h], N, t0, t1, cube)
                    r['g_h%.2f' % h] = 1 - 3 * c0; r['A_over_4pi_h%.2f' % h] = A
                lr = rich(spec[0.06][:N + 1], spec[0.05][:N + 1], 0.06, 0.05)
                A, c0 = blind(lr, N, t0, t1, cube)
                r['g_rich_0.06_0.05'] = 1 - 3 * c0; r['A_over_4pi_rich'] = A
                brows.append(r)
    arows = []
    for h1, h2 in PAIRS:
        for N in (200, 400, 1000):
            lr = rich(spec[h1][:N + 1], spec[h2][:N + 1], h1, h2); aW = weyl(lr, N)[0]
            for t in TS:
                arows.append(dict(pair='%.2f/%.2f' % (h1, h2), N=N, t=t, a_weyl=aW,
                                  g=1 - 3 * (heat_D(lr, N, aW, t) - aW * t / 15)))
    hodge_rows = []
    hp = HERE / 'hodge1.json'
    if hp.exists():
        H = {round(r['h'], 3): r for r in json.loads(hp.read_text())}
        if 0.06 in H and 0.05 in H:
            for j in range(25):
                p6, p5 = H[0.06]['exact'][j], H[0.05]['exact'][j]
                c6, c5 = H[0.06]['coexact'][j], H[0.05]['coexact'][j]
                rp, rc = rich(p6, p5, 0.06, 0.05), rich(c6, c5, 0.06, 0.05)
                hodge_rows.append(dict(j=j + 1, P1_h005=p5, coexact_h005=c5, rich_P1=rp, rich_coexact=rc,
                                       rel_diff=(rp - rc) / rp, bracket=bool(c5 < rp < p5 and c5 < rc < p5)))
    write('compact_weyl.csv', wrows); write('compact_heat.csv', hrows); write('compact_heat_blind.csv', brows)
    write('compact_heat_area_heard.csv', arows)
    if hodge_rows:
        write('compact_hodge_vs_scalar.csv', hodge_rows)
    summary = dict(area_compact={str(h): area[h] for h in HS}, area_exact=8 * math.pi,
                   lambda1={str(h): float(spec[h][1]) for h in HS},
                   weyl=wrows, heat_area_supplied=hrows, heat_area_heard=arows, heat_area_fitted=brows,
                   hodge_vs_scalar=hodge_rows)
    (HERE / 'compact_validation.json').write_text(json.dumps(summary, indent=1) + '\n')
    np.set_printoptions(precision=3, suppress=True)
    print('Weyl genus g_W = 1 + slope (fit over j = 1..N):')
    print('    N  lam_N   ' + '  '.join('h=%.2f' % h for h in HS) + '   R(.08,.06) R(.06,.05)')
    for r in wrows:
        print('%5d %6.1f  ' % (r['N'], r['lambda_N_h005']) + '  '.join('%6.3f' % r['gW_h%.2f' % h] for h in HS)
              + '     %6.3f     %6.3f' % (r['gW_rich_0.08_0.06'], r['gW_rich_0.06_0.05']))
    print('\nHeat constant, area supplied: g_H = 1 - 3 (D - a t/15)')
    print('    N     t   f(h=.05) ' + '  '.join('h=%.2f' % h for h in HS) + '   R(.08,.06) R(.06,.05)')
    for r in hrows:
        print('%5d %5.3f %7.1f   ' % (r['N'], r['t'], r['f_h005']) + '  '.join('%6.3f' % r['gH_h%.2f' % h] for h in HS)
              + '     %6.3f     %6.3f' % (r['gH_rich_0.08_0.06'], r['gH_rich_0.06_0.05']))
    print('\nHeat constant, area heard from the Weyl slope of the same Richardson spectrum:')
    for r in arows:
        print('  %s N=%4d t=%.3f a_W=%.4f g=%.3f' % (r['pair'], r['N'], r['t'], r['a_weyl'], r['g']))
    if hodge_rows:
        print('\nHodge cross-check, Richardson (0.06, 0.05): scalar P1 vs coexact one-forms')
        for r in hodge_rows:
            print('  j=%2d  P1 %.6f  coexact %.6f  ->  %.6f  %.6f  rel diff %+.1e  bracketed %s'
                  % (r['j'], r['P1_h005'], r['coexact_h005'], r['rich_P1'], r['rich_coexact'], r['rel_diff'], r['bracket']))
    print('\nHeat constant, area fitted (blind): g and A/4pi')
    for r in brows:
        print('%5d [%.2f,%.2f] %-22s ' % (r['N'], r['t0'], r['t1'], r['model'])
              + ' '.join('%6.2f' % r['g_h%.2f' % h] for h in HS) + ' | R %6.2f  A/4pi %5.3f' % (r['g_rich_0.06_0.05'], r['A_over_4pi_rich']))


if __name__ == '__main__':
    main()
