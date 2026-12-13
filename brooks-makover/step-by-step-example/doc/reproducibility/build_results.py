"""Regenerate paper tables and diagnostic figures from the bundled JSON records.

No simulation or synthetic observation is added here. Same-surface mesh resolutions
are retained separately for refinement diagnostics and deduplicated for summaries.
"""
from pathlib import Path
import json, csv, math, collections, os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/bm-paper-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT/'figures'/'brooks-makover'
TAB = ROOT/'tables'
rows = [json.loads(p.read_text()) for p in sorted((ROOT/'data'/'examples').glob('*.json'))]
by = collections.defaultdict(list)
for row in rows:
    by[(row['n'], row['seed'])].append(row)
selected = []
for key, group in sorted(by.items()):
    h = min(r['h'] for r in group)
    finest = [r for r in group if r['h'] == h]
    if len(finest) != 1:
        raise ValueError(f'Ambiguous finest result for {key}')
    selected.append(finest[0])
assert len(rows) == 15 and len(selected) == 14

summary = []
for n in sorted({r['n'] for r in selected}):
    rr = [r for r in selected if r['n'] == n]
    vals = np.array([r['lambda1_compact'] for r in rr])
    summary.append([n, len(rr), min(r['genus'] for r in rr), max(r['genus'] for r in rr),
                    np.median(vals), vals.min(), vals.max()])
with (ROOT/'data'/'ensemble-summary.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['n','surfaces','genus_min','genus_max','median_lambda1','min_lambda1','max_lambda1']);w.writerows(summary)
lines=[]
for n,count,g0,g1,med,lo,hi in summary:
    gs=str(g0) if g0==g1 else f'{g0}--{g1}'
    lines.append(f'{n} & {count} & {gs} & {med:.5f} & {lo:.5f} & {hi:.5f} '+r'\\')
(TAB/'ensemble-rows.tex').write_text('\n'.join(lines)+'\\bottomrule\n')
refined=sorted([r for r in rows if (r['n'],r['seed'])==(32,1)],key=lambda r:-r['h'])
lines=[]
for r in refined:
    err=abs(r['liouville']['area_compact']/r['liouville']['area_compact_exact']-1)*100
    lines.append(f"{r['h']:.2f} & {r['mesh']['nodes']:,} & {r['lambda1_thick']:.6f} & {r['lambda1_cusped']:.6f} & {r['lambda1_compact']:.6f} & {err:.4f} "+r'\\')
(TAB/'refinement-rows.tex').write_text('\n'.join(lines)+'\\bottomrule\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(6.6,3.7))
for j,(n,count,g0,g1,med,lo,hi) in enumerate(summary):
    rr=[r for r in selected if r['n']==n]
    # Deterministic small horizontal offsets only separate coincident x values.
    xx=np.full(len(rr),j,dtype=float)+np.linspace(-.13,.13,len(rr)) if len(rr)>1 else [j]
    ax.scatter(xx,[r['lambda1_compact'] for r in rr],s=38,color='#168D8D',zorder=3)
    ax.plot([j-.22,j+.22],[med,med],color='#163047',lw=2)
ax.axhline(.25,color='#9E2864',ls='--',label=r'$1/4$')
ax.set_xticks(range(len(summary)),[str(s[0]) for s in summary]);ax.set_xlabel(r'Model size $n$');ax.set_ylabel(r'Computed $\lambda_1(X)$')
ax.set_title('Archived examples, one finest-resolution record per surface')
ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout()
fig.savefig(FIG/'compact-spectrum.pdf');fig.savefig(FIG/'compact-spectrum.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.6,3.7))
for n in sorted({r['n'] for r in selected}):
    k,c0=[],[]
    for r in selected:
        if r['n']!=n:continue
        for c in r['liouville']['u_per_cusp']:
            ual=c['u_at_length']
            _,(u,_,ell)=min(ual.items(),key=lambda item:float(item[0]))
            k.append(c['k']);c0.append(math.exp(2*(u-math.log(2*math.pi/ell)+2*math.pi/ell)))
    ax.scatter(k,c0,s=25,alpha=.65,label=f'n={n}')
ax.axhline(4,color='.45',ls='--',lw=1,label='unit-disk reference')
ax.set_xscale('log');ax.set_xlabel(r'Cusp cycle length $k_c$');ax.set_ylabel(r'Profile-based estimate $\widehat c_0$')
ax.set_title('Exploratory cusp profiles; observations within a surface are dependent')
ax.legend(fontsize=8,ncol=3);ax.grid(alpha=.2);fig.tight_layout()
fig.savefig(FIG/'cusp-density.pdf');fig.savefig(FIG/'cusp-density.png',dpi=180);plt.close(fig)
print('Archived runs:',len(rows),'independent surface identities:',len(selected))
print('Table rows:',summary)
