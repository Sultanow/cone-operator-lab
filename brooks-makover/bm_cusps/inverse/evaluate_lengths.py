#!/usr/bin/env python3
"""Evaluate matched depth-7 runs, nested cutoffs and unconstrained mesh fits."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from decode_lengths import decode

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir',default='inverse/cluster_results'); p.add_argument('--rmax',type=float,default=25.)
    p.add_argument('--out',default='inverse/lengths_campaign.csv'); p.add_argument('--reference-counts',nargs=5,type=int,required=True)
    a=p.parse_args(); D=Path(a.dir); spectra={}
    for f in D.glob('*.json'):
        x=json.loads(f.read_text())
        if x.get('schema')!='bm-relative-dirichlet-v1' or x.get('n')!=7 or x.get('T_ext')!=7.: continue
        key=(x['seed'],x['h'],x['n_eigenvalues']); spectra[key]=x
    rows=[]
    for (seed,h,N),x in sorted(spectra.items(),key=lambda z:(-z[0][1],z[0][2],z[0][0])):
        if seed!=12 or (5946,h,N) not in spectra: continue
        y=spectra[(5946,h,N)]
        for b in (.25,.35,.5):
            for cutoff in sorted(set([12.,20.,a.rmax])):
                if .25+cutoff**2>min(x['eigenvalues'][-1],y['eigenvalues'][-1]): continue
                z=decode(x,y,a.reference_counts,b=b,rmax=cutoff)
                rows.append(dict(h=h,N=N,b=b,rmax=cutoff,condition=z['condition'],residual=z['residual_l2'],**{f'c{m}':v for m,v in zip(z['traces'],z['estimate'])}))
    if not rows: raise SystemExit('No eligible matched pairs')
    path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fits=[]
    for b in (.25,.35,.5):
        for cutoff in sorted(set([12.,20.,a.rmax])):
            rr=[r for r in rows if r['b']==b and r['rmax']==cutoff]
            # Select highest mode count at each distinct mesh, never pool duplicates.
            byh={}
            for r in sorted(rr,key=lambda r:r['N']): byh[r['h']]=r
            rr=sorted(byh.values(),key=lambda r:-r['h']); H=np.array([r['h'] for r in rr]); C=np.array([[r[f'c{m}'] for m in range(3,8)] for r in rr])
            if len(H)<2: continue
            fit=np.linalg.lstsq(np.column_stack([np.ones(len(H)),H**2]),C,rcond=None)[0]
            rich=(H[-2]**2*C[-1]-H[-1]**2*C[-2])/(H[-2]**2-H[-1]**2)
            fits.append(dict(b=b,rmax=cutoff,h=H.tolist(),intercept=fit[0].tolist(),richardson=rich.tolist(),fit_residual=float(np.linalg.norm(C-np.column_stack([np.ones(len(H)),H**2])@fit)),certified=False))
    path.with_suffix('.fits.json').write_text(json.dumps(fits,indent=2)+'\n')
    for r in rows:
        if r['b']==.25: print(f"h={r['h']} N={r['N']} rmax={r['rmax']}: "+' '.join(f"{r[f'c{m}']:.5f}" for m in range(3,8)))
    print(f'Wrote {path} and {path.with_suffix(".fits.json")} ({len(fits)} fits; two-point fits are not validation).')
if __name__=='__main__': main()
