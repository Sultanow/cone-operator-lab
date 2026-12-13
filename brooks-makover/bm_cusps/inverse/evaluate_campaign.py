#!/usr/bin/env python3
"""Compare each matching spectrum against a selected reference, without target truth."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from relative_decoder import check_pair,decode,h,weight

def main():
    p=argparse.ArgumentParser(); p.add_argument('--directory',default='inverse/cluster_results'); p.add_argument('--reference-seed',type=int,default=5946); p.add_argument('--reference-count',type=int,default=0); p.add_argument('--out',default='inverse/campaign.csv'); p.add_argument('--rmax',type=float,default=12); a=p.parse_args()
    records=[]
    for path in sorted(Path(a.directory).glob('*.json')):
        obj=json.loads(path.read_text())
        if obj.get('schema')=='bm-relative-dirichlet-v1': records.append((path,obj))
    refs=[(p,x) for p,x in records if x['seed']==a.reference_seed]; rows=[]
    for path,x in records:
        if x['seed']==a.reference_seed: continue
        matches=[]
        for rp,y in refs:
            try: check_pair(x,y,2.55)
            except (ValueError,KeyError): continue
            matches.append((rp,y))
        if not matches:
            print('No matched reference:',path); continue
        # Select highest available reference cutoff, not closest answer.
        rp,y=max(matches,key=lambda z:z[1]['eigenvalues'][-1]); z=decode(x,y,a.reference_count); lx=np.array(x['eigenvalues']); ly=np.array(y['eigenvalues']); lim=.25+a.rmax*a.rmax
        fixed=None
        if min(lx[-1],ly[-1])>lim: fixed=a.reference_count+float(h(lx[lx<=lim]).sum()-h(ly[ly<=lim]).sum())/weight()
        rows.append(dict(seed=x['seed'],h=x['h'],depth=x['T_ext'],n_target=z['estimates'][-1]['n_target'],n_reference=z['estimates'][-1]['n_reference'],rmax=z['estimates'][-1]['rmax'],count=z['count_raw'],rounded=z['nearest_integer'],fixed_rmax=a.rmax,count_fixed_rmax=fixed,max_residual_target=x['max_relative_residual'],max_residual_reference=y['max_relative_residual'],target_file=str(path),reference_file=str(rp)))
    if not rows: raise SystemExit('No matching pairs')
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for x in rows: print(x['seed'],x['h'],x['depth'],f"raw={x['count']:.6f}",f"fixed={x['count_fixed_rmax']}")
if __name__=='__main__': main()
