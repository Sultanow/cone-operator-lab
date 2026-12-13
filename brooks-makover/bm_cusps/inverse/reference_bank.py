#!/usr/bin/env python3
"""Select matched reference graphs independently of target eigenvalues."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bmsurf import BMSurface
from bmgraph import cycle_and_length_features

def main():
    p=argparse.ArgumentParser(); p.add_argument('--n',type=int,required=True); p.add_argument('--widths',type=int,nargs='+',required=True); p.add_argument('--count',type=int,default=0); p.add_argument('--limit',type=int,default=20000); p.add_argument('--exclude',type=int,nargs='*',default=[]); p.add_argument('--first',type=int,default=1); a=p.parse_args()
    found=0
    for seed in range(a.limit):
        if seed in a.exclude: continue
        s=BMSurface.random(a.n,np.random.default_rng(seed))
        if sorted(s.k)!=sorted(a.widths): continue
        f=cycle_and_length_features(s,3)
        n=int(sum(abs(l-2*np.arccosh(1.5))<1e-8 for l in f['length_spectrum']))
        if n==a.count:
            print(json.dumps(dict(seed=seed,n=a.n,widths=sorted(map(int,s.k)),trace3_primitive_unoriented=n,loop_free=not bool(np.any(s.tau//3==np.arange(len(s.tau))//3)))))
            found+=1
            if found>=a.first: return
    if found<a.first: raise SystemExit('Not enough matched reference graphs')
if __name__=='__main__': main()
