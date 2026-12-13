#!/usr/bin/env python3
"""Experimental multi-length relative decoder; no target graph input.
The reference primitive counts must be supplied independently. No rounding constraint
is imposed. Box-spline filters have support [-T,T]; all repetitions are included.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from relative_decoder import check_pair, g, h, length

def bank(mmax=7, T=4.1, b=.25, p=4, rows=60):
    if not length(mmax)<T<length(mmax+1):
        raise ValueError('T must isolate the requested complete trace range')
    if not 0<b<2.2 or rows<mmax-2: raise ValueError('invalid filter bank')
    ts=np.linspace(2.2,T,rows)
    L=[length(m) for m in range(3,mmax+1)]
    B=np.array([[sum(l/math.sinh(q*l/2)*float(g(q*l,t-b,b,p))
                  for q in range(1,int(t/l)+1)) for l in L] for t in ts])
    return ts,B

def decode(x,y,ref,T=4.1,b=.25,p=4,rmax=25.,rows=60):
    check_pair(x,y,T)
    ref=np.asarray(ref,dtype=float)
    if len(ref)<1 or np.any(ref<0) or np.any(ref!=np.floor(ref)) or not np.isfinite(ref).all():
        raise ValueError('reference counts must be nonnegative integers')
    ts,B=bank(len(ref)+2,T,b,p,rows)
    lx,ly=(np.asarray(z['eigenvalues'],dtype=float) for z in (x,y))
    for z in (lx,ly):
        if len(z)<2 or not np.isfinite(z).all() or z[0]<0 or np.any(np.diff(z)<0):
            raise ValueError('invalid spectrum')
    if not 0<rmax or .25+rmax*rmax>min(lx[-1],ly[-1]):
        raise ValueError('common cutoff not available')
    lx,ly=(z[z<=.25+rmax*rmax] for z in (lx,ly))
    f=np.array([h(lx,t-b,b,p).sum()-h(ly,t-b,b,p).sum() for t in ts])
    d,_,rank,s=np.linalg.lstsq(B,f,rcond=None)
    if rank!=len(ref): raise ValueError('rank deficient filter bank')
    sol=ref+d
    return dict(traces=list(range(3,len(ref)+3)),reference_counts=ref.tolist(),estimate=sol.tolist(),rounded=np.rint(sol).astype(int).tolist(),condition=float(s[0]/s[-1]),residual_l2=float(np.linalg.norm(B@d-f)),T=T,b=b,p=p,rmax=rmax,rows=rows,n_target=len(lx),n_reference=len(ly),certified=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('target'); ap.add_argument('reference'); ap.add_argument('--reference-counts',nargs='+',type=int,required=True); ap.add_argument('--T',type=float,default=4.1); ap.add_argument('--b',type=float,default=.25); ap.add_argument('--p',type=int,default=4); ap.add_argument('--rmax',type=float,default=25.); ap.add_argument('--out'); a=ap.parse_args()
    r=decode(json.loads(Path(a.target).read_text()),json.loads(Path(a.reference).read_text()),a.reference_counts,a.T,a.b,a.p,a.rmax)
    s=json.dumps(r,indent=2); print(s)
    if a.out: Path(a.out).write_text(s+'\n')
if __name__=='__main__': main()
