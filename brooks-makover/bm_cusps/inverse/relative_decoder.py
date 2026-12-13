#!/usr/bin/env python3
"""Relative Selberg decoder for matched, deeply truncated BM surfaces.
The decoder sees spectra and public geometric metadata, not target ribbon data.
Unoriented primitive geodesics; Fourier convention g=(2pi)^-1 int h exp(-iru).
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np


ELL3 = 2*math.acosh(1.5)
ELL4 = 2*math.acosh(2.)


def length(trace):
    return 2*math.acosh(trace/2)


def g(u, a=1.8, b=.75, p=4):
    """Box [-a,a] convolved with p normalized boxes [-b/p,b/p]."""
    u = np.asarray(u, dtype=float)
    if not (a>0 and b>0 and isinstance(p,int) and 4<=p<=12):
        raise ValueError('require a,b>0 and integer 4<=p<=12')
    def cdf(z):
        z=np.asarray(z,dtype=float); t=np.clip(z,0,p)
        v=sum((-1)**k*math.comb(p,k)*np.maximum(0,t-k)**p for k in range(p+1))/math.factorial(p)
        return np.where(z<=0,0,np.where(z>=p,1,np.clip(v,0,1)))
    return cdf((u+a+b)*p/(2*b))-cdf((u-a+b)*p/(2*b))


def h(lam, a=1.8, b=.75, p=4):
    r = np.sqrt(np.asarray(lam, dtype=complex)-.25)
    return (2*a*np.sinc(a*r/np.pi)*np.sinc(b*r/(p*np.pi))**p).real


def weight(a=1.8,b=.75,p=4):
    if not ELL3 < a+b < min(ELL4,2*ELL3): raise ValueError("filter does not isolate trace 3")
    return float(ELL3/math.sinh(ELL3/2)*g(ELL3,a,b,p))


def check_pair(x,y,T):
    for key in ('schema','n','cusp_widths','h','L0','T_ext','mesher','boundary','source_hashes','area_complete'):
        if x[key] != y[key]: raise ValueError(f'metadata mismatch: {key}')
    if x['boundary'] != 'Dirichlet': raise ValueError('need Dirichlet')
    if min(x['depths']) <= 2*T or min(y['depths']) <= 2*T:
        raise ValueError('cusp collar too shallow for conservative locality bound')
    if not np.allclose(x['outer_lengths'],y['outer_lengths'],rtol=1e-12,atol=1e-14):
        raise ValueError('cutoffs differ')


def decode(x,y,ref_count=0,a=1.8,b=.75,p=4):
    check_pair(x,y,a+b)
    if not isinstance(ref_count,int) or ref_count<0: raise ValueError('reference count must be a nonnegative integer')
    lx=np.asarray(x['eigenvalues']); ly=np.asarray(y['eigenvalues'])
    if not (np.all(np.isfinite(lx)) and np.all(np.isfinite(ly)) and np.all(np.diff(lx)>=0) and np.all(np.diff(ly)>=0)):
        raise ValueError('invalid spectra')
    # Cut both lists at the same spectral value, never assume equal mode counts.
    if min(len(lx),len(ly))<2 or min(lx[-1],ly[-1])<=.25 or min(lx[0],ly[0])<0: raise ValueError('invalid spectral range')
    cutoff=min(lx[-1],ly[-1]); w=weight(a,b,p)
    if not w>0: raise ValueError('zero filter weight')
    rows=[]
    for f in (.35,.5,.65,.8,.9,1.):
        limit=.25+f*f*(cutoff-.25)
        tx=float(h(lx[lx<=limit],a,b,p).sum()); ty=float(h(ly[ly<=limit],a,b,p).sum())
        raw=ref_count+(tx-ty)/w
        rows.append(dict(rmax=float(math.sqrt(max(0,limit-.25))),n_target=int((lx<=limit).sum()),n_reference=int((ly<=limit).sum()),trace_difference=tx-ty,count_raw=raw))
    return dict(method='relative Dirichlet Selberg filter',filter=dict(a=a,b=b,p=p,T=a+b,weight=w),reference_count=ref_count,estimates=rows,count_raw=rows[-1]['count_raw'],nearest_integer=round(rows[-1]['count_raw']),certified=False,warning='Rounding is NOT a certification. Require cutoff, mesh, depth and filter convergence.')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('target'); ap.add_argument('reference'); ap.add_argument('--reference-count',type=int,required=True); ap.add_argument('--out'); ap.add_argument('--a',type=float,default=1.8); ap.add_argument('--b',type=float,default=.75); ap.add_argument('--p',type=int,default=4)
    args=ap.parse_args(); result=decode(json.loads(Path(args.target).read_text()),json.loads(Path(args.reference).read_text()),args.reference_count,args.a,args.b,args.p)
    s=json.dumps(result,indent=2); print(s)
    if args.out: Path(args.out).write_text(s+'\n')

if __name__=='__main__': main()
