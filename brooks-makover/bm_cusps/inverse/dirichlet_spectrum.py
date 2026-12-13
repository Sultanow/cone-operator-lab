#!/usr/bin/env python3
"""Build deep Dirichlet truncations using BM v0.4.5 without altering core files."""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import scipy
import scipy.linalg as la
import scipy.sparse.linalg as sla
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bmsurf
from bmsurf import BMSurface, build_mesh
from bmfem import stiffness,mass,restrict

class PilotMesher:
    """Explicit non-production fallback. Verify constrained polygon coverage and boundary."""
    @staticmethod
    def triangulate(data, opts):
        from scipy.spatial import Delaunay
        from shapely.geometry import Polygon
        from shapely import points, covers, polygons, area
        import re
        P=data['vertices']; poly=Polygon(P)
        a=float(re.search(r'a([0-9.eE+-]+)',opts).group(1)); step=math.sqrt(a*1.6)
        lo=P.min(0); hi=P.max(0)
        xx,yy=np.meshgrid(np.arange(lo[0]+step/2,hi[0],step),np.arange(lo[1]+step/2,hi[1],step)); Q=np.column_stack([xx.ravel(),yy.ravel()]); Q=Q[covers(poly,points(Q))]
        # Avoid extremely short interior/boundary edges.
        from scipy.spatial import cKDTree
        if len(Q): Q=Q[cKDTree(P).query(Q)[0]>.25*step]
        V=np.vstack([P,Q]); T=Delaunay(V).simplices
        # All triangles must lie within polygon; allow negligible floating-point sliver.
        ps=polygons(V[T]); inside=covers(poly.buffer(1e-10),ps); T=T[inside]
        # Delaunay may fail to recover concave segments. Retry with strictly constrained
        # initial polygon triangles and centroid subdivision (no new boundary vertices).
        edges={tuple(sorted((int(t[i]),int(t[(i+1)%3])))) for t in T for i in range(3)}
        if not all(tuple(sorted(e)) in edges for e in data['segments']) or abs(area(polygons(V[T])).sum()-poly.area)>1e-8:
            from shapely import constrained_delaunay_triangles
            tris=list(constrained_delaunay_triangles(poly).geoms); V=list(map(tuple,P)); idx={v:i for i,v in enumerate(V)}; stack=[]
            for tr in tris: stack.append(tuple(idx[tuple(v)] for v in list(tr.exterior.coords)[:3]))
            T=[]
            while stack:
                t=stack.pop(); xyz=np.asarray([V[i] for i in t]); ar=abs(np.linalg.det(xyz[1:]-xyz[0]))/2
                if ar>a:
                    j=len(V); V.append(tuple(xyz.mean(0))); stack.extend([(t[0],t[1],j),(t[1],t[2],j),(t[2],t[0],j)])
                else: T.append(t)
            V=np.asarray(V); T=np.asarray(T)
        det=np.linalg.det(V[T[:,1:]]-V[T[:,:1]]); neg=det<0; T[neg]=T[neg][:,[0,2,1]]
        assert np.all(np.linalg.det(V[T[:,1:]]-V[T[:,:1]])>0)
        assert abs(area(polygons(V[T])).sum()-poly.area)<1e-8
        return {'vertices':V,'triangles':T}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=7); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--h',type=float,required=True); ap.add_argument('--L0',type=float,default=1.); ap.add_argument('--T-ext',type=float,default=5.5); ap.add_argument('--neig',type=int,default=500); ap.add_argument('--out',required=True); ap.add_argument('--dense',action='store_true'); ap.add_argument('--pilot-fallback',action='store_true'); args=ap.parse_args()
    start=time.monotonic(); mesher='triangle'
    if args.pilot_fallback:
        bmsurf._triangle=PilotMesher; mesher='pilot_scipy_shapely'
    if bmsurf._triangle is None: raise RuntimeError('Install triangle, or explicitly use --pilot-fallback for exploratory runs only.')
    surf=BMSurface.random(args.n,np.random.default_rng(args.seed)); mesh=build_mesh(surf,h=args.h,L0=args.L0,T_ext=args.T_ext)
    mask=mesh.tag<=1; nn=mesh.nnodes
    bd=np.unique(np.concatenate([c.node for c in mesh.dtn_chains])); free=np.setdiff1d(mesh.nodes_S(),bd)
    K=restrict(stiffness(mesh.tri[mask],mesh.xy[mask],nn),free); M=restrict(mass(mesh.tri[mask],mesh.xy[mask],mesh.kind[mask],mesh.rho_const[mask],nn),free)
    print(f'seed={args.seed} h={args.h} DOF={len(free)} requested={args.neig}',flush=True)
    if not 0<args.neig<len(free): raise ValueError("requested eigenvalue count must be smaller than DOF")
    k=args.neig
    if args.dense:
        vals,vecs=la.eigh(K.toarray(),M.toarray(),subset_by_index=[0,k-1],driver='gvx',check_finite=False)
    else:
        vals,vecs=sla.eigsh(K,k=k,M=M,sigma=-.02,which='LM',tol=1e-10,v0=np.random.default_rng(42).standard_normal(len(free)))
    order=np.argsort(vals); vals=vals[order]; vecs=vecs[:,order]
    kv=K@vecs; mv=M@vecs; res=np.linalg.norm(kv-mv*vals,axis=0)/(np.linalg.norm(kv,axis=0)+np.abs(vals)*np.linalg.norm(mv,axis=0)+1e-30)
    chains=sorted(mesh.dtn_chains,key=lambda c:c.k)
    out=dict(schema='bm-relative-dirichlet-v1',n=args.n,seed=args.seed,h=args.h,L0=args.L0,T_ext=args.T_ext,mesher=mesher,boundary='Dirichlet',cusp_widths=sorted(int(k) for k in surf.k),depths=[math.log(c.Y) for c in chains],outer_lengths=[float(c.L) for c in chains],area_complete=2*args.n*math.pi,dof=len(free),n_eigenvalues=k,eigenvalues=vals.tolist(),max_relative_residual=float(res.max()),seconds=time.monotonic()-start,source_hashes={p:hashlib.sha256((Path(__file__).resolve().parents[1]/p).read_bytes()).hexdigest() for p in ['bmsurf.py','bmfem.py']},certified=False,solver='dense_gvx' if args.dense else 'arpack_shift_invert',numpy_version=np.__version__,scipy_version=scipy.__version__)
    path=Path(args.out); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(out,indent=2)+'\n'); tmp.replace(path)
    print(f'done lambda_max={vals[-1]:.5g}, residual={res.max():.2g}, seconds={out["seconds"]:.1f}',flush=True)

if __name__=='__main__': main()
