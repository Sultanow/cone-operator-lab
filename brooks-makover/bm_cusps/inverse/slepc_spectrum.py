#!/usr/bin/env python3
"""Certified-complete Dirichlet spectra of deeply truncated BM surfaces with SLEPc spectrum slicing.

Same mesh and matrices as inverse/dirichlet_spectrum.py (bit-identical K, M; --element P2 uses the
isoparametric P2 discretisation of p2/bmp2.py on the fixed domain), but
  * Krylov-Schur with spectrum slicing on [lam_lo, lam_max] (shift-and-invert, MUMPS Cholesky),
    optionally split over MPI sub-communicators (--partitions), no global eigenvector storage;
  * completeness certificate by Sylvester inertia: nu(sigma) = #negative eigenvalues of K - sigma M
    = #eigenvalues below sigma (exact for the discrete problem); the run is marked certified only if
    nu(lam_max) - nu(lam_lo) equals the number of returned eigenvalues;
  * --audit FILE.json: inertia-only check of an existing (e.g. ARPACK) spectrum: compares
    nu(sigma) with the number of listed eigenvalues below sigma at --audit-points points.
  * --selftest: small problem (h = 0.12), compares with scipy eigsh.

Output schema bm-relative-dirichlet-v1 (+ certificate fields), readable by relative_decoder.py.

Run (example, 2 x 16 MPI ranks):
  mpiexec -n 32 python inverse/slepc_spectrum.py --seed 12 --h 0.03 --T-ext 7 --lam-max 1600 --partitions 16 \
      --out inverse/cluster_results_slepc/n7_s12_P1_h0.03_d7.0_slepc.json -st_mat_mumps_icntl_13 1 -st_mat_mumps_icntl_24 1
(-st_mat_mumps_icntl_13 1 makes MUMPS report the exact inertia in parallel inside the slicing; the
script sets the same option itself for its own end-point inertia checks.)
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def build_matrices(n, seed, h, L0, T_ext, element='P1'):
    if element == 'P2':                       # isoparametric P2 on the fixed domain (bm_cusps/p2/bmp2.py)
        sys.path.insert(0, str(HERE.parent / 'p2'))
        from bmsurf import BMSurface
        from bmp2 import build_mesh_fixed, p2_enrich, assemble_p2, restrict_free
        surf = BMSurface.random(n, np.random.default_rng(seed))
        m = build_mesh_fixed(surf, h, L0=L0, T_ext=T_ext)
        p2 = p2_enrich(m); K, M = assemble_p2(p2)
        K, M, free = restrict_free(K, M, p2['nn'], p2['dirichlet'])
        meta = dict(cusp_widths=m['cusp_widths'], depths=[float(math.log(y) + T_ext) for y in sorted(m['Y'])],
                    dof=int(len(free)), element='P2', domain='fixed: Y_c = k_c/L0',
                    fallback_elements=p2['n_fallback'])
        return K.tocsr(), M.tocsr(), meta
    import bmsurf
    from bmsurf import BMSurface, build_mesh
    from bmfem import stiffness, mass, restrict
    if bmsurf._triangle is None:
        raise RuntimeError('pip install triangle')
    surf = BMSurface.random(n, np.random.default_rng(seed))
    mesh = build_mesh(surf, h=h, L0=L0, T_ext=T_ext)
    mask = mesh.tag <= 1; nn = mesh.nnodes
    bd = np.unique(np.concatenate([c.node for c in mesh.dtn_chains]))
    free = np.setdiff1d(mesh.nodes_S(), bd)
    K = restrict(stiffness(mesh.tri[mask], mesh.xy[mask], nn), free).tocsr()
    M = restrict(mass(mesh.tri[mask], mesh.xy[mask], mesh.kind[mask], mesh.rho_const[mask], nn), free).tocsr()
    chains = sorted(mesh.dtn_chains, key=lambda c: c.k)
    meta = dict(cusp_widths=sorted(int(k) for k in surf.k), depths=[math.log(c.Y) for c in chains],
                outer_lengths=[float(c.L) for c in chains], dof=int(len(free)))
    return K, M, meta


def to_petsc(A, comm):
    """Distributed AIJ matrix from a scipy CSR matrix: contiguous row blocks as PETSC_DECIDE would choose."""
    from petsc4py import PETSc
    A = A.tocsr(); n = A.shape[0]
    size, rank = comm.getSize(), comm.getRank()
    nloc = n // size + (1 if rank < n % size else 0)
    r0 = rank * (n // size) + min(rank, n % size)
    sub = A[r0:r0 + nloc]
    P = PETSc.Mat().createAIJ(size=((nloc, n), (nloc, n)), comm=comm,
                              csr=(sub.indptr.astype(PETSc.IntType), sub.indices.astype(PETSc.IntType), sub.data))
    P.assemble()
    return P


def inertia_count(Kp, Mp, sigma, comm):
    """nu(sigma) = number of eigenvalues of (K, M) below sigma, via MUMPS LDL^T of K - sigma M."""
    from petsc4py import PETSc
    A = Kp.copy(); A.axpy(-sigma, Mp, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    A.setOption(PETSc.Mat.Option.SYMMETRIC, True)
    ksp = PETSc.KSP().create(comm=comm); ksp.setOperators(A); ksp.setType('preonly')
    pc = ksp.getPC(); pc.setType('cholesky'); pc.setFactorSolverType('mumps')
    pc.setFactorSetUpSolverType(); F = pc.getFactorMatrix()
    F.setMumpsIcntl(13, 1)                     # exact inertia in parallel (no ScaLAPACK root)
    F.setMumpsIcntl(24, 1)                     # null-pivot detection, required by MatGetInertia (PETSc >= 3.2x)
    ksp.setUp()
    nneg, nzero, npos = F.getInertia()
    ksp.destroy(); A.destroy()
    if nzero:
        raise RuntimeError('singular shift sigma=%g; move the interval end slightly' % sigma)
    return int(nneg)


def solve(K, M, lam_lo, lam_max, partitions, comm, tol):
    from petsc4py import PETSc
    from slepc4py import SLEPc
    Kp, Mp = to_petsc(K, comm), to_petsc(M, comm)
    for P in (Kp, Mp):
        P.setOption(PETSc.Mat.Option.SYMMETRIC, True)
    E = SLEPc.EPS().create(comm=comm)
    E.setOperators(Kp, Mp); E.setProblemType(SLEPc.EPS.ProblemType.GHEP)
    E.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
    E.setWhichEigenpairs(SLEPc.EPS.Which.ALL); E.setInterval(lam_lo, lam_max)
    E.setTolerances(tol=tol)
    st = E.getST(); st.setType(SLEPc.ST.Type.SINVERT)
    ksp = st.getKSP(); ksp.setType('preonly')
    pc = ksp.getPC(); pc.setType('cholesky'); pc.setFactorSolverType('mumps')
    E.setKrylovSchurPartitions(partitions)
    E.setFromOptions()                         # -mat_mumps_icntl_13 1 etc. from the command line
    t0 = time.monotonic(); E.solve(); t_solve = time.monotonic() - t0
    nconv = E.getConverged()
    vals = np.array(sorted(E.getEigenvalue(i).real for i in range(nconv)))
    errs = np.array([E.computeError(i, SLEPc.EPS.ErrorType.RELATIVE) for i in range(nconv)])
    nu_lo = inertia_count(Kp, Mp, lam_lo, comm); nu_hi = inertia_count(Kp, Mp, lam_max, comm)
    E.destroy(); Kp.destroy(); Mp.destroy()
    return vals, errs, nu_lo, nu_hi, t_solve


def audit(K, M, existing, points, comm):
    """Inertia-only completeness check of an existing spectrum (no eigenvectors)."""
    Kp, Mp = to_petsc(K, comm), to_petsc(M, comm)
    lam = np.sort(np.asarray(existing['eigenvalues']))
    rows = []
    for s in np.linspace(lam[0], lam[-1], points + 1)[1:]:
        # put the shift into a gap of the listed spectrum to avoid ambiguity at an eigenvalue
        i = np.searchsorted(lam, s); s = 0.5 * (lam[i - 1] + lam[min(i, len(lam) - 1)]) if 0 < i < len(lam) else s
        nu = inertia_count(Kp, Mp, s, comm)
        rows.append(dict(sigma=float(s), inertia=nu, listed=int(np.sum(lam < s)), missing=nu - int(np.sum(lam < s))))
    return rows


def selftest(comm):
    import scipy.sparse.linalg as sla
    K, M, meta = build_matrices(7, 12, 0.12, 1.0, 5.5)
    ref = np.sort(sla.eigsh(K, k=60, M=M, sigma=-0.02, which='LM', tol=1e-12)[0])
    vals, errs, nu_lo, nu_hi, _ = solve(K, M, -0.01, 0.5 * (ref[49] + ref[50]), min(2, comm.getSize()), comm, 1e-12)
    ok = len(vals) == 50 == nu_hi - nu_lo and np.allclose(vals, ref[:50], rtol=1e-9, atol=1e-11)
    print('selftest: %d eigenvalues, inertia %d, max |diff| %.2e -> %s'
          % (len(vals), nu_hi - nu_lo, np.abs(vals - ref[:len(vals)]).max() if len(vals) == 50 else float('nan'),
             'OK' if ok else 'FAILED'), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=7); ap.add_argument('--seed', type=int)
    ap.add_argument('--h', type=float); ap.add_argument('--L0', type=float, default=1.0)
    ap.add_argument('--T-ext', type=float, default=7.0)
    ap.add_argument('--lam-lo', type=float, default=-0.01); ap.add_argument('--lam-max', type=float, default=1500.0)
    ap.add_argument('--partitions', type=int, default=1); ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--out'); ap.add_argument('--audit'); ap.add_argument('--audit-points', type=int, default=20)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--element', choices=('P1', 'P2'), default='P1')
    args, petsc_args = ap.parse_known_args()
    # PETSc sees only the options argparse does not know (it would read '--h' as its help flag '-h')
    import petsc4py, slepc4py
    petsc4py.init([sys.argv[0]] + petsc_args); slepc4py.init([sys.argv[0]] + petsc_args)
    from petsc4py import PETSc
    comm = PETSc.COMM_WORLD
    rank = comm.getRank()
    if args.selftest:
        sys.exit(0 if selftest(comm) else 1)
    t0 = time.monotonic()
    K, M, meta = build_matrices(args.n, args.seed, args.h, args.L0, args.T_ext, args.element)
    if rank == 0:
        print('seed=%d h=%g T_ext=%g DOF=%d' % (args.seed, args.h, args.T_ext, meta['dof']), flush=True)
    if args.audit:
        ex = json.loads(Path(args.audit).read_text())
        for key in ('seed', 'h', 'T_ext', 'n'):
            if ex[key] != getattr(args, key):
                raise ValueError('audit file does not match --%s' % key)
        rows = audit(K, M, ex, args.audit_points, comm)
        if rank == 0:
            for r in rows:
                print('sigma=%10.4f inertia=%6d listed=%6d missing=%d' % (r['sigma'], r['inertia'], r['listed'], r['missing']))
            if args.out:
                Path(args.out).write_text(json.dumps(dict(audit_of=args.audit, rows=rows), indent=1) + '\n')
        return
    vals, errs, nu_lo, nu_hi, t_solve = solve(K, M, args.lam_lo, args.lam_max, args.partitions, comm, args.tol)
    certified = (nu_hi - nu_lo == len(vals)) and bool(len(vals))
    if rank == 0:
        import scipy, petsc4py, slepc4py
        out = dict(schema='bm-relative-dirichlet-v1', n=args.n, seed=args.seed, h=args.h, L0=args.L0, T_ext=args.T_ext,
                   mesher='triangle', boundary='Dirichlet', area_complete=2 * args.n * math.pi, **meta,
                   n_eigenvalues=int(len(vals)), eigenvalues=vals.tolist(),
                   max_relative_residual=float(errs.max()) if len(errs) else None,
                   interval=[args.lam_lo, args.lam_max], inertia=[nu_lo, nu_hi], certified=certified,
                   certificate='Sylvester inertia (MUMPS LDL^T) at both interval ends; discrete problem only',
                   seconds=time.monotonic() - t0, seconds_solve=t_solve,
                   solver='slepc_krylovschur_slicing_mumps', partitions=args.partitions, mpi_size=comm.getSize(),
                   source_hashes={p: hashlib.sha256((HERE.parent / p).read_bytes()).hexdigest()
                                  for p in ('bmsurf.py', 'bmfem.py', 'p2/bmp2.py') if (HERE.parent / p).exists()},
                   numpy_version=np.__version__, scipy_version=scipy.__version__,
                   petsc4py_version=petsc4py.__version__, slepc4py_version=slepc4py.__version__)
        path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=2) + '\n'); tmp.replace(path)
        print('done: %d eigenvalues in [%g, %g], inertia %d -> certified=%s, max residual %.2e, %.0f s'
              % (len(vals), args.lam_lo, args.lam_max, nu_hi - nu_lo, certified, out['max_relative_residual'] or -1,
                 out['seconds']), flush=True)


if __name__ == '__main__':
    main()
