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
  * --save-matrices FILE.npz builds K, M once and exits; --matrices FILE.npz loads them instead of building.
    inverse/slurm/slepc_trace10.sbatch uses this to run many independent one-process slices of an interval
    (each with its own inertia certificate), so that a crash in one MUMPS factorisation costs one slice only.

Output schema bm-relative-dirichlet-v1 (+ certificate fields), readable by relative_decoder.py.

Run (example, 32 MPI ranks, one slicing partition per rank, i.e. sequential MUMPS factorisations):
  mpiexec -n 32 python inverse/slepc_spectrum.py --seed 12 --h 0.03 --T-ext 7 --lam-max 1600 --partitions 32 \
      --out inverse/cluster_results_slepc/n7_s12_P1_h0.03_d7.0_slepc.json
The end-point certificate uses a sequential LDL^T on rank 0 (inertia_seq). A distributed MUMPS
factorisation (ICNTL(13)=1, ICNTL(24)=1, PETSc 3.26) under-counted the inertia in the Dec 2026 audit,
so slicing partitions should hold one rank each; the parallel count is still reported as a diagnostic.
The slicing itself runs with -eps_krylovschur_detect_zeros and MUMPS ICNTL(13)=ICNTL(24)=1,
CNTL(3)=1e-12 (set by the script unless given on the command line).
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


def save_matrices(path, K, M, meta, args):
    K, M = K.tocsr(), M.tocsr()
    key = dict(n=args.n, seed=args.seed, h=args.h, L0=args.L0, T_ext=args.T_ext, element=args.element)
    tmp = Path(str(path) + '.tmp.npz')
    np.savez(tmp, K_data=K.data, K_indices=K.indices, K_indptr=K.indptr, M_data=M.data, M_indices=M.indices,
             M_indptr=M.indptr, shape=np.array(K.shape), meta=json.dumps(meta), key=json.dumps(key))
    tmp.replace(path)


def load_matrices(path, args):
    import scipy.sparse as sp
    z = np.load(path)
    key = json.loads(str(z['key']))
    want = dict(n=args.n, seed=args.seed, h=args.h, L0=args.L0, T_ext=args.T_ext, element=args.element)
    if key != want:
        raise ValueError('matrix file %s was built for %s, not %s' % (path, key, want))
    shp = tuple(z['shape'])
    K = sp.csr_matrix((z['K_data'], z['K_indices'], z['K_indptr']), shape=shp)
    M = sp.csr_matrix((z['M_data'], z['M_indices'], z['M_indptr']), shape=shp)
    return K, M, json.loads(str(z['meta']))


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


def _mumps_inertia(A, comm):
    """(nneg, nzero) of a symmetric PETSc matrix A from a MUMPS LDL^T factorisation."""
    from petsc4py import PETSc
    A.setOption(PETSc.Mat.Option.SYMMETRIC, True)
    ksp = PETSc.KSP().create(comm=comm); ksp.setOperators(A); ksp.setType('preonly')
    pc = ksp.getPC(); pc.setType('cholesky'); pc.setFactorSolverType('mumps')
    pc.setFactorSetUpSolverType(); F = pc.getFactorMatrix()
    F.setMumpsIcntl(13, 1)                     # no ScaLAPACK root (required by MatGetInertia in parallel)
    F.setMumpsIcntl(24, 1)                     # null-pivot detection, required by MatGetInertia (PETSc >= 3.2x)
    ksp.setUp()
    nneg, nzero, npos = F.getInertia()
    ksp.destroy()
    return int(nneg), int(nzero)


def inertia_seq(K, M, sigma):
    """nu(sigma) = number of eigenvalues of (K, M) below sigma, from a SEQUENTIAL MUMPS LDL^T of
    K - sigma M on the calling rank. This is the certificate: the parallel MUMPS inertia
    (inertia_par, 4 ranks) under-counted by 70-110 eigenvalues (8-12 %) at sigma ~ 250-320 in the
    ARPACK audit of n7_s5946_h0.08_d5.5 (Dec 2026), while a sequential LDL^T reproduced the listed
    counts exactly."""
    from petsc4py import PETSc
    A = (K - sigma * M).tocsr(); A.sort_indices()
    P = PETSc.Mat().createAIJ(size=A.shape, comm=PETSc.COMM_SELF,
                              csr=(A.indptr.astype(PETSc.IntType), A.indices.astype(PETSc.IntType), A.data))
    nneg, nzero = _mumps_inertia(P, PETSc.COMM_SELF); P.destroy()
    if nzero:
        raise RuntimeError('singular shift sigma=%g; move the interval end slightly' % sigma)
    return nneg


def inertia_par(Kp, Mp, sigma, comm):
    """Same count from a distributed MUMPS factorisation (kept only as a diagnostic, not trusted)."""
    from petsc4py import PETSc
    A = Kp.copy(); A.axpy(-sigma, Mp, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    nneg, nzero = _mumps_inertia(A, comm); A.destroy()
    return nneg, nzero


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
    # SLEPc's own recipe for robust slicing with MUMPS (src/eps/tutorials/ex25.c): zero detection, i.e.
    # a shift that hits an eigenvalue is recognised and moved, plus exact MUMPS inertia and null-pivot
    # detection with an explicit tolerance. Without it, P2 runs on h = 0.06 hung or crashed (Dec 2026).
    opts = PETSc.Options()
    for key, val in (('eps_krylovschur_detect_zeros', 'true'), ('mat_mumps_icntl_13', '1'),
                     ('mat_mumps_icntl_24', '1'), ('mat_mumps_cntl_3', '1e-12')):
        if not opts.hasName(key):              # command line wins
            opts.setValue(key, val)
    E.setFromOptions()
    t0 = time.monotonic(); E.solve(); t_solve = time.monotonic() - t0
    nconv = E.getConverged()
    vals = np.array(sorted(E.getEigenvalue(i).real for i in range(nconv)))
    errs = np.array([E.computeError(i, SLEPc.EPS.ErrorType.RELATIVE) for i in range(nconv)])
    par = [inertia_par(Kp, Mp, s, comm)[0] for s in (lam_lo, lam_max)]       # diagnostic only
    E.destroy(); Kp.destroy(); Mp.destroy()
    # certificate: sequential LDL^T on rank 0 (the only rank that reports)
    nu = [inertia_seq(K, M, s) for s in (lam_lo, lam_max)] if comm.getRank() == 0 else [None, None]
    return vals, errs, nu[0], nu[1], t_solve, par


def audit(K, M, existing, points, comm):
    """Inertia-only completeness check of an existing spectrum (no eigenvectors):
    sequential LDL^T on rank 0 (certificate) next to the distributed one (diagnostic)."""
    Kp, Mp = to_petsc(K, comm), to_petsc(M, comm)
    lam = np.sort(np.asarray(existing['eigenvalues']))
    rows = []
    for s in np.linspace(lam[0], lam[-1], points + 1)[1:]:
        # put the shift into a gap of the listed spectrum to avoid ambiguity at an eigenvalue
        i = np.searchsorted(lam, s); s = 0.5 * (lam[i - 1] + lam[min(i, len(lam) - 1)]) if 0 < i < len(lam) else s
        par, _ = inertia_par(Kp, Mp, s, comm)
        seq = inertia_seq(K, M, s) if comm.getRank() == 0 else None
        listed = int(np.sum(lam < s))
        rows.append(dict(sigma=float(s), inertia=seq, inertia_parallel=par, listed=listed,
                         missing=None if seq is None else seq - listed))
    Kp.destroy(); Mp.destroy()
    return rows


def selftest(comm):
    import scipy.sparse.linalg as sla
    K, M, meta = build_matrices(7, 12, 0.12, 1.0, 5.5)
    ref = np.sort(sla.eigsh(K, k=60, M=M, sigma=-0.02, which='LM', tol=1e-12)[0])
    vals, errs, nu_lo, nu_hi, _, par = solve(K, M, -0.01, 0.5 * (ref[49] + ref[50]), comm.getSize(), comm, 1e-12)
    if comm.getRank() != 0:
        return True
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
    ap.add_argument('--save-matrices'); ap.add_argument('--matrices')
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
    if args.matrices:
        K, M, meta = load_matrices(args.matrices, args)
    else:
        K, M, meta = build_matrices(args.n, args.seed, args.h, args.L0, args.T_ext, args.element)
    if rank == 0:
        print('seed=%d h=%g T_ext=%g DOF=%d' % (args.seed, args.h, args.T_ext, meta['dof']), flush=True)
    if args.save_matrices:
        if rank == 0:
            save_matrices(args.save_matrices, K, M, meta, args)
            print('matrices saved: %s (%.0f s)' % (args.save_matrices, time.monotonic() - t0), flush=True)
        return
    if args.audit:
        ex = json.loads(Path(args.audit).read_text())
        for key in ('seed', 'h', 'T_ext', 'n'):
            if ex[key] != getattr(args, key):
                raise ValueError('audit file does not match --%s' % key)
        rows = audit(K, M, ex, args.audit_points, comm)
        if rank == 0:
            for r in rows:
                print('sigma=%10.4f inertia=%6d listed=%6d missing=%d   (parallel MUMPS: %d)'
                      % (r['sigma'], r['inertia'], r['listed'], r['missing'], r['inertia_parallel']))
            if args.out:
                Path(args.out).write_text(json.dumps(dict(audit_of=args.audit, rows=rows), indent=1) + '\n')
        return
    vals, errs, nu_lo, nu_hi, t_solve, par = solve(K, M, args.lam_lo, args.lam_max, args.partitions, comm, args.tol)
    if rank == 0:
        certified = (nu_hi - nu_lo == len(vals)) and bool(len(vals))
        import scipy, petsc4py, slepc4py
        out = dict(schema='bm-relative-dirichlet-v1', n=args.n, seed=args.seed, h=args.h, L0=args.L0, T_ext=args.T_ext,
                   mesher='triangle', boundary='Dirichlet', area_complete=2 * args.n * math.pi, **meta,
                   n_eigenvalues=int(len(vals)), eigenvalues=vals.tolist(),
                   max_relative_residual=float(errs.max()) if len(errs) else None,
                   interval=[args.lam_lo, args.lam_max], inertia=[nu_lo, nu_hi], certified=certified,
                   inertia_parallel_diagnostic=par,
                   certificate='Sylvester inertia (sequential MUMPS LDL^T) at both interval ends; discrete problem only',
                   seconds=time.monotonic() - t0, seconds_solve=t_solve,
                   solver='slepc_krylovschur_slicing_mumps', partitions=args.partitions, mpi_size=comm.getSize(),
                   source_hashes={p: hashlib.sha256((HERE.parent / p).read_bytes()).hexdigest()
                                  for p in ('bmsurf.py', 'bmfem.py', 'p2/bmp2.py') if (HERE.parent / p).exists()},
                   numpy_version=np.__version__, scipy_version=scipy.__version__,
                   petsc4py_version=petsc4py.__version__, slepc4py_version=slepc4py.__version__)
        path = Path(args.out); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(out, indent=2) + '\n'); tmp.replace(path)
        print('done: %d eigenvalues in [%g, %g], inertia %d (parallel MUMPS: %d) -> certified=%s, max residual %.2e, %.0f s'
              % (len(vals), args.lam_lo, args.lam_max, nu_hi - nu_lo, par[1] - par[0], certified,
                 out['max_relative_residual'] or -1, out['seconds']), flush=True)


if __name__ == '__main__':
    main()
