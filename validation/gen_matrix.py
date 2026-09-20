#!/usr/bin/env python3
"""Generate a 3D 7-point Laplacian SPD matrix (conduction/Poisson type) as Matrix Market.
Also runs a scipy CPU CG reference solve for correctness + timing baseline.
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.io import mmwrite

def laplacian_3d(n):
    # n x n x n grid, 7-point stencil, Dirichlet -> SPD, diagonally dominant
    N = n*n*n
    # 1D second-difference
    e = np.ones(n)
    T = sp.diags([-e, 2*e, -e], [-1, 0, 1], shape=(n, n))
    I = sp.identity(n)
    A = (sp.kron(sp.kron(T, I), I)
         + sp.kron(sp.kron(I, T), I)
         + sp.kron(sp.kron(I, I), T)).tocsr()
    return A

def main():
    n = int(sys.argv[1])
    tag = sys.argv[2]
    A = laplacian_3d(n)
    N = A.shape[0]
    nnz = A.nnz
    print(f"[gen] n={n} DOF={N} nnz={nnz} avg_nnz/row={nnz/N:.1f}", flush=True)
    # rhs = ones
    b = np.ones(N)
    mmwrite(f"{tag}_A.mtx", A, symmetry='general', field='real', precision=17)
    # write rhs as plain text (rocalution reads dense vector via ReadFileASCII)
    np.savetxt(f"{tag}_b.txt", b)
    # scipy CPU CG reference (single-threaded spmv), tol matches C++ (1e-8 rel)
    b_norm = np.linalg.norm(b)
    it = {'k': 0}
    def cb(xk): it['k'] += 1
    t0 = time.perf_counter()
    # scipy renamed the relative-tolerance kwarg: `tol` before 1.12, `rtol` after
    # (and `tol` was removed in 1.14). Pick whichever this scipy accepts.
    import inspect
    _tol_kw = 'rtol' if 'rtol' in inspect.signature(cg).parameters else 'tol'
    x, info = cg(A, b, maxiter=10000, callback=cb, **{_tol_kw: 1e-8})
    t1 = time.perf_counter()
    res = np.linalg.norm(b - A@x)/b_norm
    np.savetxt(f"{tag}_x_scipy.txt", x)
    print(f"[scipy-cg] info={info} iters={it['k']} rel_res={res:.2e} "
          f"wall={t1-t0:.3f}s", flush=True)

if __name__ == "__main__":
    main()
