// rocALUTION Jacobi-preconditioned CG solve, runnable on host (OpenMP) or GPU.
// Usage: roc_solve <A.mtx> <backend host|gpu> [precond jacobi|ilu]
#include <rocalution/rocalution.hpp>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>

using namespace rocalution;
using clk = std::chrono::high_resolution_clock;

int main(int argc, char** argv)
{
    if (argc < 3) { printf("usage: %s A.mtx host|gpu [jacobi|ilu]\n", argv[0]); return 1; }
    std::string mtx = argv[1];
    bool gpu = (std::strcmp(argv[2], "gpu") == 0);
    std::string pc = (argc > 3) ? argv[3] : "jacobi";

    if (gpu) set_device_rocalution(0);
    init_rocalution();
    info_rocalution();
    fprintf(stderr, "[trace] init done\n"); fflush(stderr);

    LocalMatrix<double> A;
    LocalVector<double> x, b;

    A.ReadFileMTX(mtx);
    fprintf(stderr, "[trace] mtx read\n"); fflush(stderr);
    int64_t N = A.GetM();
    x.Allocate("x", N);
    b.Allocate("b", N);
    b.Ones();
    x.Zeros();

    // Preconditioner
    Preconditioner<LocalMatrix<double>, LocalVector<double>, double>* p = nullptr;
    if (pc == "ilu") {
        p = new MultiColoredILU<LocalMatrix<double>, LocalVector<double>, double>();
    } else {
        p = new Jacobi<LocalMatrix<double>, LocalVector<double>, double>();
    }

    CG<LocalMatrix<double>, LocalVector<double>, double> ls;
    ls.SetOperator(A);
    ls.SetPreconditioner(*p);
    ls.Init(1e-10 /*abs*/, 1e-8 /*rel*/, 1e8 /*div*/, 10000 /*maxiter*/);
    ls.Verbose(0);

    if (gpu) { A.MoveToAccelerator(); x.MoveToAccelerator(); b.MoveToAccelerator(); }
    fprintf(stderr, "[trace] moved to backend\n"); fflush(stderr);

    // Build (includes preconditioner setup) -- time separately from solve
    auto tb0 = clk::now();
    ls.Build();
    if (gpu) _rocalution_sync();
    auto tb1 = clk::now();
    fprintf(stderr, "[trace] build done\n"); fflush(stderr);

    auto ts0 = clk::now();
    ls.Solve(b, &x);
    if (gpu) _rocalution_sync();
    auto ts1 = clk::now();

    int iters = ls.GetIterationCount();
    double res = ls.GetCurrentResidual();

    // residual ||b - A x|| / ||b||  (compute on same backend)
    LocalVector<double> r;
    r.Allocate("r", N);
    if (gpu) r.MoveToAccelerator();
    A.Apply(x, &r);          // r = A x
    r.ScaleAdd(-1.0, b);     // r = b - A x
    double rn = r.Norm();
    double bn = b.Norm();

    double build_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
    double solve_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

    printf("RESULT backend=%s pc=%s N=%ld nnz=%ld iters=%d "
           "rel_res=%.3e build_ms=%.1f solve_ms=%.1f total_ms=%.1f\n",
           gpu ? "gpu" : "host", pc.c_str(), (long)N, (long)A.GetNnz(),
           iters, rn / bn, build_ms, solve_ms, build_ms + solve_ms);

    // dump solution for cross-check
    x.MoveToHost();
    x.WriteFileASCII(mtx + ".x_" + (gpu ? "gpu" : "host") + ".txt");

    ls.Clear();
    delete p;
    stop_rocalution();
    return 0;
}
