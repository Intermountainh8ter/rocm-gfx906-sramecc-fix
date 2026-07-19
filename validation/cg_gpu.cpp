// Jacobi-preconditioned CG for a 3D 7-point Laplacian (conduction/Poisson SPD system).
// GPU path uses custom HIP kernels (compiled for the exact device ISA, so it runs where
// the prebuilt rocBLAS/rocSPARSE kernels segfault on gfx906:sramecc-).
// CPU path uses the identical algorithm parallelized with OpenMP across all cores.
// Usage: cg_gpu <n>   (grid is n x n x n, DOF = n^3)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <omp.h>

using clk = std::chrono::high_resolution_clock;
static double ms(clk::time_point a, clk::time_point b){
    return std::chrono::duration<double, std::milli>(b - a).count();
}
#define HC(x) do{ hipError_t e=(x); if(e!=hipSuccess){ \
    printf("HIP err %s at %d: %s\n", #x, __LINE__, hipGetErrorString(e)); exit(1);} }while(0)

// ---- build 3D 7-point Laplacian in CSR (Dirichlet, SPD, diag dominant) ----
static void build_laplacian(int n, std::vector<int>& rp, std::vector<int>& ci,
                            std::vector<double>& v)
{
    int64_t N = (int64_t)n*n*n;
    rp.resize(N+1);
    // count then fill
    rp[0]=0;
    // reserve ~7 per row
    ci.reserve(N*7); v.reserve(N*7);
    auto idx=[&](int i,int j,int k){ return (int64_t)(k*n + j)*n + i; };
    for(int k=0;k<n;k++) for(int j=0;j<n;j++) for(int i=0;i<n;i++){
        int64_t row = idx(i,j,k);
        // off-diagonals -1, diagonal = 6 (full 6 regardless of boundary -> SPD Dirichlet)
        if(k>0){ ci.push_back(idx(i,j,k-1)); v.push_back(-1.0); }
        if(j>0){ ci.push_back(idx(i,j-1,k)); v.push_back(-1.0); }
        if(i>0){ ci.push_back(idx(i-1,j,k)); v.push_back(-1.0); }
        ci.push_back(row); v.push_back(6.0);
        if(i<n-1){ ci.push_back(idx(i+1,j,k)); v.push_back(-1.0); }
        if(j<n-1){ ci.push_back(idx(i,j+1,k)); v.push_back(-1.0); }
        if(k<n-1){ ci.push_back(idx(i,j,k+1)); v.push_back(-1.0); }
        rp[row+1]=(int)ci.size();
    }
}

// ---------------- GPU kernels ----------------
__global__ void k_spmv(int N,const int*rp,const int*ci,const double*v,const double*x,double*y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N){ double s=0; for(int k=rp[i];k<rp[i+1];k++) s+=v[k]*x[ci[k]]; y[i]=s; }
}
__global__ void k_axpy(int N,double a,const double*x,double*y){ // y+=a*x
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<N) y[i]+=a*x[i];
}
__global__ void k_xpay(int N,double a,const double*x,double*y){ // y=x+a*y
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<N) y[i]=x[i]+a*y[i];
}
__global__ void k_ewmul(int N,const double*a,const double*b,double*y){ // y=a*b elementwise
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<N) y[i]=a[i]*b[i];
}
__global__ void k_dot(int N,const double*a,const double*b,double*partial){
    __shared__ double s[256];
    int t=threadIdx.x; int i=blockIdx.x*blockDim.x+t;
    double v=(i<N)?a[i]*b[i]:0.0; s[t]=v; __syncthreads();
    for(int o=blockDim.x/2;o>0;o>>=1){ if(t<o) s[t]+=s[t+o]; __syncthreads(); }
    if(t==0) partial[blockIdx.x]=s[0];
}

struct GpuTimes{ double h2d, solve, d2h; int iters; double relres; };

static GpuTimes solve_gpu(int N,const std::vector<int>&rp,const std::vector<int>&ci,
                          const std::vector<double>&v,const std::vector<double>&diag,
                          const std::vector<double>&b, int maxit,double rtol)
{
    int nnz=(int)ci.size();
    int TPB=256; int nb=(N+TPB-1)/TPB;
    int *drp,*dci; double *dv,*dx,*dr,*dz,*dp,*dAp,*ddinv,*dpart,*db;
    std::vector<double> dinv(N); for(int i=0;i<N;i++) dinv[i]=1.0/diag[i];
    HC(hipMalloc(&drp,(N+1)*sizeof(int)));  HC(hipMalloc(&dci,nnz*sizeof(int)));
    HC(hipMalloc(&dv,nnz*sizeof(double)));  HC(hipMalloc(&dx,N*sizeof(double)));
    HC(hipMalloc(&dr,N*sizeof(double)));    HC(hipMalloc(&dz,N*sizeof(double)));
    HC(hipMalloc(&dp,N*sizeof(double)));    HC(hipMalloc(&dAp,N*sizeof(double)));
    HC(hipMalloc(&ddinv,N*sizeof(double))); HC(hipMalloc(&db,N*sizeof(double)));
    HC(hipMalloc(&dpart,nb*sizeof(double)));
    std::vector<double> part(nb);
    auto reduce=[&](double*a,double*bb)->double{
        k_dot<<<nb,TPB>>>(N,a,bb,dpart);
        HC(hipMemcpy(part.data(),dpart,nb*sizeof(double),hipMemcpyDeviceToHost));
        double s=0; for(int i=0;i<nb;i++) s+=part[i]; return s; };

    auto t0=clk::now();
    HC(hipMemcpy(drp,rp.data(),(N+1)*sizeof(int),hipMemcpyHostToDevice));
    HC(hipMemcpy(dci,ci.data(),nnz*sizeof(int),hipMemcpyHostToDevice));
    HC(hipMemcpy(dv,v.data(),nnz*sizeof(double),hipMemcpyHostToDevice));
    HC(hipMemcpy(db,b.data(),N*sizeof(double),hipMemcpyHostToDevice));
    HC(hipMemcpy(ddinv,dinv.data(),N*sizeof(double),hipMemcpyHostToDevice));
    HC(hipMemset(dx,0,N*sizeof(double)));
    HC(hipDeviceSynchronize());
    auto t1=clk::now();

    // r=b (x0=0); z=Minv r; p=z
    HC(hipMemcpy(dr,db,N*sizeof(double),hipMemcpyDeviceToDevice));
    k_ewmul<<<nb,TPB>>>(N,ddinv,dr,dz);
    HC(hipMemcpy(dp,dz,N*sizeof(double),hipMemcpyDeviceToDevice));
    double bnorm=std::sqrt(reduce(db,db));
    double rz=reduce(dr,dz);
    int it=0; double rn=std::sqrt(reduce(dr,dr));
    for(it=0; it<maxit && rn/bnorm>rtol; ++it){
        k_spmv<<<nb,TPB>>>(N,drp,dci,dv,dp,dAp);
        double pAp=reduce(dp,dAp);
        double alpha=rz/pAp;
        k_axpy<<<nb,TPB>>>(N,alpha,dp,dx);
        k_axpy<<<nb,TPB>>>(N,-alpha,dAp,dr);
        k_ewmul<<<nb,TPB>>>(N,ddinv,dr,dz);
        double rz_new=reduce(dr,dz);
        double beta=rz_new/rz;
        k_xpay<<<nb,TPB>>>(N,beta,dz,dp);
        rz=rz_new;
        rn=std::sqrt(reduce(dr,dr));
    }
    HC(hipDeviceSynchronize());
    auto t2=clk::now();
    std::vector<double> x(N);
    HC(hipMemcpy(x.data(),dx,N*sizeof(double),hipMemcpyDeviceToHost));
    auto t3=clk::now();

    // true residual on host
    std::vector<double> Ax(N,0.0);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<N;i++){ double s=0; for(int k=rp[i];k<rp[i+1];k++) s+=v[k]*x[ci[k]]; Ax[i]=s; }
    double num=0,den=0;
    for(int i=0;i<N;i++){ double d=b[i]-Ax[i]; num+=d*d; den+=b[i]*b[i]; }
    GpuTimes r{ms(t0,t1),ms(t1,t2),ms(t2,t3),it,std::sqrt(num/den)};
    hipFree(drp);hipFree(dci);hipFree(dv);hipFree(dx);hipFree(dr);hipFree(dz);
    hipFree(dp);hipFree(dAp);hipFree(ddinv);hipFree(db);hipFree(dpart);
    return r;
}

// ---------------- CPU (OpenMP) CG, NUMA-aware, persistent parallel region ----------------
// Uses first-touch initialization (each thread allocates the pages it will later work on
// via a static schedule) and a single persistent parallel region for the whole iteration,
// which avoids the fork/join + cross-socket memory artifacts of naive per-op parallelism.
static void solve_cpu(int N,const std::vector<int>&rp_in,const std::vector<int>&ci_in,
                      const std::vector<double>&v_in,const std::vector<double>&diag,
                      const std::vector<double>&b,int maxit,double rtol,
                      double&solve_ms,int&iters,double&relres)
{
    int nnz=(int)ci_in.size();
    // raw buffers (malloc = untouched pages) so first-touch decides NUMA placement
    int    *rp=(int*)malloc((N+1)*sizeof(int));
    int    *ci=(int*)malloc((size_t)nnz*sizeof(int));
    double *v =(double*)malloc((size_t)nnz*sizeof(double));
    double *x=(double*)malloc(N*sizeof(double)), *r=(double*)malloc(N*sizeof(double));
    double *z=(double*)malloc(N*sizeof(double)), *p=(double*)malloc(N*sizeof(double));
    double *Ap=(double*)malloc(N*sizeof(double)), *dinv=(double*)malloc(N*sizeof(double));
    double *bb=(double*)malloc(N*sizeof(double));
    int nth=omp_get_max_threads();
    double *acc=(double*)calloc((size_t)nth*8,sizeof(double)); // padded per-thread accum

    // first-touch copy: static schedule => thread t touches its row-range pages
    #pragma omp parallel for schedule(static)
    for(int i=0;i<N;i++){
        rp[i]=rp_in[i];
        for(int k=rp_in[i];k<rp_in[i+1];k++){ ci[k]=ci_in[k]; v[k]=v_in[k]; }
        x[i]=0.0; r[i]=b[i]; bb[i]=b[i]; dinv[i]=1.0/diag[i]; z[i]=dinv[i]*b[i]; p[i]=z[i];
    }
    rp[N]=rp_in[N];

    double rz=0,bnorm2=0,alpha=0,beta=0,pAp=0,rz_new=0,rn2=0;
    int it=0;               // shared, written only from a single region
    auto t0=clk::now();
    #pragma omp parallel
    {
        int tid=omp_get_thread_num();
        // initial bnorm2 and rz
        double lb=0,lrz=0;
        #pragma omp for schedule(static) nowait
        for(int i=0;i<N;i++){ lb+=bb[i]*bb[i]; lrz+=r[i]*z[i]; }
        acc[tid*8]=lb; acc[tid*8+1]=lrz;
        #pragma omp barrier
        #pragma omp single
        { bnorm2=0; rz=0; for(int t=0;t<nth;t++){bnorm2+=acc[t*8]; rz+=acc[t*8+1];} }

        int lit;            // PRIVATE loop counter (all threads iterate in lockstep)
        for(lit=0; lit<maxit; ++lit){
            // Ap = A p ; pAp = p.Ap
            double lpap=0;
            #pragma omp for schedule(static) nowait
            for(int i=0;i<N;i++){ double s=0; for(int k=rp[i];k<rp[i+1];k++) s+=v[k]*p[ci[k]]; Ap[i]=s; lpap+=p[i]*s; }
            acc[tid*8+2]=lpap;
            #pragma omp barrier
            #pragma omp single
            { pAp=0; for(int t=0;t<nth;t++) pAp+=acc[t*8+2]; alpha=rz/pAp; }
            // x+=a p ; r-=a Ap ; z=Minv r ; accumulate rz_new and ||r||^2
            double lrzn=0,lrn=0;
            #pragma omp for schedule(static) nowait
            for(int i=0;i<N;i++){ x[i]+=alpha*p[i]; r[i]-=alpha*Ap[i]; z[i]=dinv[i]*r[i]; lrzn+=r[i]*z[i]; lrn+=r[i]*r[i]; }
            acc[tid*8+3]=lrzn; acc[tid*8+4]=lrn;
            #pragma omp barrier
            #pragma omp single
            { rz_new=0; rn2=0; for(int t=0;t<nth;t++){rz_new+=acc[t*8+3]; rn2+=acc[t*8+4];} beta=rz_new/rz; rz=rz_new; }
            if(rn2 <= rtol*rtol*bnorm2) break;
            // p = z + beta p
            #pragma omp for schedule(static)
            for(int i=0;i<N;i++) p[i]=z[i]+beta*p[i];
        }
        #pragma omp single
        it = lit+1;
    }
    auto t1=clk::now();
    solve_ms=ms(t0,t1); iters=it;
    // true residual
    double num=0,den=0;
    #pragma omp parallel for reduction(+:num,den) schedule(static)
    for(int i=0;i<N;i++){ double s=0; for(int k=rp[i];k<rp[i+1];k++) s+=v[k]*x[ci[k]]; double d=bb[i]-s; num+=d*d; den+=bb[i]*bb[i]; }
    relres=std::sqrt(num/den);
    free(rp);free(ci);free(v);free(x);free(r);free(z);free(p);free(Ap);free(dinv);free(bb);free(acc);
}

int main(int argc,char**argv){
    int n = (argc>1)?atoi(argv[1]):100;
    int maxit=20000; double rtol=1e-8;
    std::vector<int> rp,ci; std::vector<double> v;
    auto tb0=clk::now();
    build_laplacian(n,rp,ci,v);
    int64_t N=(int64_t)n*n*n; int nnz=(int)ci.size();
    std::vector<double> diag(N), b(N,1.0);
    for(int i=0;i<N;i++) for(int k=rp[i];k<rp[i+1];k++) if(ci[k]==i) diag[i]=v[k];
    auto tb1=clk::now();
    printf("=== n=%d  DOF=%ld  nnz=%d  (build %.0f ms) ===\n",n,(long)N,nnz,ms(tb0,tb1));

    int nthreads=omp_get_max_threads();
    double cpu_ms; int cpu_it; double cpu_rr;
    solve_cpu(N,rp,ci,v,diag,b,maxit,rtol,cpu_ms,cpu_it,cpu_rr);
    printf("CPU  (OpenMP %2d thr): iters=%d rel_res=%.2e  solve=%.1f ms\n",
           nthreads,cpu_it,cpu_rr,cpu_ms);

    GpuTimes g=solve_gpu(N,rp,ci,v,diag,b,maxit,rtol);
    printf("GPU  (HIP gfx906)   : iters=%d rel_res=%.2e  solve=%.1f ms "
           "(H2D=%.1f D2H=%.1f)  total_incl_xfer=%.1f ms\n",
           g.iters,g.relres,g.solve,g.h2d,g.d2h,g.h2d+g.solve+g.d2h);
    printf("SPEEDUP (solve-only) CPU/GPU = %.2fx   (incl transfer = %.2fx)\n",
           cpu_ms/g.solve, cpu_ms/(g.h2d+g.solve+g.d2h));
    return 0;
}
