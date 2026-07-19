#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
int main(){
  int n=1<<20; double *hx=new double[n]; for(int i=0;i<n;i++)hx[i]=1.0;
  double *dx; hipMalloc(&dx,n*sizeof(double)); hipMemcpy(dx,hx,n*sizeof(double),hipMemcpyHostToDevice);
  rocblas_handle h; if(rocblas_create_handle(&h)!=rocblas_status_success){printf("handle fail\n");return 1;}
  double res=0;
  rocblas_status s=rocblas_ddot(h,n,dx,1,dx,1,&res);
  hipDeviceSynchronize();
  printf("rocblas_ddot status=%d  dot(x,x)=%.1f (expect %d)\n",(int)s,res,n);
  return 0;
}
