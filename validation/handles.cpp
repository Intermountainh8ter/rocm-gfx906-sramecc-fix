#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsparse/rocsparse.h>
#include <cstdio>
int main(){
  hipSetDevice(0); printf("set dev0\n"); fflush(stdout);
  rocblas_handle bh; rocblas_status bs=rocblas_create_handle(&bh);
  printf("rocblas_create_handle status=%d\n",(int)bs); fflush(stdout);
  rocsparse_handle sh; rocsparse_status ss=rocsparse_create_handle(&sh);
  printf("rocsparse_create_handle status=%d\n",(int)ss); fflush(stdout);
  return 0;
}
