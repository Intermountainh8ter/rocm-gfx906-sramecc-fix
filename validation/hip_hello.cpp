#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void saxpy(int n, float a, const float* x, float* y){
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if(i<n) y[i] = a*x[i] + y[i];
}
int main(){
  int dev=0; hipGetDeviceCount(&dev); printf("HIP device count: %d\n", dev);
  hipDeviceProp_t p; hipGetDeviceProperties(&p,0);
  printf("Device0: %s  gcnArch=%s  CUs=%d  gmem=%.1fGB\n", p.name, p.gcnArchName, p.multiProcessorCount, p.totalGlobalMem/1e9);
  int n=1<<20; size_t sz=n*sizeof(float);
  float *hx=(float*)malloc(sz),*hy=(float*)malloc(sz);
  for(int i=0;i<n;i++){hx[i]=1.0f;hy[i]=2.0f;}
  float *dx,*dy; hipMalloc(&dx,sz); hipMalloc(&dy,sz);
  hipMemcpy(dx,hx,sz,hipMemcpyHostToDevice); hipMemcpy(dy,hy,sz,hipMemcpyHostToDevice);
  saxpy<<<(n+255)/256,256>>>(n,3.0f,dx,dy);
  hipDeviceSynchronize();
  hipMemcpy(hy,dy,sz,hipMemcpyDeviceToHost);
  printf("Result y[0]=%.1f (expect 5.0)  y[n-1]=%.1f\n", hy[0], hy[n-1]);
  hipFree(dx);hipFree(dy);free(hx);free(hy);
  return 0;
}
