#include <rocalution/rocalution.hpp>
#include <cstdio>
using namespace rocalution;
int main(int argc, char** argv){
  set_device_rocalution(0);
  init_rocalution();
  LocalMatrix<double> A; A.ReadFileMTX(argv[1]);
  int64_t N=A.GetM();
  LocalVector<double> x,r;
  x.Allocate("x",N); r.Allocate("r",N); x.Ones();
  // host SpMV
  A.Apply(x,&r); double hn=r.Norm();
  printf("HOST  ||A*1|| = %.10e\n", hn);
  // gpu SpMV
  A.MoveToAccelerator(); x.MoveToAccelerator(); r.MoveToAccelerator();
  A.Apply(x,&r); _rocalution_sync(); double gn=r.Norm();
  printf("GPU   ||A*1|| = %.10e\n", gn);
  printf("rel diff = %.3e\n", (hn!=0)?(gn-hn)/hn:gn);
  stop_rocalution();
  return 0;
}
