#include <rocalution/rocalution.hpp>
#include <cstdio>
using namespace rocalution;
int main(){
  init_rocalution();
  printf("[min] init ok\n"); fflush(stdout);
  info_rocalution();
  printf("[min] info ok\n"); fflush(stdout);
  LocalMatrix<double> A;
  A.ReadFileMTX("s50_A.mtx");
  printf("[min] read ok M=%ld nnz=%ld\n",(long)A.GetM(),(long)A.GetNnz()); fflush(stdout);
  A.MoveToAccelerator();
  printf("[min] moved ok\n"); fflush(stdout);
  stop_rocalution();
  printf("[min] stop ok\n"); fflush(stdout);
  return 0;
}
