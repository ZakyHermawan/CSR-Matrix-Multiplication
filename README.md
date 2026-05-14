Simple example of CSR matmul
============================


How to compile:

1. `gcc -o run challenge.c -lm`

2. `./run`

BONUS (Vectorized version):
To run with qemu:

1. `riscv64-linux-gnu-gcc -o run challenge_vectorized.c -march=rv64gcv -O3 -static`

2. `qemu-riscv64 -cpu rv64,v=true,vlen=128 ./run`

All test passed!
