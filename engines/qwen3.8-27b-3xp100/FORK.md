# What the P100 fork adds

**Forked from:** https://github.com/Kmic-68/llama.cpp, branch `p100-optimizations` @ `bbad6fc` (OPTLOG 329, upstream merge ca89968a2). It is a P100 fork with tensor split over P2P, CUDA graphs re-enabled before Volta, and fp32-dequant GEMV kernels. Built in `build-opt/`.

**Code changes: none** (clean, even with origin).

**Our customization:** the launch recipe in [README.md](README.md#launch-recipe).
