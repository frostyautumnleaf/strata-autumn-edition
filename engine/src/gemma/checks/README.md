Checks of the quantized mat-vec kernels (not built by CMake; run from this folder's parent):

    nvcc -O2 -std=c++17 -arch=sm_XX --use_fast_math -I.. mmvq_bench.cpp ../gemma_kernels.cu ../gemma_gemm.cu ../gemma_gguf.cpp -lcublas -o mmvq_bench
    mmvq_bench TARGET.gguf DRAFTER.gguf OUTDIR            # time and write products of real tensors at 1..16 columns; run again with GEMMA_MMVQ_OLD=1 and compare the files
    nvcc ... mmvq_synth.cpp ... -o mmvq_synth; mmvq_synth OUTDIR   # synthetic Q4_0/Q4_K/Q5_K/Q6_K/Q8_0 weights; same comparison; the files must be identical
