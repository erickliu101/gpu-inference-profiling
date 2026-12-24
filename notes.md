# Lab notebook

## Setup

- gcloud needs the project ID, not the display name: "gpu-test" is gpu-test-518420. `gcloud projects list` shows it.
- 22 Dec: no T4 free in any of 17 US zones. The global GPU quota was 1, so this was capacity, not quota. Got an L4 (g2-standard-4) in us-east4-a with a retry script that tried T4 and L4 zones.
- Stock env: torch 2.14.1, built with CUDA 13 wheels.
- VTC env: the torch 2.6.0 cu124 wheel reports git 2236df17 (v2.6.0-rc9), not 1eba9b3 as the plan said. Only one docs file differs, so the code VTC builds on is identical.
- VTC env: numpy had to be installed separately.
- C3k2 test: TODO paste the correctness, latency and memory lines, and how long it took.
- Docker was not on the image: installed docker.io and the NVIDIA Container Toolkit.
- TensorRT container 26.11: TensorRT 11.5.0.61. It runs in CUDA forward-compatibility mode (CUDA 13.5 on host driver 580). nsys is inside the container at /usr/local/cuda/bin/nsys.
- trtexec day-4 flags: TODO all ok, or list any MISSING.

Day1_memory.py results
(stock-env) erickliu@week1-t4:~/week1-lab$ python -i day1_memory.py                                    │
Parameters: 25,557,032 (~97.49 MiB in FP32)                                                            │
Allocated Memory: 97.73 MiB                                                                            │
-After inference-                                                                                      │
Allocated:     110.48 MiB                                                                              │
Max allocated: 181.95 MiB                                                                              │
Max reserved:  224.00 MiB                                                                              │
Free (device): 22103.12 MiB                                                                            │
Total (device):22563.12 MiB         


## Day 2: ResNet50, fp32, batch 8 (measure.py)

Full output: logs/resnet50_fp32_bs8_eager.txt. Report: reports/resnet50_fp32_bs8_eager.json

~~~
resnet50  fp32  batch 8  eager  on NVIDIA L4
  latency: median 7.746 ms, p90 7.775 ms over 50 iters
  weights: 97.5 MiB parameters + 0.2 MiB buffers; allocated after load: 97.7 MiB
  peak allocated 190.1 MiB, peak reserved 224.0 MiB, nvidia-smi 452.0 MiB (per_process)
  18 distinct kernels, 0.0 memcpy events per iter, data-movement share 0.0%
  top GPU kernels (ms per iter):
        0.904  sm80_xmma_fprop_implicit_gemm_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x128x16_stage4_warpsize2x
        0.893  void cudnn::bn_fw_inf_1C11_kernel_NCHW<float, float, true, 1>(float, float, cudnnTensorStruct, float
        0.881  void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<cha
        0.869  void cutlass::Kernel2<cutlass_80_tensorop_s1688gemm_256x64_16x4_nn_align4>(cutlass_80_tensorop_s1688
        0.678  void cudnn::engines_precompiled::nchwToNhwcKernel<float, float, float, false, true, (cudnnKernelData
        0.552  void cutlass::Kernel2<cutlass_80_tensorop_s1688gemm_64x64_16x6_nn_align4>(cutlass_80_tensorop_s1688g
        0.406  void cutlass::Kernel2<cutlass_80_tensorop_s1688gemm_64x64_16x6_nn_align1>(cutlass_80_tensorop_s1688g
        0.379  void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::launch_clamp_sc
        0.246  sm80_xmma_fprop_implicit_gemm_indexed_wo_smem_tf32f32_tf32f32_f32_nhwckrsc_nhwc_tilesize128x32x64_st
        0.201  _5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1
  check allocated_after_load_vs_weights_pct: 0.03
  check allocated_after_load_within_5pct: True
  check peak_allocated_le_peak_reserved: True
  check peak_reserved_lt_nvidia_smi: True
  check nvidia_smi_minus_peak_reserved_mib: 228.0
Report written to reports/resnet50_fp32_bs8_eager.json
~~~
