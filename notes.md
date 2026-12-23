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

