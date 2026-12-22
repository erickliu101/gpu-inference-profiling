# Environment

~~~
Collecting environment information...
PyTorch version: 2.14.1+cu130
Is debug build: False
CUDA used to build PyTorch: 13.0
ROCM used to build PyTorch: N/A

OS: Ubuntu 22.04.5 LTS (x86_64)
GCC version: (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0
Clang version: Could not collect
CMake version: Could not collect
Libc version: glibc-2.35

Python version: 3.10.12 (main, Dec  2 2026, 15:13:05) [GCC 11.4.0] (64-bit runtime)
Python platform: Linux-6.8.0-1077-gcp-x86_64-with-glibc2.35
Is CUDA available: True
CUDA runtime version: 12.9.41
CUDA_MODULE_LOADING set to: 
GPU models and configuration: GPU 0: NVIDIA L4
Nvidia driver version: 580.196.07
cuDNN version: Probably one of the following:
/usr/lib/x86_64-linux-gnu/libcudnn.so.9.13.0
/usr/lib/x86_64-linux-gnu/libcudnn_adv.so.9.13.0
/usr/lib/x86_64-linux-gnu/libcudnn_cnn.so.9.13.0
/usr/lib/x86_64-linux-gnu/libcudnn_engines_precompiled.so.9.13.0
/usr/lib/x86_64-linux-gnu/libcudnn_engines_runtime_compiled.so.9.13.0
/usr/lib/x86_64-linux-gnu/libcudnn_graph.so.9.13.0
/usr/lib/x86_64-linux-gnu/libcudnn_heuristic.so.9.13.0
/usr/lib/x86_64-linux-gnu/libcudnn_ops.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn_adv.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn_cnn.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn_engines_precompiled.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn_engines_runtime_compiled.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn_graph.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn_heuristic.so.9.13.0
/usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudnn_ops.so.9.13.0
Is XPU available: False
HIP runtime version: N/A
MIOpen runtime version: N/A
Is XNNPACK available: False
Caching allocator config: N/A

CPU:
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           46 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  4
On-line CPU(s) list:                     0-3
Vendor ID:                               GenuineIntel
Model name:                              Intel(R) Xeon(R) CPU @ 2.20GHz
CPU family:                              6
Model:                                   85
Thread(s) per core:                      2
Core(s) per socket:                      2
Socket(s):                               1
Stepping:                                7
BogoMIPS:                                4400.30
Flags:                                   fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx pdpe1gb rdtscp lm constant_tsc rep_good nopl xtopology nonstop_tsc cpuid tsc_known_freq pni pclmulqdq ssse3 fma cx16 pcid sse4_1 sse4_2 x2apic movbe popcnt aes xsave avx f16c rdrand hypervisor lahf_lm abm 3dnowprefetch ssbd ibrs ibpb stibp ibrs_enhanced fsgsbase tsc_adjust bmi1 hle avx2 smep bmi2 erms invpcid rtm mpx avx512f avx512dq rdseed adx smap clflushopt clwb avx512cd avx512bw avx512vl xsaveopt xsavec xgetbv1 xsaves arat avx512_vnni md_clear arch_capabilities
Hypervisor vendor:                       KVM
Virtualization type:                     full
L1d cache:                               64 KiB (2 instances)
L1i cache:                               64 KiB (2 instances)
L2 cache:                                2 MiB (2 instances)
L3 cache:                                38.5 MiB (1 instance)
NUMA node(s):                            1
NUMA node0 CPU(s):                       0-3
Vulnerability Gather data sampling:      Not affected
Vulnerability Indirect target selection: Mitigation; Aligned branch/return thunks
Vulnerability Itlb multihit:             Not affected
Vulnerability L1tf:                      Not affected
Vulnerability Mds:                       Not affected
Vulnerability Meltdown:                  Not affected
Vulnerability Mmio stale data:           Vulnerable: Clear CPU buffers attempted, no microcode; SMT Host state unknown
Vulnerability Reg file data sampling:    Not affected
Vulnerability Retbleed:                  Mitigation; Enhanced IBRS
Vulnerability Spec rstack overflow:      Not affected
Vulnerability Spec store bypass:         Mitigation; Speculative Store Bypass disabled via prctl
Vulnerability Spectre v1:                Mitigation; usercopy/swapgs barriers and __user pointer sanitization
Vulnerability Spectre v2:                Mitigation; Enhanced / Automatic IBRS; IBPB conditional; PBRSB-eIBRS SW sequence; BHI SW loop, KVM SW loop
Vulnerability Srbds:                     Not affected
Vulnerability Tsa:                       Not affected
Vulnerability Tsx async abort:           Vulnerable: Clear CPU buffers attempted, no microcode; SMT Host state unknown
Vulnerability Vmscape:                   Not affected

Versions of relevant libraries:
[pip3] numpy==2.2.6
[pip3] nvidia-cublas==13.1.1.3
[pip3] nvidia-cuda-cupti==13.0.85
[pip3] nvidia-cuda-nvrtc==13.0.88
[pip3] nvidia-cuda-runtime==13.0.96
[pip3] nvidia-cudnn-cu13==9.24.0.43
[pip3] nvidia-cufft==12.0.0.61
[pip3] nvidia-curand==10.4.0.35
[pip3] nvidia-cusolver==12.0.4.66
[pip3] nvidia-cusparse==12.6.3.3
[pip3] nvidia-cusparselt-cu13==0.8.1
[pip3] nvidia-nccl-cu13==2.30.7
[pip3] nvidia-nvjitlink==13.5.79
[pip3] nvidia-nvtx==13.0.85
[pip3] onnx==1.23.2
[pip3] onnx-ir==1.2.0
[pip3] onnxscript==0.7.2
[pip3] torch==2.14.1
[pip3] torchvision==0.29.2
[pip3] triton==3.8.0
[conda] Could not collect
Tue Dec 22 20:01:16 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.196.07             Driver Version: 580.196.07     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA L4                      On  |   00000000:00:03.0 Off |                    0 |
| N/A   42C    P0             18W /   72W |       0MiB /  23034MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
Python 3.10.12
annotated-doc==0.0.6
annotated-types==0.8.0
anyio==4.16.0
click==8.5.1
cuda-bindings==13.4.4
cuda-pathfinder==1.8.3
cuda-toolkit==13.0.3.0
exceptiongroup==1.3.2
filelock==4.1.0
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.14.0
httpx2==2.14.0
huggingface_hub==2.8.0
idna==3.22
Jinja2==3.1.6
markdown-it-py==4.4.0
MarkupSafe==3.0.4
mdurl==0.1.2
ml_dtypes==0.7.0
mpmath==1.3.0
networkx==3.4.2
numpy==2.2.6
nvidia-cublas==13.1.1.3
nvidia-cuda-cupti==13.0.85
nvidia-cuda-nvrtc==13.0.88
nvidia-cuda-runtime==13.0.96
nvidia-cudnn-cu13==9.24.0.43
nvidia-cufft==12.0.0.61
nvidia-cufile==1.15.1.6
nvidia-curand==10.4.0.35
nvidia-cusolver==12.0.4.66
nvidia-cusparse==12.6.3.3
nvidia-cusparselt-cu13==0.8.1
nvidia-ml-py==13.620.70
nvidia-nccl-cu13==2.30.7
nvidia-nvjitlink==13.5.79
nvidia-nvshmem-cu13==3.4.5
nvidia-nvtx==13.0.85
onnx==1.23.2
onnx-ir==1.2.0
onnxscript==0.7.2
packaging==26.4
pillow==12.3.0
protobuf==7.37.1
psutil==7.2.2
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.0
PyYAML==6.0.5
regex==2026.9.29
rich==15.0.0
safetensors==0.8.0
shellingham==1.5.4
sympy==1.14.0
tokenizers==0.23.3
tomli==2.5.0
torch==2.14.1
torchvision==0.29.2
tqdm==4.70.2
transformers==5.20.2
triton==3.8.0
truststore==0.10.5
typer==0.29.1
typing-inspection==0.4.5
typing_extensions==4.16.0
~~~

## Machine

- Google Cloud VM `week1-t4`, machine type g2-standard-4, zone us-east4-a
- GPU: NVIDIA L4 (24 GB). The plan assumed a T4; no T4s were available.
- Image: common-cu129-ubuntu-2204-nvidia-580 (Deep Learning VM)

## Install commands that worked

~~~
sudo apt-get update && sudo apt-get install -y tmux git python3-venv python3-dev build-essential
python3 -m venv ~/stock-env
source ~/stock-env/bin/activate
pip install --upgrade pip
pip install torch torchvision transformers psutil nvidia-ml-py onnx onnxscript
~~~
- Nsight Systems: NVIDIA Nsight Systems version 2025.1.3.140-251335620677v0
- Docker from Ubuntu's docker.io package (not preinstalled on the image), plus the NVIDIA Container Toolkit

## VTC environment (~/vtc-env)

~~
git clone --depth 1 https://github.com/ADAPT-uiuc/VTC.git ~/VTC
python3 -m venv ~/vtc-env
source ~/vtc-env/bin/activate
pip install --upgrade pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install numpy
TORCH_DIR=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")
cp "$TORCH_DIR/_inductor/compile_fx.py" "$TORCH_DIR/_inductor/compile_fx.py.orig"
cp "$TORCH_DIR/_inductor/config.py" "$TORCH_DIR/_inductor/config.py.orig"
cp ~/VTC/torch/_inductor/compile_fx.py ~/VTC/torch/_inductor/config.py "$TORCH_DIR/_inductor/"
cp -r ~/VTC/torch/_inductor/vtc "$TORCH_DIR/_inductor/"
~~

- The torch 2.6.0 wheel reports git version 2236df17 (tag v2.6.0-rc9), not 1eba9b3 as the plan expected. VTC is built on 1eba9b3 (tag v2.6.0), which differs from rc9 only in one documentation file, so the code is identical.
- The cu124 torch wheel does not install numpy; installed it separately to remove a warning.

## Docker and TensorRT

~~
sudo apt-get update && sudo apt-get install -y docker.io
# NVIDIA Container Toolkit (delete these lines if nvidia-ctk was already installed)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
# end of toolkit install
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
sudo groupadd -f docker && sudo usermod -aG docker $USER
docker pull nvcr.io/nvidia/tensorrt:26.11-py3
~~

## Versions recorded 2026-12-22

- VTC commit: d0b4a41 Initial VTC release
- VTC env: torch 2.6.0+cu124 git 2236df1770 triton 3.2.0 numpy 2.2.6
- Docker version 29.1.3, build 29.1.3-0ubuntu3~22.04.2
- NVIDIA Container Toolkit CLI version 1.20.2
- TensorRT container: nvcr.io/nvidia/tensorrt:26.11-py3, TensorRT 11.5.0.61
- The container runs in CUDA forward-compatibility mode: CUDA 13.5 (driver 620.70.08) on host kernel driver 580.196.07
- nsys inside the container: /usr/local/cuda/bin/nsys
