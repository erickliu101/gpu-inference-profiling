import torch
from torchvision.models import resnet50, ResNet50_Weights

MiB = 1024 ** 2

# 2. Load ResNet50 with IMAGENET1K_V2 weights onto the GPU, in eval mode
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).cuda().eval()
# 3. Print memory_allocated() after load, in MiB; compare with 25.6M params x 4 bytes
num_params = sum(p.numel() for p in model.parameters())
expected = num_params * 4
allocated = torch.cuda.memory_allocated()

print(f"Parameters: {num_params:,} (~{expected / MiB:.2f} MiB in FP32)")
print(f"Allocated Memory: {allocated / MiB:.2f} MiB")
# 4. Make a random input of shape (8, 3, 224, 224) on the GPU
x = torch.randn(8, 3, 224, 224, device="cuda")
# 5. with torch.inference_mode(): reset peak stats, out = model(x), synchronize
with torch.inference_mode():
    torch.cuda.reset_peak_memory_stats()
    out = model(x)
    torch.cuda.synchronize()
# 6. Print allocated, max allocated, max reserved, and mem_get_info() (free, total), in MiB
allocated_after = torch.cuda.memory_allocated()
max_allocated = torch.cuda.max_memory_allocated()
max_reserved = torch.cuda.max_memory_reserved()
free_mem, total_mem = torch.cuda.mem_get_info()

print("-After inference-")
print(f"Allocated:     {allocated_after / MiB:.2f} MiB")
print(f"Max allocated: {max_allocated / MiB:.2f} MiB")
print(f"Max reserved:  {max_reserved / MiB:.2f} MiB")
print(f"Free (device): {free_mem / MiB:.2f} MiB")
print(f"Total (device):{total_mem / MiB:.2f} MiB")
print(next(model.parameters()).device, x.device)
# 7. input("Check nvidia-smi now, then press Enter")
input("Check nvidia-smi now, then press Enter")
