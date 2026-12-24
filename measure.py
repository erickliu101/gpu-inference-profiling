#!/usr/bin/env python3
"""measure.py: one measurement script for every model and backend this week.

For one model it measures
  - latency (median and p90), in a pass without the profiler,
  - memory: parameter and buffer bytes, PyTorch's allocated and reserved
    figures, nvidia-smi's figure for this process, and host RSS,
  - which ops and GPU kernels ran, in a separate profiled pass,
and writes everything to one JSON file under reports/.

One "iteration" is one forward pass for resnet50, or one generate() call for
an LLM.

Run it from ~/week1-lab with the stock env active:
  python measure.py --model resnet50 --dtype fp32 --bs 8
  python measure.py --model resnet50 --dtype fp32 --bs 8 --trace trace.json
  python measure.py --model resnet50 --compile 1 --no-profiler
  python measure.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype fp16
  nsys profile -o rn50 ... python measure.py --model resnet50 --no-profiler

Three functions are yours to write: search for "TODO". Until they are
written, the script stops at the first one and says what to fill in.

Two rules keep the numbers honest:
  - Latency is never quoted from a profiled or nsys run. The timing pass runs
    without the profiler; the profiled pass only feeds the op and kernel tables.
  - When NVML cannot report this process's memory (as can happen inside
    containers), the script falls back to device memory used minus the
    baseline taken before CUDA started, and records which method it used.
"""

import argparse
import datetime
import json
import math
import os
import re
import statistics
import sys
import time

import psutil
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

try:
    import pynvml  # installed by the nvidia-ml-py package
except ImportError:
    pynvml = None

MIB = 1024 ** 2
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

# Ops counted as data movement (used in TODO 3): these exact names, plus every
# op whose name starts with "aten::index" (index, index_select, index_put_...).
DATA_MOVEMENT_OPS = (
    "aten::cat",
    "aten::copy_",
    "aten::clone",
    "aten::contiguous",
    "aten::repeat",
    "aten::slice_scatter",
)
DATA_MOVEMENT_PREFIXES = ("aten::index",)


# ---------------------------------------------------------------------------
# The three TODOs
# ---------------------------------------------------------------------------

def model_bytes(model):
    """Return (parameter_bytes, buffer_bytes) for the model.

    Add up numel() * element_size() over model.parameters(), and
    separately over model.buffers(). Right after loading, PyTorch's
    memory_allocated() should be within about 5% of the sum of the two.
    """
    param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
    return param_bytes, buffer_bytes

def time_iterations(run_once, iters):
    """Call run_once() `iters` times; return a list of latencies in milliseconds.

    GPU work is asynchronous: run_once() returns as soon as the work
    is queued, not when the GPU has finished it. For each iteration, call
    torch.cuda.synchronize() before starting the clock (time.perf_counter())
    and again before stopping it.
    Ask yourself: what would you be measuring without the second synchronize?
    """
    latency_ms = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run_once()
        torch.cuda.synchronize()
        end = time.perf_counter()
        latency_ms.append((end-start)*1000)
    return latency_ms

def data_movement_share(op_self_device_us):
    """Return the fraction (0 to 1) of GPU time spent in data-movement ops.

    op_self_device_us maps every host-side op name (such as "aten::copy_") to
    its self device time in microseconds: the time of the GPU kernels that op
    launched itself, not counting ops it called.

    Add up the values for ops named in DATA_MOVEMENT_OPS or starting
    with a prefix in DATA_MOVEMENT_PREFIXES, and divide by the sum of all the
    values. Return 0.0 if that sum is 0.
    Ask yourself: aten::clone calls aten::copy_. Why does using self time,
    rather than total time, keep that copy kernel from being counted twice?
    """
    total = sum(op_self_device_us.values())
    if total == 0:
        return 0.0
    
    movement_sum = 0
    for op_name, us in op_self_device_us.items():
        if (op_name in DATA_MOVEMENT_OPS) or any(op_name.startswith(prefix) for prefix in DATA_MOVEMENT_PREFIXES):
            movement_sum += us

    return movement_sum/total
    
# ---------------------------------------------------------------------------
# Memory readings
# ---------------------------------------------------------------------------

def mib(nbytes):
    return None if nbytes is None else round(nbytes / MIB, 1)


def rss_bytes():
    return psutil.Process().memory_info().rss


class Smi:
    """Reads GPU memory the way nvidia-smi does, through NVML."""

    def __init__(self, index=0):
        self.handle = None
        self.driver = None
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                driver = pynvml.nvmlSystemGetDriverVersion()
                self.driver = driver.decode() if isinstance(driver, bytes) else driver
            except pynvml.NVMLError:
                self.handle = None
        self.baseline = self.device_used()

    def device_used(self):
        if self.handle is None:
            return None
        return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used

    def process_used(self):
        """Return (bytes, method) for this process."""
        if self.handle is None:
            return None, "unavailable"
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
        except pynvml.NVMLError:
            procs = []
        for p in procs:
            if p.pid == os.getpid() and p.usedGpuMemory is not None:
                return p.usedGpuMemory, "per_process"
        return self.device_used() - self.baseline, "device_minus_baseline"


# ---------------------------------------------------------------------------
# Models and workloads
# ---------------------------------------------------------------------------

def load_model(name, dtype):
    """Load the model onto the GPU in eval mode. Returns (kind, model, tokenizer)."""
    if name == "resnet50":
        import torchvision
        model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        return "vision", model.to(device="cuda", dtype=dtype).eval(), None
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)
    # Load on the CPU, then cast and move: this behaves the same in every
    # transformers version.
    model = AutoModelForCausalLM.from_pretrained(name)
    return "llm", model.to(device="cuda", dtype=dtype).eval(), tokenizer


def make_workload(kind, model, tokenizer, args, dtype):
    """Return (run_timed, run_profiled, info). Each run_* does one iteration."""
    if kind == "vision":
        x = torch.randn(args.bs, 3, 224, 224, device="cuda", dtype=dtype)

        def run():
            return model(x)

        return run, run, {"input_shape": list(x.shape)}

    prompt = "Explain, step by step, how a GPU runs a neural network."
    enc = tokenizer([prompt] * args.bs, return_tensors="pt").to("cuda")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    def generate(n_tokens):
        # min_new_tokens stops the model from ending early, so every call
        # produces exactly n_tokens new tokens.
        return model.generate(**enc, max_new_tokens=n_tokens,
                              min_new_tokens=n_tokens, do_sample=False,
                              pad_token_id=pad_id)

    info = {"prompt_tokens": int(enc["input_ids"].shape[1]),
            "new_tokens_timed": args.max_new_tokens,
            "new_tokens_profiled": args.profile_tokens}
    return (lambda: generate(args.max_new_tokens),
            lambda: generate(args.profile_tokens), info)


# ---------------------------------------------------------------------------
# Profiler pass
# ---------------------------------------------------------------------------

def self_device_us(avg):
    """Self device time of a profiler row in microseconds (old and new torch)."""
    value = getattr(avg, "self_device_time_total", None)
    return avg.self_cuda_time_total if value is None else value


def profile_pass(run, n):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=True, profile_memory=True) as prof:
        for _ in range(n):
            run()
        torch.cuda.synchronize()
    return prof


def summarize_profile(prof, n, trace_path):
    """Op and kernel tables from a profiled pass of n iterations."""
    averages = prof.key_averages()
    if len(averages) > 0:
        sort_key = ("self_device_time_total"
                    if hasattr(averages[0], "self_device_time_total")
                    else "self_cuda_time_total")
        print(averages.table(sort_by=sort_key, row_limit=10))
    if trace_path:
        prof.export_chrome_trace(trace_path)
        print(f"Trace written to {trace_path}; open it at https://ui.perfetto.dev")

    # Host-side ops, with the device time of the kernels each launched itself.
    host, calls = {}, {}
    for a in averages:
        if a.device_type == DeviceType.CPU:
            host[a.key] = host.get(a.key, 0) + self_device_us(a)
            calls[a.key] = calls.get(a.key, 0) + a.count
    total_us = sum(host.values())
    aten = sorted((k for k in host if k.startswith("aten::")),
                  key=lambda k: host[k], reverse=True)[:10]
    top_ops = [{"op": k,
                "calls_per_iter": calls[k] / n,
                "self_device_ms_per_iter": round(host[k] / n / 1000, 3),
                "share": round(host[k] / total_us, 4) if total_us else 0.0}
               for k in aten]

    # Device-side events: kernels, memory copies and memsets.
    kernels = {}
    memcpy = memset = 0
    for e in prof.events():
        if e.device_type != DeviceType.CUDA or getattr(e, "is_user_annotation", False):
            continue
        if e.name.startswith("Memcpy"):
            memcpy += 1
        elif e.name.startswith("Memset"):
            memset += 1
        else:
            count, us = kernels.get(e.name, (0, 0.0))
            kernels[e.name] = (count + 1, us + e.time_range.elapsed_us())
    kernel_us = sum(us for _, us in kernels.values())
    ranked = sorted(kernels.items(), key=lambda kv: kv[1][1], reverse=True)[:10]
    top_kernels = [{"kernel": name,
                    "launches_per_iter": count / n,
                    "ms_per_iter": round(us / n / 1000, 3),
                    "share": round(us / kernel_us, 4) if kernel_us else 0.0}
                   for name, (count, us) in ranked]

    return {
        "profiled_iters": n,
        "self_device_ms_per_iter": round(total_us / n / 1000, 3),
        "kernel_ms_per_iter": round(kernel_us / n / 1000, 3),
        "top_aten_ops": top_ops,
        "top_gpu_kernels": top_kernels,
        "distinct_kernels": len(kernels),
        "memcpy_events_per_iter": memcpy / n,
        "memset_events_per_iter": memset / n,
        "data_movement_share": round(data_movement_share(host), 4),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def percentile(values, q):
    """Nearest-rank percentile, q in (0, 100]."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def default_out_path(args):
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    backend = "compile" if args.compile else "eager"
    suffix = "_noprof" if args.no_profiler else ""
    return os.path.join("reports", f"{slug}_{args.dtype}_bs{args.bs}_{backend}{suffix}.json")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="resnet50, or a Hugging Face model id")
    p.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    p.add_argument("--bs", type=int, help="batch size (default: 8 for resnet50, 1 for LLMs)")
    p.add_argument("--compile", type=int, choices=(0, 1), default=0,
                   help="1 wraps the model in torch.compile (resnet50 only this week)")
    p.add_argument("--warmup", type=int, help="warm-up iterations (default: 10 resnet50, 1 LLM)")
    p.add_argument("--iters", type=int, help="timed iterations (default: 50 resnet50, 5 LLM)")
    p.add_argument("--profile-iters", type=int,
                   help="profiled iterations (default: 5 resnet50, 1 LLM)")
    p.add_argument("--max-new-tokens", type=int, default=128,
                   help="LLMs: tokens generated per timed iteration")
    p.add_argument("--profile-tokens", type=int, default=8,
                   help="LLMs: tokens generated in the profiled window")
    p.add_argument("--no-profiler", action="store_true",
                   help="skip the profiled pass (use this under nsys)")
    p.add_argument("--trace", help="also export a Chrome trace to this path")
    p.add_argument("--out", help="JSON path (default: reports/<model>_<dtype>_bs<N>_<backend>.json)")
    return p.parse_args()


def print_summary(r, out):
    m, lat, p = r["memory"], r["latency"], r["profile"]
    print()
    print(f"{r['model']}  {r['dtype']}  batch {r['batch_size']}  {r['backend']}  on {r['gpu_name']}")
    line = f"  latency: median {lat['median_ms']} ms, p90 {lat['p90_ms']} ms over {lat['iters']} iters"
    if "tokens_per_s" in lat:
        line += f", {lat['tokens_per_s']} tokens/s"
    print(line)
    print(f"  weights: {m['parameter_mib']} MiB parameters + {m['buffer_mib']} MiB buffers; "
          f"allocated after load: {m['allocated_after_load_mib']} MiB")
    print(f"  peak allocated {m['peak_allocated_mib']} MiB, peak reserved {m['peak_reserved_mib']} MiB, "
          f"nvidia-smi {m['nvidia_smi_used_mib']} MiB ({m['nvidia_smi_method']})")
    if p:
        print(f"  {p['distinct_kernels']} distinct kernels, "
              f"{p['memcpy_events_per_iter']} memcpy events per iter, "
              f"data-movement share {p['data_movement_share']:.1%}")
        print("  top GPU kernels (ms per iter):")
        for k in p["top_gpu_kernels"]:
            print(f"    {k['ms_per_iter']:>9.3f}  {k['kernel'][:100]}")
    for name, value in r["checks"].items():
        print(f"  check {name}: {value}")
    print(f"Report written to {out}")


def main():
    args = parse_args()
    is_vision = args.model == "resnet50"
    defaults = (dict(bs=8, warmup=10, iters=50, profile_iters=5) if is_vision
                else dict(bs=1, warmup=1, iters=5, profile_iters=1))
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.compile and not is_vision:
        sys.exit("--compile 1 is for resnet50 only this week.")
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available. Is the stock env active, and does nvidia-smi work?")
    dtype = DTYPES[args.dtype]
    torch.manual_seed(0)

    # 1. Baselines before CUDA starts, then start CUDA.
    smi = Smi()
    mem = {"nvidia_smi_device_baseline_mib": mib(smi.baseline),
           "rss_before_mib": mib(rss_bytes())}
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    mem["nvidia_smi_after_cuda_init_mib"] = mib(smi.process_used()[0])

    # 2. Load the model and compare allocated memory with its weights.
    kind, model, tokenizer = load_model(args.model, dtype)
    torch.cuda.synchronize()
    param_bytes, buffer_bytes = model_bytes(model)  # TODO 1
    allocated_after_load = torch.cuda.memory_allocated()
    mem.update(parameter_mib=mib(param_bytes), buffer_mib=mib(buffer_bytes),
               allocated_after_load_mib=mib(allocated_after_load))

    # 3. Optional torch.compile. Compilation happens on the first warm-up call.
    if args.compile:
        model = torch.compile(model)
    run_timed, run_profiled, info = make_workload(kind, model, tokenizer, args, dtype)

    prof_summary = None
    with torch.inference_mode():
        # 4. Warm up, then reset the peak counters.
        for _ in range(args.warmup):
            run_timed()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # 5. Timing pass, without the profiler.
        torch.cuda.nvtx.range_push("timed")
        latencies = time_iterations(run_timed, args.iters)  # TODO 2
        torch.cuda.nvtx.range_pop()
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_res = torch.cuda.max_memory_reserved()
        smi_used, smi_method = smi.process_used()
        free, total = torch.cuda.mem_get_info()
        mem.update(peak_allocated_mib=mib(peak_alloc), peak_reserved_mib=mib(peak_res),
                   nvidia_smi_used_mib=mib(smi_used), nvidia_smi_method=smi_method,
                   mem_get_info_free_mib=mib(free), mem_get_info_total_mib=mib(total),
                   rss_after_mib=mib(rss_bytes()))

        # 6. Profiled pass, for the op and kernel tables only.
        if not args.no_profiler:
            prof = profile_pass(run_profiled, args.profile_iters)
            prof_summary = summarize_profile(prof, args.profile_iters, args.trace)

    median_ms = statistics.median(latencies)
    latency = {"iters": len(latencies),
               "median_ms": round(median_ms, 3),
               "p90_ms": round(percentile(latencies, 90), 3)}
    if kind == "llm":
        latency["tokens_per_s"] = round(args.bs * args.max_new_tokens / (median_ms / 1000), 1)

    # The three checks to make, and explain, on every run.
    checks = {}
    weights = param_bytes + buffer_bytes
    if weights:
        pct = 100 * (allocated_after_load - weights) / weights
        checks["allocated_after_load_vs_weights_pct"] = round(pct, 2)
        checks["allocated_after_load_within_5pct"] = abs(pct) <= 5
    checks["peak_allocated_le_peak_reserved"] = peak_alloc <= peak_res
    if smi_used is not None:
        checks["peak_reserved_lt_nvidia_smi"] = peak_res < smi_used
        checks["nvidia_smi_minus_peak_reserved_mib"] = mib(smi_used - peak_res)

    # 7. One JSON per run.
    report = {
        "model": args.model,
        "kind": kind,
        "dtype": args.dtype,
        "batch_size": args.bs,
        "backend": "torch.compile" if args.compile else "eager",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "driver_version": smi.driver,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "settings": {"warmup": args.warmup, "iters": args.iters,
                     "profile_iters": None if args.no_profiler else args.profile_iters,
                     **info},
        "latency": latency,
        "memory": mem,
        "profile": prof_summary,
        "checks": checks,
    }
    out = args.out or default_out_path(args)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print_summary(report, out)


if __name__ == "__main__":
    main()
