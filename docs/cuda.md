# CUDA inference

[Documentation](README.md)

## Device selection

Use `--gpu-devices auto` for all supported cards, or `--gpu-devices 0,1` for an
ordered set. `--gpu-split auto|layer|tensor|expert` selects the execution strategy.
The planner checks every GPU separately. Layer mode places contiguous ranges and
their caches; tensor mode distributes matrix rows, and expert mode distributes
complete routed experts. In tensor/expert modes, attention and caches remain
on the primary GPU. `--gpu-memory-mib-per-device 8192,16384` supplies
individual ceilings; `--gpu-layer-split 12,16` fixes layer counts in layer mode.
Omitted options preserve saved values; `--gpu-layer-split auto` restores
automatic placement. `--gpu-device N` selects one GPU and clears
saved multi-device limits/splits. `--gpu-transfer host` forces host staging;
the default `auto` uses peer access when available.

See [multi-GPU implementation and validation status](multi-gpu.md) and
[build/runtime requirements](getting-started.md#requirements).

## Mixed CPU/GPU placement

`--gpu-layers auto` or `--gpu-layers N` enables a CPU prefix and GPU suffix on
one NVIDIA device. This allows models whose complete weights exceed VRAM to use
RAM for CPU-layer weights. The default `--gpu-layers all` keeps every layer on
GPU. See [Mixed CPU/GPU inference](cpu-gpu.md) for placement, examples and limits.

## Weight storage and KV offload

With `gpu_weight_type="auto"`, CUDA prefers FP16 when it fits, then considers
native quantized storage to avoid or reduce offload. `native` retains GGUF
Q4_K/Q5_K/Q6_K/Q8_0 matrix blocks on the GPU, using fused GEMV for small batches
and temporary FP16 panels for FP32-accumulating prefill GEMM. `q8` preserves
Q8_0 only; other tensor types use the FP16 fallback. The planner accounts for
the largest temporary matrix. The GGUF file on disk is unchanged. Total VRAM
also includes KV, recurrent checkpoints, temporary buffers and driver headroom.

Startup checks actual tensor sizes against budgets before uploading weights.
The model menu uses approximate catalog sizes. `--ram-offload` places whole full-attention KV layers
in RAM; compute remains on the GPU, and each key block is staged on demand.
Q8 KV uses 32-element blocks with an FP16 scale and signed bytes (34 bytes per
block). It is lossy and can change generated tokens relative to F16/F32.

See [configuration](configuration.md#long-context-and-rope) for memory limits,
KV formats and `--memory-plan` dry runs.

## Concurrent slots

Slots share one copy of model weights, but each has its own sequence history
and KV cache. Two slots are useful for an agent's main dialogue and title or
background requests. More slots allow more concurrent requests and retain more
prefixes, but increase cache memory; they do not multiply single-request speed.

CUDA requires no C++ source compiler or NVRTC at runtime: the NVIDIA driver JITs
the embedded PTX. CPU/GPU selection applies at startup; prefix caches remain in
their assigned CPU/GPU memory and are discarded when the process exits.
