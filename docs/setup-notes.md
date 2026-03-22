# DGX Spark Setup Notes

## Hardware
- **GPU**: NVIDIA GB10 (Blackwell SoC, sm_121a)
- **Memory**: 128 GB unified CPU/GPU
- **CUDA**: 13.2 toolkit (upgraded from 13.0), driver 580.126.09
- **CUDA Compat**: cuda-compat-13-2 installed (forward compatibility for cu132 wheels)
- **Arch**: aarch64 (ARM64)
- **OS**: Ubuntu 24.04, kernel 6.17.0-1008-nvidia

## SSH Access
- SSH into your DGX Spark (key-based auth recommended)

## Current Active Service — Native vLLM

### vllm-native.service (ACTIVE)
- **Runs natively** — no Docker container
- Venv: `~/vllm-native/`
- vLLM 0.18.1rc1.dev20 (eugr prebuilt wheel, cu132/aarch64)
- FlashInfer 0.6.6 (eugr prebuilt wheels)
- PyTorch 2.12.0.dev20260322+cu130 (nightly)
- Model: `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`
- Served as: `nvidia/nemotron-3-super-120b-a12b`
- Port: 8000
- Service file: `~/.config/systemd/user/vllm-native.service`
- **Critical env vars**:
  - `LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64`
  - `VLLM_NVFP4_GEMM_BACKEND=marlin`
  - `VLLM_TEST_FORCE_FP8_MARLIN=1`
  - `VLLM_MARLIN_USE_ATOMIC_ADD=1`
  - `TORCH_CUDA_ARCH_LIST=12.1a`
  - `TRITON_PTXAS_PATH=/usr/local/cuda-13.2/bin/ptxas`
- Key flags: `--gpu-memory-utilization 0.7`, `--kv-cache-dtype fp8`, `--max-model-len 131072`, `--enforce-eager`, `--enable-chunked-prefill`, `--enable-prefix-caching`
- Reasoning parser: `~/vllm-native/super_v3_reasoning_parser.py`

## Disabled Services (Docker-based, available for rollback)

### vllm-server.service (DISABLED)
- Docker container `vllm-nemotron:local`
- vLLM 0.16.1rc1 (older version)
- To re-enable: `systemctl --user enable --now vllm-server.service`

### nemoclaw-gateway.service (DISABLED)
- OpenShell gateway container on port 8080
- To re-enable: `systemctl --user enable --now nemoclaw-gateway.service`

### nemoclaw-telegram.service (DISABLED)
- Telegram bridge (requires nemoclaw-gateway)
- To re-enable: `systemctl --user enable --now nemoclaw-telegram.service`

## System Libraries Installed
- python3-dev (3.12.3)
- libcudnn9-cuda-13 (9.20.0.48)
- libnccl2 + libnccl-dev (2.29.7-1+cuda13.2)
- cuda-toolkit-13-2 (13.2.0-1)
- cuda-compat-13-2 (595.45.04) — CRITICAL for cu132 wheels on driver 580

## pip nvidia packages (upgraded to 13.2)
- nvidia-cuda-nvrtc==13.2.51
- nvidia-cuda-runtime==13.2.51
- nvidia-nvjitlink==13.2.51

## Key Findings — Native Install

### The CUDA Compat Fix (CRITICAL)
- eugr's prebuilt wheels are compiled for cu132
- Driver 580.126.09 only supports CUDA 13.0 PTX natively
- `cuda-compat-13-2` provides forward compatibility libraries
- `LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat` must be set
- Without this: `CUDA error: the provided PTX was compiled with an unsupported toolchain`
- This is the same mechanism Docker's NVIDIA container toolkit uses

### HuggingFace Cache Permissions
- Docker runs as root → model cache owned by root
- Fix: `sudo chown -R $USER:$USER ~/.cache/huggingface/`
- Only needed once after transitioning from Docker

### Prebuilt Wheels Source
- eugr/spark-vllm-docker GitHub Releases (updated nightly)
- vLLM: `prebuilt-vllm-current` tag
- FlashInfer: `prebuilt-flashinfer-current` tag (3 wheels)
- URL: https://github.com/eugr/spark-vllm-docker/releases

## Key Files on Spark
- `~/vllm-native/` - Native vLLM virtual environment
- `~/vllm-native/wheels/` - Downloaded prebuilt wheels
- `~/vllm-native/super_v3_reasoning_parser.py` - Reasoning parser plugin
- `~/vllm-native/serve.log` - vLLM output log (when run manually)
- `~/.config/systemd/user/vllm-native.service` - Native systemd service
- `~/.config/systemd/user/vllm-server.service` - Old Docker systemd service (disabled)
- `~/nemotron-super-vllm-guide.md` - Original Docker deployment guide
- `~/.cache/huggingface/` - Model weights cache (76 GB)

## Performance Baseline (Docker)
- Throughput: ~15.5 tok/s
- TTFT: 212-474 ms
- Cold load: ~7.5 min
- Model footprint: 69.5 GiB GPU memory

## Performance — Native vLLM (benchmarked 2026-03-22)
Benchmark run from Mac (remote, not on Spark) using OpenAI SDK streaming.

| Prompt | TTFT (ms) | Gen (tok/s) | Completion Tokens | Time (s) |
|--------|-----------|-------------|-------------------|----------|
| short_math | 1440* | 1.9* | 4 | 3.5 |
| medium_explain | 339 | 11.0 | 359 | 33.1 |
| long_generate | 359 | 15.5 | 1024 | 66.2 |
| reasoning_logic | 485 | 15.6 | 512 | 33.3 |
| code_generation | 309 | 15.2 | 686 | 45.4 |

*short_math is an outlier — only 4 tokens generated, so streaming overhead dominates.

**Summary**: Median 15.2 tok/s, max 15.6 tok/s — essentially identical to Docker baseline (~15.5 tok/s). TTFT range 309-485 ms matches Docker's 212-474 ms. Native install provides parity with no measurable overhead difference.

## Known Issues
1. FLASHINFER_CUTLASS NVFP4 MoE GEMM has kernel bug on sm_121a → must use Marlin backend
2. `--gpu-memory-utilization 0.7` needs ~85 GB free GPU memory at startup
3. Model takes ~7 min to load (17 safetensors shards, ~27s each)
4. TP=2 not supported on single SoC (future: dual-node with Ray)
5. Streaming responses use `delta.reasoning` not `delta.reasoning_content`
6. cu132 wheels require `cuda-compat-13-2` + `LD_LIBRARY_PATH` on driver 580
