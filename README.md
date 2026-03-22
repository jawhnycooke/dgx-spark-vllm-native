# vLLM Native on DGX Spark

Run vLLM **bare-metal** (no Docker) on NVIDIA DGX Spark systems — single-node and dual-node configurations.

> **DISCLAIMER**: This project is NOT affiliated with, endorsed by, or officially supported by NVIDIA, vLLM, or any other organization. This is a community-driven effort. Use at your own risk.

## Why Native?

The DGX Spark ships with Docker-based vLLM workflows, but running natively offers:

- **Lower overhead** — no container layer between vLLM and the GPU
- **Simpler debugging** — standard Python environment, no `docker exec`
- **Easier upgrades** — `pip install` instead of rebuilding Docker images
- **Better memory control** — direct access to the GB10's 128GB unified memory
- **Cleaner services** — systemd manages vLLM directly, no Docker daemon dependency

## Hardware

| Spec | Value |
|------|-------|
| GPU | NVIDIA GB10 (Grace Blackwell SoC, sm_121a) |
| Memory | 128 GB unified CPU/GPU |
| Architecture | aarch64 (ARM64) |
| CUDA | 13.0+ |
| OS | Ubuntu 24.04 |

## Quick Start

See the full [Installation Tutorial](docs/tutorials/native-vllm-install.md) for two walkthrough options — manual or automated with Claude Code.

All commands run **on the DGX Spark** (SSH in first):

1. **Install CUDA 13.2 toolkit** and `cuda-compat-13-2` (forward compatibility)
2. **Install system libraries** — `python3-dev`, `libcudnn9-cuda-13`, `libnccl2`
3. **Create Python venv** at `~/vllm-native/`
4. **Install PyTorch** (nightly, cu130 index — only index with aarch64 wheels)
5. **Install prebuilt wheels** from [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker/releases) (vLLM + FlashInfer for cu132/aarch64)
6. **Deploy the systemd service** — copy `service/vllm-native.service` to `~/.config/systemd/user/`

## What Gets Installed

- Python virtual environment at `~/vllm-native/`
- PyTorch (nightly, cu130, aarch64)
- vLLM + FlashInfer (prebuilt aarch64 wheels from [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker/releases))
- Systemd user service for boot-persistent serving

## Performance

Benchmarked with Nemotron-3-Super-120B-A12B-NVFP4:

| Metric | Docker | Native |
|--------|--------|--------|
| Generation throughput | ~15.5 tok/s | 15.2–15.6 tok/s |
| TTFT | 212–474 ms | 309–485 ms |

Native runs at full parity with Docker — the container layer has no measurable impact on GPU inference.

## Supported Models

Tested on single-node DGX Spark:

| Model | Status |
|-------|--------|
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | Primary target |

More models will be tested as the project matures.

## Dual-Node Clustering

Support for 2x DGX Spark with RDMA (RoCE v2) and Ray is planned. See [docs/dual-node-clustering.md](docs/dual-node-clustering.md) for notes.

## Key Files

| File | Purpose |
|------|---------|
| [docs/tutorials/native-vllm-install.md](docs/tutorials/native-vllm-install.md) | Step-by-step install tutorial (manual + Claude Code paths) |
| [docs/setup-notes.md](docs/setup-notes.md) | Hardware details, known issues, performance data |
| [docs/dual-node-clustering.md](docs/dual-node-clustering.md) | Notes for 2x DGX Spark with Ray |
| [service/vllm-native.service](service/vllm-native.service) | Systemd service template (edit paths for your username) |
| [service/download-wheels.sh](service/download-wheels.sh) | Downloads latest vLLM + FlashInfer prebuilt wheels from eugr |
| [benchmark/benchmark.py](benchmark/benchmark.py) | Remote benchmark script (run from another machine) |
| [requirements.txt](requirements.txt) | Python dependencies (excluding PyTorch and wheels) |

### Claude Code Users

If you have [Claude Code](https://docs.anthropic.com/en/docs/claude-code) installed, these slash commands automate everything over SSH:

| Command | What it does |
|---------|-------------|
| `/project:install` | Full native vLLM installation on a single DGX Spark |
| `/project:service start\|stop\|status\|restart` | Manage the vLLM service and check health |
| `/project:cluster` | Set up dual-node TP=2 cluster with Ray over RoCE (RDMA) |

## Critical Discovery: CUDA Forward Compatibility

The biggest hurdle running native vLLM is that eugr's wheels are compiled for CUDA 13.2, but the DGX Spark driver (580.x) only natively supports CUDA 13.0 PTX. The fix:

```bash
sudo apt install -y cuda-compat-13-2
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64
```

This installs the same forward-compatibility libraries that Docker's NVIDIA container toolkit provides automatically. Without it, you'll get `CUDA error: the provided PTX was compiled with an unsupported toolchain`.

## Project Status

**Working** — single-node native vLLM is running and benchmarked.

## Acknowledgments

- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) — prebuilt aarch64 wheels and the Dockerfile that mapped out the dependency chain
- [mark-ramsey-ri/vllm-dgx-spark](https://github.com/mark-ramsey-ri/vllm-dgx-spark) — Ray clustering scripts and multi-node architecture reference
- [vLLM](https://github.com/vllm-project/vllm) — the inference engine
- The DGX Spark community for testing and sharing findings

## License

MIT
