---
description: Install native vLLM on a DGX Spark over SSH (full automated setup)
---

You are installing vLLM **natively** (bare-metal, no Docker) on an NVIDIA DGX Spark system. The user will provide SSH access details and you will execute the entire installation remotely.

## Before Starting

Ask the user for:
1. **SSH target** — hostname or IP of their DGX Spark (e.g., `ssh user@192.168.1.100`)
2. **Sudo password** — needed for apt package installation
3. **HuggingFace token** (optional) — only needed if model weights aren't already cached

Verify SSH connectivity before proceeding. Confirm `nvidia-smi` works and the system is aarch64.

## Installation Phases

Execute each phase sequentially over SSH. After each phase, verify it succeeded before continuing. If a phase fails, diagnose and fix before moving on.

### Phase 1: Install CUDA 13.2 Toolkit

```bash
sudo apt update
sudo apt install -y cuda-toolkit-13-2
```

Verify: `ls /usr/local/cuda-13.2/bin/nvcc`

### Phase 2: Install CUDA Forward Compatibility (CRITICAL)

This is the most important step. The DGX Spark driver (580.x) only supports CUDA 13.0 PTX natively. The prebuilt vLLM wheels need CUDA 13.2 PTX support. The `cuda-compat-13-2` package provides forward-compatibility libraries (the same mechanism Docker's NVIDIA container toolkit uses).

```bash
sudo apt install -y cuda-compat-13-2
```

Verify: `ls /usr/local/cuda-13.2/compat/libcuda.so*`

Without this, you will get: `CUDA error: the provided PTX was compiled with an unsupported toolchain`

### Phase 3: Install System Libraries

```bash
sudo apt install -y python3-dev libcudnn9-cuda-13 libnccl2 libnccl-dev
```

Verify: `dpkg -l | grep -E 'python3-dev|libcudnn9|libnccl' | awk '{print $2, $3}'`

### Phase 4: Create Python Virtual Environment

```bash
python3 -m venv ~/vllm-native
source ~/vllm-native/bin/activate
pip install --upgrade pip
pip install uv
```

Verify: `~/vllm-native/bin/python3 --version`

### Phase 5: Install PyTorch (nightly, cu130)

The cu130 index is the only PyTorch nightly index with aarch64 wheels. PyTorch loads CUDA at runtime from the system path, so cu130 wheels work fine with the cu132 toolkit.

```bash
source ~/vllm-native/bin/activate
uv pip install torch torchvision torchaudio triton \
  --index-url https://download.pytorch.org/whl/nightly/cu130
```

Verify: `python3 -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"`

### Phase 6: Install Additional Dependencies

Use the `requirements.txt` from this repo's root:

```bash
source ~/vllm-native/bin/activate
uv pip install -r requirements.txt
```

### Phase 7: Download and Install Prebuilt Wheels

Use the `service/download-wheels.sh` script from this repo. It tries eugr's nightly builds first, and automatically falls back to our mirrored release if eugr's repo is unavailable.

```bash
# Copy the script to the Spark and run it
bash service/download-wheels.sh

# Install the downloaded wheels
source ~/vllm-native/bin/activate
uv pip install ~/vllm-native/wheels/*.whl
```

The script uses the GitHub API to find the current wheel filenames. If eugr's repo is unreachable, it falls back to the mirrored wheels in this project's GitHub releases.

Verify:
```bash
python3 -c "import vllm; print('vLLM:', vllm.__version__)"
python3 -c "import flashinfer; print('FlashInfer:', flashinfer.__version__)"
```

### Phase 8: Copy Reasoning Parser Plugin

The Nemotron-3-Super model uses a custom reasoning parser. Check if it exists in the HuggingFace cache or model directory:

```bash
find ~/.cache/huggingface/ -name "super_v3_reasoning_parser.py" 2>/dev/null
```

If found, copy it to the venv:
```bash
cp <found_path>/super_v3_reasoning_parser.py ~/vllm-native/
```

If NOT found, it may need to be downloaded or created. Ask the user for guidance.

### Phase 9: Fix HuggingFace Cache Permissions (if coming from Docker)

If the user previously ran vLLM in Docker, the HF cache may be owned by root:

```bash
ls -la ~/.cache/huggingface/hub/ | head -5
```

If files are root-owned:
```bash
sudo chown -R $USER:$USER ~/.cache/huggingface/
```

Also clear stale lookup caches:
```bash
find ~/.cache/huggingface/ -type d -name ".no_exist" -exec rm -rf {} + 2>/dev/null
```

### Phase 10: Stop Docker-based Services (if running)

```bash
# Stop services
systemctl --user stop vllm-server.service 2>/dev/null
systemctl --user stop nemoclaw-gateway.service 2>/dev/null
systemctl --user stop nemoclaw-telegram.service 2>/dev/null

# Disable from boot
systemctl --user disable vllm-server.service 2>/dev/null
systemctl --user disable nemoclaw-gateway.service 2>/dev/null
systemctl --user disable nemoclaw-telegram.service 2>/dev/null
```

Verify GPU memory is free: `nvidia-smi` or `pgrep -af vllm`

### Phase 11: Test vLLM Manually

Run vLLM once manually to confirm it works before deploying as a service:

```bash
source ~/vllm-native/bin/activate
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64
export VLLM_NVFP4_GEMM_BACKEND=marlin
export VLLM_TEST_FORCE_FP8_MARLIN=1
export VLLM_MARLIN_USE_ATOMIC_ADD=1
export TORCH_CUDA_ARCH_LIST="12.1a"
export TRITON_PTXAS_PATH=/usr/local/cuda-13.2/bin/ptxas

vllm serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --served-model-name nvidia/nemotron-3-super-120b-a12b \
  --port 8000 --host 0.0.0.0 \
  --dtype auto --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.7 \
  --max-model-len 131072 \
  --max-num-seqs 10 \
  --enforce-eager \
  --enable-chunked-prefill \
  --load-format auto \
  --enable-prefix-caching \
  --trust-remote-code \
  --reasoning-parser-plugin ~/vllm-native/super_v3_reasoning_parser.py \
  --reasoning-parser super_v3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

The model takes ~7-8 minutes to load. Watch for:
- `CUDA error: the provided PTX was compiled with an unsupported toolchain` — means LD_LIBRARY_PATH is wrong or cuda-compat-13-2 not installed
- `PermissionError` on HF cache — run the chown fix from Phase 9
- `Uvicorn running on http://0.0.0.0:8000` — SUCCESS

Test with a quick inference:
```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "nvidia/nemotron-3-super-120b-a12b", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 128}' \
  | python3 -m json.tool
```

### Phase 12: Deploy Systemd Service

Copy the `service/vllm-native.service` template from this repo and customize the username:

```bash
mkdir -p ~/.config/systemd/user/

# The service file is in this repo at service/vllm-native.service
# Replace <your-username> with the actual username
sed "s/<your-username>/$USER/g" service/vllm-native.service > ~/.config/systemd/user/vllm-native.service
```

Enable and start:
```bash
systemctl --user daemon-reload
systemctl --user enable --now vllm-native.service
```

Verify:
```bash
systemctl --user status vllm-native.service
# Wait ~8 min for model load, then:
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

### Phase 13: Enable Linger (persist after logout)

So the service runs even when the user isn't logged in:

```bash
sudo loginctl enable-linger $USER
```

## Environment Variables Reference

These are CRITICAL and must be set in the systemd service or shell:

| Variable | Value | Why |
|----------|-------|-----|
| `LD_LIBRARY_PATH` | `/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64` | CUDA 13.2 forward compatibility on driver 580 |
| `VLLM_NVFP4_GEMM_BACKEND` | `marlin` | FLASHINFER_CUTLASS has kernel bug on sm_121a |
| `VLLM_TEST_FORCE_FP8_MARLIN` | `1` | Force Marlin for FP8 ops |
| `VLLM_MARLIN_USE_ATOMIC_ADD` | `1` | Required for Marlin on GB10 |
| `TORCH_CUDA_ARCH_LIST` | `12.1a` | GB10 compute capability |
| `TRITON_PTXAS_PATH` | `/usr/local/cuda-13.2/bin/ptxas` | Triton JIT compilation |

## Troubleshooting

If you hit `CUDA error: the provided PTX was compiled with an unsupported toolchain`:
1. Confirm `cuda-compat-13-2` is installed: `dpkg -l | grep cuda-compat`
2. Confirm compat libs exist: `ls /usr/local/cuda-13.2/compat/`
3. Confirm `LD_LIBRARY_PATH` includes `/usr/local/cuda-13.2/compat` FIRST

If you hit `PermissionError` on HuggingFace cache:
1. Check ownership: `ls -la ~/.cache/huggingface/hub/`
2. Fix: `sudo chown -R $USER:$USER ~/.cache/huggingface/`

If the model doesn't download (no HF token):
1. Set token: `huggingface-cli login`
2. Or set env: `export HF_TOKEN=your_token`

## Success Criteria

The installation is complete when:
1. `systemctl --user status vllm-native.service` shows `active (running)`
2. `curl http://localhost:8000/v1/models` returns the model name
3. A test inference returns a valid response
4. The service survives a reboot (linger enabled)
