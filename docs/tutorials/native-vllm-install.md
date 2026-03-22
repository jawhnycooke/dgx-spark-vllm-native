# Tutorial: Installing Native vLLM on DGX Spark

## What You'll Learn

By the end of this tutorial, you will have vLLM running **natively** (without Docker) on your NVIDIA DGX Spark, serving the Nemotron-3-Super-120B model through an OpenAI-compatible API. You'll choose one of two paths — a fully manual install, or an automated install using Claude Code.

## Learning Outcomes

- [ ] Understand why native vLLM needs CUDA forward compatibility on DGX Spark
- [ ] Have a working vLLM inference server at `http://localhost:8000`
- [ ] Have a systemd service that auto-starts vLLM on boot
- [ ] Be able to query the model using the OpenAI API format

## Prerequisites

### Required Hardware
- An NVIDIA DGX Spark (GB10 SoC, 128 GB unified memory, aarch64)
- Network access to the internet (for downloading packages and model weights)

### Required Knowledge
- Basic comfort with a Linux terminal (running commands, editing files)
- Familiarity with SSH

### Required Setup
- [ ] SSH access to your DGX Spark (key-based auth recommended)
- [ ] Sudo privileges on the DGX Spark
- [ ] ~80 GB free disk for model weights (if not already cached)

### Time Required
- **Manual path**: ~45 minutes hands-on + ~8 minutes model loading
- **Claude Code path**: ~20 minutes (mostly waiting for installs and model loading)

## Choose Your Path

This tutorial offers two ways to install. Pick the one that fits your workflow.

```mermaid
flowchart TD
    Start([Start Here]) --> Choice{How do you want to install?}
    Choice -->|I want full control| Manual[Path A: Manual Install]
    Choice -->|Automate it for me| Claude[Path B: Claude Code]
    Manual --> P1A[Part 1: System Packages]
    Claude --> P1B[Part 1: Clone & Run Command]
    P1A --> P2A[Part 2: Python Environment]
    P1B --> P2B[Part 2: Provide SSH Details]
    P2A --> P3A[Part 3: vLLM & Wheels]
    P2B --> P3B[Part 3: Watch It Work]
    P3A --> P4A[Part 4: Systemd Service]
    P3B --> Verify
    P4A --> Verify[Verify: Test Inference]
    Verify --> Done([vLLM Running Natively])

    style Start fill:#4CAF50,color:#fff
    style Done fill:#4CAF50,color:#fff
    style Choice fill:#FF9800,color:#fff
    style Manual fill:#2196F3,color:#fff
    style Claude fill:#9C27B0,color:#fff
```

---

# Path A: Manual Install

This path gives you full visibility into every step. You'll SSH into your Spark and run each command yourself.

## Part 1: System Packages (~10 min)

### Step 1.1: SSH into your DGX Spark

Open a terminal on your local machine and connect:

```bash
ssh your-username@your-spark-ip
```

You should see a shell prompt on the Spark. Verify you're on the right machine:

```bash
uname -m && nvidia-smi --query-gpu=name --format=csv,noheader
```

You should see:
```
aarch64
NVIDIA Graphics Device
```

> **Note**: `nvidia-smi` on the GB10 shows limited info — "NVIDIA Graphics Device" is normal.

### Step 1.2: Install CUDA 13.2 Toolkit

The DGX Spark ships with CUDA 13.0, but we need the 13.2 toolkit to match the prebuilt vLLM wheels.

```bash
sudo apt update
sudo apt install -y cuda-toolkit-13-2
```

Verify it installed:

```bash
ls /usr/local/cuda-13.2/bin/nvcc
```

You should see the path echoed back. If you get "No such file or directory", the install failed — re-run the `apt install` command and check for errors.

### Step 1.3: Install CUDA Forward Compatibility (CRITICAL)

This is the single most important step in the entire install. The DGX Spark's driver (580.x) only supports CUDA 13.0 PTX natively. The prebuilt vLLM wheels are compiled for CUDA 13.2. Without this package, vLLM will crash with a cryptic CUDA error.

```bash
sudo apt install -y cuda-compat-13-2
```

Verify the compatibility libraries exist:

```bash
ls /usr/local/cuda-13.2/compat/libcuda.so*
```

You should see several `.so` files listed.

```mermaid
flowchart LR
    subgraph Without cuda-compat
        A[vLLM wheels<br/>compiled for cu132] --> B[Driver 580<br/>supports cu130 only]
        B --> C[CUDA Error:<br/>unsupported toolchain]
    end

    subgraph With cuda-compat
        D[vLLM wheels<br/>compiled for cu132] --> E[cuda-compat-13-2<br/>forward compat libs]
        E --> F[Driver 580<br/>uses compat libs]
        F --> G[Works!]
    end

    style C fill:#f44336,color:#fff
    style G fill:#4CAF50,color:#fff
```

### Step 1.4: Install System Libraries

vLLM and FlashInfer need these C libraries at runtime — the same ones that Docker images bundle internally.

```bash
sudo apt install -y python3-dev libcudnn9-cuda-13 libnccl2 libnccl-dev
```

Verify all four installed:

```bash
dpkg -l | grep -E 'python3-dev|libcudnn9|libnccl' | awk '{print $2, $3}'
```

You should see four packages listed with version numbers.

### Checkpoint: System Packages Complete

Let's confirm everything from Part 1 is in place:

```bash
echo "=== CUDA 13.2 ===" && ls /usr/local/cuda-13.2/bin/nvcc \
  && echo "=== CUDA Compat ===" && ls /usr/local/cuda-13.2/compat/libcuda.so* \
  && echo "=== System Libs ===" && dpkg -l | grep -E 'python3-dev|libcudnn9|libnccl' | awk '{print $2}' \
  && echo "=== ALL GOOD ==="
```

If you see "ALL GOOD" at the end, proceed to Part 2.

## Part 2: Python Environment (~10 min)

### Step 2.1: Create the Virtual Environment

We'll create a dedicated Python venv at `~/vllm-native/`. This keeps vLLM's dependencies isolated from the system Python.

```bash
python3 -m venv ~/vllm-native
source ~/vllm-native/bin/activate
pip install --upgrade pip
pip install uv
```

Verify:

```bash
which python3
```

You should see `/home/your-username/vllm-native/bin/python3`.

### Step 2.2: Install PyTorch

PyTorch nightly is required. The `cu130` index is the only one with aarch64 wheels — this is fine because PyTorch loads CUDA at runtime from the system path.

```bash
uv pip install torch torchvision torchaudio triton \
  --index-url https://download.pytorch.org/whl/nightly/cu130
```

This downloads ~2 GB. When it finishes, verify:

```bash
python3 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

You should see:
```
PyTorch: 2.x.x.dev... +cu130
CUDA available: True
```

### Step 2.3: Install Additional Dependencies

If you've cloned this repo, use the included requirements file:

```bash
uv pip install -r requirements.txt
```

If you haven't cloned the repo, install them directly:

```bash
uv pip install "apache-tvm-ffi<0.2" filelock pynvml requests tqdm "ray[default]" fastsafetensors
```

### Step 2.4: Download and Install Prebuilt Wheels

These are the aarch64-specific vLLM and FlashInfer wheels, prebuilt nightly by the community for DGX Spark.

If you have the repo cloned:

```bash
bash service/download-wheels.sh
```

If not, download manually:

```bash
mkdir -p ~/vllm-native/wheels && cd ~/vllm-native/wheels

# FlashInfer (3 wheels)
curl -fLO "https://github.com/eugr/spark-vllm-docker/releases/download/prebuilt-flashinfer-current/flashinfer_python-0.6.6-py3-none-any.whl"
curl -fLO "https://github.com/eugr/spark-vllm-docker/releases/download/prebuilt-flashinfer-current/flashinfer_cubin-0.6.6-py3-none-any.whl"
curl -fLO "https://github.com/eugr/spark-vllm-docker/releases/download/prebuilt-flashinfer-current/flashinfer_jit_cache-0.6.6-cp39-abi3-manylinux_2_28_aarch64.whl"

# vLLM — check https://github.com/eugr/spark-vllm-docker/releases/tag/prebuilt-vllm-current for the latest filename
curl -fLO "<latest vLLM .whl URL>"
```

Install all wheels:

```bash
source ~/vllm-native/bin/activate
uv pip install ~/vllm-native/wheels/*.whl
```

Verify:

```bash
python3 -c "import vllm; print('vLLM:', vllm.__version__)"
python3 -c "import flashinfer; print('FlashInfer:', flashinfer.__version__)"
```

You should see version numbers for both.

### Checkpoint: Python Environment Complete

```bash
python3 -c "
import torch, vllm, flashinfer, ray
print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
print('vLLM:', vllm.__version__)
print('FlashInfer:', flashinfer.__version__)
print('Ray:', ray.__version__)
print('ALL GOOD')
"
```

If you see "ALL GOOD", proceed to Part 3.

## Part 3: First Launch (~10 min hands-on + ~8 min loading)

### Step 3.1: Stop Docker vLLM (if running)

If you were previously running vLLM in Docker, stop and disable it first:

```bash
systemctl --user stop vllm-server.service 2>/dev/null; echo "stopped"
systemctl --user disable vllm-server.service 2>/dev/null; echo "disabled"
```

### Step 3.2: Fix HuggingFace Cache Permissions (if needed)

If Docker previously downloaded the model, the cache files may be owned by root:

```bash
ls -la ~/.cache/huggingface/hub/ 2>/dev/null | head -3
```

If you see `root root` in the output, fix it:

```bash
sudo chown -R $USER:$USER ~/.cache/huggingface/
```

### Step 3.3: Test Launch vLLM

Let's start vLLM manually first to confirm everything works:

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
  --trust-remote-code
```

Now wait. The model has 17 safetensors shards (~27 seconds each). Total load time is about **7-8 minutes**.

Watch for this line — it means success:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Step 3.4: Test Inference

Open a **second SSH session** to the Spark (leave vLLM running in the first), then:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/nemotron-3-super-120b-a12b",
    "messages": [{"role": "user", "content": "What is 17 * 23? Be brief."}],
    "max_tokens": 128
  }' | python3 -m json.tool
```

You should see a JSON response containing the model's answer (391).

Go back to the first SSH session and press `Ctrl+C` to stop vLLM. We'll set it up as a proper service next.

## Part 4: Systemd Service (~5 min)

### Step 4.1: Install the Service File

If you cloned this repo, the service template is already here. We just need to replace the placeholder with your actual username:

```bash
mkdir -p ~/.config/systemd/user/

sed "s/<your-username>/$USER/g" service/vllm-native.service \
  > ~/.config/systemd/user/vllm-native.service
```

If you didn't clone the repo, create the file manually — copy the contents of `service/vllm-native.service` from this repo and replace every `<your-username>` with your actual username.

### Step 4.2: Enable and Start the Service

```bash
systemctl --user daemon-reload
systemctl --user enable --now vllm-native.service
```

Check it started:

```bash
systemctl --user status vllm-native.service
```

You should see `active (running)`.

### Step 4.3: Enable Linger

This makes the service run even when you're not logged in:

```bash
sudo loginctl enable-linger $USER
```

### Step 4.4: Wait and Verify

The model takes ~8 minutes to load. Wait, then test:

```bash
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

You should see:
```json
{
    "data": [
        {
            "id": "nvidia/nemotron-3-super-120b-a12b",
            ...
        }
    ]
}
```

**Congratulations!** Skip ahead to [Verify Your Install](#verify-your-install).

---

# Path B: Claude Code Automated Install

This path uses [Claude Code](https://docs.anthropic.com/en/docs/claude-code) to run every step for you over SSH. You tell Claude your connection details, and it handles the rest.

```mermaid
sequenceDiagram
    participant You as You (Local Machine)
    participant CC as Claude Code
    participant Spark as DGX Spark

    You->>CC: /project:install
    CC->>You: What's your SSH target?
    You->>CC: ssh user@192.168.1.100
    CC->>Spark: Verify connectivity
    Spark-->>CC: Connected, aarch64, nvidia-smi OK

    loop Each Phase (1-13)
        CC->>Spark: Run install commands
        Spark-->>CC: Output + verification
        CC->>You: Phase N complete
    end

    CC->>Spark: Start vLLM service
    Spark-->>CC: Service active, model loading...
    CC->>You: Done! Model serving at :8000
```

## Part 1: Setup Claude Code (~5 min)

### Step 1.1: Install Claude Code

If you don't have Claude Code yet, install it:

```bash
npm install -g @anthropic-ai/claude-code
```

Or see the [official install guide](https://docs.anthropic.com/en/docs/claude-code).

### Step 1.2: Clone This Repo

```bash
git clone https://github.com/jawhnycooke/dgx-spark-vllm-native.git
cd dgx-spark-vllm-native
```

### Step 1.3: Verify SSH Access

Before starting, make sure you can SSH into your Spark from this machine:

```bash
ssh your-username@your-spark-ip "hostname && uname -m"
```

You should see the Spark's hostname and `aarch64`.

## Part 2: Run the Install Command (~15 min)

### Step 2.1: Launch Claude Code

From the cloned repo directory:

```bash
claude
```

### Step 2.2: Run the Install Command

Type:

```
/project:install
```

Claude will ask you for:
1. **SSH target** — e.g., `ssh user@192.168.1.100`
2. **Sudo password** — needed for `apt install` commands
3. **HuggingFace token** — only if model weights aren't already downloaded

### Step 2.3: Watch It Work

Claude will execute all 13 phases automatically:

```mermaid
flowchart LR
    P1[CUDA 13.2<br/>Toolkit] --> P2[CUDA<br/>Compat]
    P2 --> P3[System<br/>Libs]
    P3 --> P4[Python<br/>Venv]
    P4 --> P5[PyTorch]
    P5 --> P6[Deps]
    P6 --> P7[Prebuilt<br/>Wheels]
    P7 --> P8[Parser<br/>Plugin]
    P8 --> P9[HF Cache<br/>Perms]
    P9 --> P10[Stop<br/>Docker]
    P10 --> P11[Test<br/>Launch]
    P11 --> P12[Systemd<br/>Service]
    P12 --> P13[Enable<br/>Linger]

    style P1 fill:#E3F2FD
    style P2 fill:#E3F2FD
    style P3 fill:#E3F2FD
    style P4 fill:#FFF3E0
    style P5 fill:#FFF3E0
    style P6 fill:#FFF3E0
    style P7 fill:#FFF3E0
    style P8 fill:#E8F5E9
    style P9 fill:#E8F5E9
    style P10 fill:#E8F5E9
    style P11 fill:#FCE4EC
    style P12 fill:#FCE4EC
    style P13 fill:#FCE4EC
```

After each phase, Claude verifies it succeeded before moving on. If something fails, it will diagnose and fix the issue automatically.

The longest waits are:
- PyTorch download (~2 GB): ~3-5 min
- Prebuilt wheels download (~1 GB): ~2-3 min
- Model loading: ~8 min

### Step 2.4: Managing Your Service

After installation, use the service command anytime:

```
/project:service status
```

This gives you a clean dashboard showing service state, model loaded, GPU memory, and uptime.

Other actions:

```
/project:service stop
/project:service start
/project:service restart
```

---

# Verify Your Install

Whichever path you took, let's confirm everything is working.

### Test 1: Service is Running

```bash
systemctl --user status vllm-native.service | head -3
```

Expected:
```
● vllm-native.service - vLLM Server - Native (nemotron-3-super-120b-a12b)
     Active: active (running) since ...
```

### Test 2: API Responds

```bash
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

Expected: JSON with `nvidia/nemotron-3-super-120b-a12b` in the model list.

### Test 3: Inference Works

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/nemotron-3-super-120b-a12b",
    "messages": [{"role": "user", "content": "Explain TCP vs UDP in one sentence each."}],
    "max_tokens": 256
  }' | python3 -m json.tool
```

Expected: A JSON response with the model's explanation.

### Test 4: Survives Reboot

```bash
sudo reboot
```

Wait 10 minutes (boot + model load), then SSH back in and re-run Tests 1-3.

## What You've Accomplished

```mermaid
flowchart TB
    subgraph Before
        Docker[Docker Container<br/>vLLM + dependencies]
        Daemon[Docker Daemon<br/>always running]
        Docker --> Daemon
    end

    subgraph After
        Native[Native Python Venv<br/>~/vllm-native/]
        Systemd[Systemd User Service<br/>auto-start on boot]
        API[OpenAI-compatible API<br/>localhost:8000]
        Native --> Systemd --> API
    end

    style Docker fill:#f44336,color:#fff
    style Daemon fill:#f44336,color:#fff
    style Native fill:#4CAF50,color:#fff
    style Systemd fill:#4CAF50,color:#fff
    style API fill:#4CAF50,color:#fff
```

- You installed vLLM natively on DGX Spark — no Docker required
- The Nemotron-3-Super-120B model is serving inference at ~15.5 tok/s
- A systemd service keeps it running across reboots
- The OpenAI-compatible API works with any client that speaks the OpenAI format

## Next Steps

- **Benchmark**: Run `python benchmark/benchmark.py --url http://your-spark-ip:8000` from another machine to measure throughput and latency
- **Dual-node clustering**: When you have a second DGX Spark, use `/project:cluster` to set up TP=2 with Ray over RoCE
- **Try other models**: Adapt the service file for different HuggingFace models (see [dual-node-clustering.md](../dual-node-clustering.md) for a compatibility table)

## Troubleshooting

### Issue: `CUDA error: the provided PTX was compiled with an unsupported toolchain`

This is the most common error. It means the CUDA forward compatibility libraries aren't being found.

**Solution**:
1. Confirm `cuda-compat-13-2` is installed: `dpkg -l | grep cuda-compat`
2. Confirm compat libraries exist: `ls /usr/local/cuda-13.2/compat/`
3. Confirm `LD_LIBRARY_PATH` starts with `/usr/local/cuda-13.2/compat`: `echo $LD_LIBRARY_PATH`

If running manually, make sure the `export LD_LIBRARY_PATH=...` line is present. If using the systemd service, check that the `Environment=LD_LIBRARY_PATH=...` line is in the service file.

### Issue: `PermissionError` on HuggingFace cache files

This happens when transitioning from Docker (which runs as root) to native (which runs as your user).

**Solution**:
```bash
sudo chown -R $USER:$USER ~/.cache/huggingface/
```

### Issue: Model doesn't download (403/401 error)

Some models require a HuggingFace token.

**Solution**:
```bash
pip install huggingface-hub
huggingface-cli login
```

### Issue: Service shows `failed` status

Check the logs:
```bash
journalctl --user -u vllm-native.service --no-pager -n 50
```

Common causes:
- Port 8000 already in use (another vLLM or Docker instance running)
- Not enough GPU memory (stop other GPU processes first)
- Wrong username in service file paths

### Issue: API not responding after service start

The model takes **7-8 minutes to load**. This is normal. Wait and try again:

```bash
# Watch the logs in real-time
journalctl --user -u vllm-native.service -f
```

Look for `Uvicorn running on http://0.0.0.0:8000` — that means it's ready.
