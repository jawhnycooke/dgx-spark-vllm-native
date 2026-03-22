---
description: "Set up dual-node DGX Spark cluster with Ray for TP=2 inference"
---

You are configuring a **dual-node DGX Spark cluster** for tensor-parallel vLLM inference. This assumes the head node already has a working native vLLM install (from `/project:install`). You will set up the worker node and link the two via Ray over RoCE (RDMA over Converged Ethernet).

References:
- NVIDIA official NCCL setup: https://build.nvidia.com/spark/nccl/stacked-sparks
- mark-ramsey-ri cluster scripts: https://github.com/mark-ramsey-ri/vllm-dgx-spark

## Before Starting

Ask the user for:
1. **Head node SSH** — the existing node with vLLM installed (e.g., `ssh user@192.168.1.100`)
2. **Worker node SSH** — the new second Spark (e.g., `ssh user@192.168.1.101`)
3. **Sudo password for worker** — needed for apt installs on the new node
4. **Sudo password for head** — may be needed for network config

Verify SSH connectivity to BOTH nodes before proceeding.

## Phase 1: Install vLLM on Worker Node

The worker needs an identical software stack. Run the full install process on the worker node — this is the same as `/project:install` but WITHOUT the systemd service (the API only serves from the head node).

Execute all of these on the **worker node**:

### 1a. System packages
```bash
sudo apt update
sudo apt install -y cuda-toolkit-13-2 cuda-compat-13-2 python3-dev libcudnn9-cuda-13 libnccl2 libnccl-dev
```

Verify:
```bash
ls /usr/local/cuda-13.2/compat/libcuda.so*
dpkg -l | grep -E 'cuda-compat|libcudnn9|libnccl' | awk '{print $2, $3}'
```

### 1b. Python environment
```bash
python3 -m venv ~/vllm-native
source ~/vllm-native/bin/activate
pip install --upgrade pip && pip install uv

# PyTorch
uv pip install torch torchvision torchaudio triton \
  --index-url https://download.pytorch.org/whl/nightly/cu130

# Dependencies (use requirements.txt from the repo)
uv pip install -r requirements.txt

# Prebuilt wheels (use download-wheels.sh from the repo)
bash service/download-wheels.sh
uv pip install ~/vllm-native/wheels/*.whl
```

Verify:
```bash
source ~/vllm-native/bin/activate
python3 -c "import vllm; print('vLLM:', vllm.__version__)"
python3 -c "import torch; print('CUDA:', torch.cuda.is_available())"
python3 -c "import ray; print('Ray:', ray.__version__)"
```

### 1c. Copy reasoning parser plugin
```bash
# Copy from head node (adjust SSH target)
scp <head-user>@<head-ip>:~/vllm-native/super_v3_reasoning_parser.py ~/vllm-native/
```

### 1d. Environment variables

Add to `~/.bashrc` on the worker:
```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64
export VLLM_NVFP4_GEMM_BACKEND=marlin
export VLLM_TEST_FORCE_FP8_MARLIN=1
export VLLM_MARLIN_USE_ATOMIC_ADD=1
export TORCH_CUDA_ARCH_LIST="12.1a"
export TRITON_PTXAS_PATH=/usr/local/cuda-13.2/bin/ptxas
```

Do NOT create a systemd service on the worker — Ray manages the worker process.

## Phase 2: RoCE Network & NCCL Setup

The DGX Spark uses **RoCE (RDMA over Converged Ethernet)** — not traditional InfiniBand. Without proper RoCE/NCCL configuration, inter-node communication falls back to TCP sockets which is 10-20x slower.

Reference: https://build.nvidia.com/spark/nccl/stacked-sparks

Run all steps on **BOTH nodes** unless noted otherwise.

### 2a. Install RoCE/RDMA packages

```bash
which ibstatus ibdev2netdev 2>/dev/null && echo "RDMA tools present" || echo "MISSING"
dpkg -l | grep -E 'rdma-core|libibverbs|infiniband-diags' | awk '{print $2, $3}'
```

If missing:
```bash
sudo apt install -y \
  rdma-core \
  libibverbs-dev \
  ibverbs-utils \
  infiniband-diags \
  perftest \
  libopenmpi-dev
```

### 2b. Verify kernel modules

```bash
lsmod | grep -E 'mlx5_core|mlx5_ib|ib_core|rdma'
```

If `mlx5_ib` or `ib_core` are not loaded:
```bash
sudo modprobe mlx5_ib
sudo modprobe ib_uverbs
```

Make persistent:
```bash
echo "mlx5_ib" | sudo tee -a /etc/modules-load.d/ib.conf
echo "ib_uverbs" | sudo tee -a /etc/modules-load.d/ib.conf
```

### 2c. Identify RoCE devices and interfaces

```bash
ibdev2netdev
```

Expected output on DGX Spark:
```
roceP2p1s0f0 port 1 ==> enP2p1s0f0np0 (Down)
roceP2p1s0f1 port 1 ==> enP2p1s0f1np1 (Up)
rocep1s0f0 port 1 ==> enp1s0f0np0 (Down)
rocep1s0f1 port 1 ==> enp1s0f1np1 (Up)
```

IMPORTANT: Use interfaces with the **`enp1` prefix** (not `enP2p`). Look for interfaces marked `(Up)` — these have a QSFP cable connected.

If the interface you need shows `(Down)`:
```bash
sudo ip link set enp1s0f1np1 up
ibdev2netdev  # check again
```

### 2d. Check/Assign IP addresses

DGX Spark often auto-assigns link-local IPs (`169.254.x.x/16`). Check:
```bash
ip addr show enp1s0f1np1
```

If an IP like `169.254.x.x` is already assigned, record it for both nodes.

If NO IP is assigned, configure static IPs:

**Head node:**
```bash
sudo ip addr add 169.254.1.1/16 dev enp1s0f1np1
```

**Worker node:**
```bash
sudo ip addr add 169.254.1.2/16 dev enp1s0f1np1
```

To make persistent across reboots:
```bash
# Replace interface name and IP for each node
sudo tee /etc/netplan/99-roce.yaml << 'EOF'
network:
  version: 2
  ethernets:
    enp1s0f1np1:
      addresses:
        - 169.254.1.1/16  # .1 for head, .2 for worker
      mtu: 9000
EOF
sudo netplan apply
```

### 2e. Test connectivity

```bash
# From head node, ping worker
ping -c 3 <worker-roce-ip>

# From worker node, ping head
ping -c 3 <head-roce-ip>
```

Both must succeed before continuing.

### 2f. Build NCCL with Blackwell support

Per NVIDIA's official stacked Sparks guide, NCCL should be **built from source** with the GB10's compute capability. Run on BOTH nodes:

```bash
git clone -b v2.28.9-1 https://github.com/NVIDIA/nccl.git ~/nccl/
cd ~/nccl/
make -j src.build NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
```

Set environment variables (add to `~/.bashrc` on both nodes):
```bash
export CUDA_HOME="/usr/local/cuda"
export MPI_HOME="/usr/lib/aarch64-linux-gnu/openmpi"
export NCCL_HOME="$HOME/nccl/build/"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64:$MPI_HOME/lib:/usr/local/cuda-13.2/compat:$LD_LIBRARY_PATH"
```

### 2g. Build and run NCCL tests

This verifies NCCL communication works correctly over RoCE between the two nodes.

Build on BOTH nodes:
```bash
git clone https://github.com/NVIDIA/nccl-tests.git ~/nccl-tests/
cd ~/nccl-tests/
make MPI=1
```

Set network interface env vars:
```bash
export UCX_NET_DEVICES=enp1s0f1np1
export NCCL_SOCKET_IFNAME=enp1s0f1np1
export OMPI_MCA_btl_tcp_if_include=enp1s0f1np1
```

Run the all-gather test from the **head node**:
```bash
mpirun -np 2 -H <head-roce-ip>:1,<worker-roce-ip>:1 \
  --mca plm_rsh_agent "ssh -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  -x LD_LIBRARY_PATH=$LD_LIBRARY_PATH \
  $HOME/nccl-tests/build/all_gather_perf
```

Extended bandwidth test (16GB buffers):
```bash
mpirun -np 2 -H <head-roce-ip>:1,<worker-roce-ip>:1 \
  --mca plm_rsh_agent "ssh -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  -x LD_LIBRARY_PATH=$LD_LIBRARY_PATH \
  $HOME/nccl-tests/build/all_gather_perf -b 16G -e 16G -f 2
```

Single QSFP cable achieves full 200Gbps. If you see much lower throughput, check cable seating and interface status.

### 2h. Verify PyTorch NCCL integration

```bash
source ~/vllm-native/bin/activate
python3 -c "import torch.distributed; print('NCCL available:', torch.distributed.is_nccl_available())"
```

## Phase 3: Passwordless SSH (Head → Worker)

Ray needs to SSH from the head node to the worker to launch processes.

On the **head node**:
```bash
# Generate key if none exists
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519

# Copy to worker (use the ETHERNET IP for SSH, not the RoCE link-local IP)
ssh-copy-id <worker-user>@<worker-ethernet-ip>

# Test passwordless SSH
ssh <worker-user>@<worker-ethernet-ip> "hostname && echo 'SSH OK'"
```

## Phase 4: Sync Model Weights to Worker

Both nodes need the model weights at the same path. Rsync from head to worker:

```bash
# From head node — this transfers ~76 GB, may take a while over Ethernet
# Use the RoCE IP if possible for faster transfer
rsync -avP --progress \
  ~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  <worker-user>@<worker-ip>:~/.cache/huggingface/hub/
```

Also sync the HF hub metadata:
```bash
rsync -avP \
  ~/.cache/huggingface/hub/version.txt \
  <worker-user>@<worker-ip>:~/.cache/huggingface/hub/
```

Verify on worker:
```bash
ls ~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4/snapshots/
du -sh ~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4/
```

Should be ~76 GB matching the head node.

## Phase 5: HuggingFace Cache Permissions on Worker

Ensure the worker user owns the cache (especially if rsync ran as a different user):
```bash
sudo chown -R $USER:$USER ~/.cache/huggingface/
```

## Phase 6: Start Ray Cluster

### 6a. Stop existing vLLM on head node

The single-node vLLM service must be stopped — the cluster will start a new Ray-managed instance.

On the **head node**:
```bash
systemctl --user stop vllm-native.service
```

### 6b. Start Ray head

On the **head node**:
```bash
source ~/vllm-native/bin/activate
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64

ray start --head \
  --port=6379 \
  --dashboard-port=8265 \
  --node-ip-address=<head-ib-ip>
```

Verify:
```bash
ray status
```

Should show 1 node with 1 GPU.

### 6c. Start Ray worker

On the **worker node**:
```bash
source ~/vllm-native/bin/activate
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64

ray start \
  --address=<head-ib-ip>:6379 \
  --node-ip-address=<worker-ib-ip>
```

Verify on head:
```bash
ray status
```

Should now show **2 nodes** with **2 GPUs**.

## Phase 7: Launch vLLM with TP=2

On the **head node**:
```bash
source ~/vllm-native/bin/activate
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64
export VLLM_NVFP4_GEMM_BACKEND=marlin
export VLLM_TEST_FORCE_FP8_MARLIN=1
export VLLM_MARLIN_USE_ATOMIC_ADD=1
export TORCH_CUDA_ARCH_LIST="12.1a"
export TRITON_PTXAS_PATH=/usr/local/cuda-13.2/bin/ptxas

# NCCL/GLOO/TP config — force RoCE transport
# Set the interface name to the active RoCE interface from Phase 2c
export NCCL_HOME="$HOME/nccl/build/"
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_SOCKET_IFNAME=enp1s0f1np1
export GLOO_SOCKET_IFNAME=enp1s0f1np1
export TP_SOCKET_IFNAME=enp1s0f1np1
export UCX_NET_DEVICES=enp1s0f1np1
export NCCL_DEBUG=WARN

vllm serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
  --served-model-name nvidia/nemotron-3-super-120b-a12b \
  --port 8000 --host 0.0.0.0 \
  --dtype auto --kv-cache-dtype fp8 \
  --tensor-parallel-size 2 \
  --distributed-executor-backend ray \
  --gpu-memory-utilization 0.90 \
  --max-model-len 131072 \
  --max-num-seqs 20 \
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

Key differences from single-node:
- `--tensor-parallel-size 2` — split model across both GPUs
- `--distributed-executor-backend ray` — use Ray for cross-node communication
- `--gpu-memory-utilization 0.90` — each node only holds ~35 GiB, so more room for KV cache
- `--max-num-seqs 20` — more concurrent requests with the extra memory headroom

## Phase 8: Verify NCCL Transport

While the model loads, check the vLLM logs for NCCL transport:

```bash
# GOOD — using RoCE/RDMA:
# "NCCL INFO NET/IB" or "GPU Direct RDMA"

# BAD — falling back to TCP sockets:
# "NCCL INFO NET/Socket"
```

If you see `NET/Socket`, NCCL is not using RoCE. Troubleshoot:
1. Verify RoCE link is up: `ibdev2netdev` on both nodes — interface must show `(Up)`
2. Confirm `NCCL_HOME` points to the Blackwell-built NCCL: `ls $NCCL_HOME/lib/libnccl.so*`
3. Verify `NCCL_SOCKET_IFNAME` and `UCX_NET_DEVICES` match the active RoCE interface
4. Re-run the NCCL test from Phase 2g to isolate whether it's a NCCL or vLLM issue
5. Check firewall: `sudo iptables -L -n | grep -i drop`
6. Try `export NCCL_DEBUG=INFO` for verbose NCCL logging

## Phase 9: Test Inference

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/nemotron-3-super-120b-a12b",
    "messages": [{"role": "user", "content": "What is 17 * 23? Be brief."}],
    "max_tokens": 128
  }' | python3 -m json.tool
```

## Phase 10: Create Cluster Systemd Services (Optional)

If everything works, create systemd services for persistent operation.

**Head node** — `~/.config/systemd/user/ray-head.service`:
```ini
[Unit]
Description=Ray Head Node
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
Environment=LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64
Environment=PATH=/home/<your-username>/vllm-native/bin:/usr/local/cuda-13.2/bin:/usr/bin:/bin
ExecStart=/home/<your-username>/vllm-native/bin/ray start --head --port=6379 --dashboard-port=8265 --node-ip-address=<head-ib-ip> --block
ExecStop=/home/<your-username>/vllm-native/bin/ray stop
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
```

**Worker node** — `~/.config/systemd/user/ray-worker.service`:
```ini
[Unit]
Description=Ray Worker Node
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
Environment=LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:/usr/local/cuda-13.2/lib64
Environment=PATH=/home/<your-username>/vllm-native/bin:/usr/local/cuda-13.2/bin:/usr/bin:/bin
ExecStart=/home/<your-username>/vllm-native/bin/ray start --address=<head-ib-ip>:6379 --node-ip-address=<worker-ib-ip> --block
ExecStop=/home/<your-username>/vllm-native/bin/ray stop
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
```

**Head node** — update `vllm-native.service` to use TP=2 and depend on Ray:
```ini
[Unit]
Description=vLLM Server - Dual Node TP=2 (nemotron-3-super-120b-a12b)
After=ray-head.service
Requires=ray-head.service
```

Add NCCL/GLOO/TP environment variables:
```ini
Environment=NCCL_HOME=/home/<your-username>/nccl/build/
Environment=NCCL_IB_DISABLE=0
Environment=NCCL_NET_GDR_LEVEL=5
Environment=NCCL_SOCKET_IFNAME=enp1s0f1np1
Environment=GLOO_SOCKET_IFNAME=enp1s0f1np1
Environment=TP_SOCKET_IFNAME=enp1s0f1np1
Environment=UCX_NET_DEVICES=enp1s0f1np1
Environment=NCCL_DEBUG=WARN
```

Add these flags to the ExecStart:
```
  --tensor-parallel-size 2 \
  --distributed-executor-backend ray \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 20 \
```

Start order: ray-head → ray-worker (on worker node) → vllm-native (on head node).

Enable on both nodes:
```bash
systemctl --user daemon-reload
systemctl --user enable --now ray-head.service   # head only
systemctl --user enable --now ray-worker.service  # worker only
systemctl --user enable --now vllm-native.service # head only (after ray-worker is confirmed up)
```

Ensure linger is enabled on BOTH nodes:
```bash
sudo loginctl enable-linger $USER
```

## Performance Expectations (TP=2 vs TP=1)

| Metric | Single-Node (TP=1) | Dual-Node (TP=2) | Why |
|--------|-------------------|-------------------|-----|
| Model memory per node | ~69.5 GiB | ~35 GiB | Model split in half |
| KV cache headroom | ~20 GiB | ~80 GiB | Much more room |
| Max concurrent seqs | 10 | 20+ | More KV cache |
| Throughput | ~15.5 tok/s | TBD | Cross-node RoCE latency may offset gains |
| TTFT | ~300-500ms | TBD | Cross-node sync overhead |

The main benefit of TP=2 for Nemotron-3-Super-120B is NOT raw speed — it's **much more KV cache** and **higher concurrency**. The model already fits on one node.

## Rollback

To go back to single-node:
```bash
# Head node
systemctl --user stop vllm-native.service
systemctl --user stop ray-head.service
systemctl --user disable ray-head.service

# Worker node
systemctl --user stop ray-worker.service
systemctl --user disable ray-worker.service

# Head node — restart single-node vLLM
# (restore original vllm-native.service without TP=2 flags first)
systemctl --user daemon-reload
systemctl --user start vllm-native.service
```

## Success Criteria

1. `ray status` shows 2 nodes, 2 GPUs
2. NCCL logs show `NET/IB` (RoCE via IB verbs — not `NET/Socket`)
3. `curl http://localhost:8000/v1/models` returns the model
4. Inference works correctly
5. Both nodes survive a reboot (systemd + linger)
