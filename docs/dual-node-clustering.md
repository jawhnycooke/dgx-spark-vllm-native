# DGX Spark Dual-Node Clustering Notes

Reference repo: https://github.com/mark-ramsey-ri/vllm-dgx-spark

## Architecture

```mermaid
graph LR
    subgraph head["HEAD NODE (Ray head)"]
        hgpu["GPU: 1x GB10<br/>~120GB VRAM"]
        hapi["Port: 8000 (API)"]
    end

    subgraph worker["WORKER NODE (Ray worker)"]
        wgpu["GPU: 1x GB10<br/>~120GB VRAM"]
    end

    head -- "SSH" --> worker
    head <-- "RoCE v2 (RDMA)<br/>200 Gb/s<br/>(NCCL transport)" --> worker

    style head fill:#1a1a2e,stroke:#16213e,color:#e0e0e0
    style worker fill:#1a1a2e,stroke:#16213e,color:#e0e0e0
```

**Tensor Parallel (TP=2):** Model split across both GPUs via NCCL over RoCE.

- Single node: TP=1, models up to ~80GB
- Dual node: TP=2, enables models like GPT-OSS 120B that don't fit on one node

## Prerequisites for Dual-Node

### RDMA / RoCE (CRITICAL for performance)

The DGX Spark uses **RoCE v2** (RDMA over Converged Ethernet) — RDMA packets over standard 200GbE QSFP Ethernet links. Despite the Ethernet physical layer, the software stack uses the InfiniBand verbs API (`libibverbs`, `mlx5` driver), so IB-named tools like `ibstatus` and `ibdev2netdev` work normally, and NCCL reports the transport as `NET/IB`.

- RoCE interface IPs are typically in `169.254.x.x` range (link-local)
- Using TCP/Ethernet sockets instead of RDMA = **10-20x slower**
- Check RDMA NIC status: `ibstatus`, `ibdev2netdev`
- Find RoCE interfaces: `ip addr show | grep 169.254`

### Network Ports Required
- **6379** - Ray GCS
- **8265** - Ray Dashboard
- **8000** - vLLM API

### SSH Setup (head → worker)
```bash
ssh-keygen -t ed25519
ssh-copy-id <username>@<worker-roce-ip>
```

### HuggingFace Cache
- Both nodes need model weights at same path (default: `/raid/hf-cache`)
- Can rsync models from head to worker

## Key Configuration (config.env)

```bash
# Worker settings
WORKER_HOST="<worker-ethernet-ip>"    # For SSH
WORKER_RDMA_IP="<worker-roce-ip>"     # For NCCL (169.254.x.x)
WORKER_USER="<ssh-username>"

# Model settings
MODEL="openai/gpt-oss-120b"
TENSOR_PARALLEL="2"                   # 2 for dual-node
GPU_MEMORY_UTIL="0.90"
MAX_MODEL_LEN="8192"

# Docker
VLLM_IMAGE="nvcr.io/nvidia/vllm:25.11-py3"
SHM_SIZE="16g"
RAY_VERSION="2.52.1"

# NCCL (auto-detected, override if needed)
# NCCL_IB_DISABLE=0              # 0 = use RDMA (IB verbs API); 1 = fall back to sockets
# NCCL_IB_HCA=mlx5_0,mlx5_1     # RoCE NICs (named via IB verbs convention)
# NCCL_SOCKET_IFNAME=enp1s0f1np1 # Fallback socket interface
# NCCL_NET_GDR_LEVEL=5           # GPU Direct RDMA level
NCCL_DEBUG="WARN"
```

## Mode Detection Logic
| Condition | Mode | RDMA (RoCE) |
|-----------|------|-------------|
| `WORKER_HOST` not set AND `TP` ≤ local GPUs | Single-node | Not required |
| `WORKER_HOST` set OR `TP` > local GPUs | Multi-node | Required |

## Supported Models (from repo)

| Model | Size | Single-Node | Notes |
|-------|------|-------------|-------|
| `openai/gpt-oss-120b` | ~80GB+ | No | MoE, requires TP=2 |
| `openai/gpt-oss-20b` | ~16-20GB | Yes | MoE, fast |
| `Qwen/Qwen2.5-72B-Instruct` | ~70GB | Yes | High quality |
| `meta-llama/Llama-3.1-70B-Instruct` | ~65GB | Yes | Needs HF token |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | ~45GB | Yes | MoE |
| `Qwen/Qwen2.5-32B-Instruct` | ~30GB | Yes | Strong mid-size |
| `google/gemma-2-27b-it` | ~24-28GB | Yes | Needs HF token |
| `microsoft/phi-4` | ~14-16GB | Yes | Small but smart |
| `Qwen/Qwen2.5-14B-Instruct` | ~14GB | Yes | Fast |
| `meta-llama/Llama-3.1-8B-Instruct` | ~8GB | Yes | Needs HF token |
| `Qwen/Qwen2.5-7B-Instruct` | ~7GB | Yes | Very fast |
| `mistralai/Mistral-7B-Instruct-v0.3` | ~7GB | Yes | Very fast |

## Expected Dual-Node Performance (GPT-OSS 120B)
- Output throughput: ~50-100 tok/s
- TTFT: ~2-5s
- Batch throughput: ~400-700 tok/s

## Troubleshooting

### Verify RDMA is working (not falling back to TCP sockets)
```bash
# Check vLLM/NCCL logs for transport type
# GOOD: "NCCL INFO NET/IB" or "GPU Direct RDMA"
#        (NCCL reports RoCE as "IB" because it uses the IB verbs API)
# BAD:  "NCCL INFO NET/Socket" (falling back to TCP — 10-20x slower)
```

### Finding Worker RoCE IP
```bash
ibdev2netdev
# Example: mlx5_0 port 1 ==> enp1s0f1np1 (Up)
ip addr show enp1s0f1np1 | grep "inet "
# Example: inet 169.254.x.x/16  (link-local RoCE address)
```

### OOM Issues
- Reduce `GPU_MEMORY_UTIL` to 0.80
- Reduce `MAX_MODEL_LEN` to 4096
- Use a smaller model

## Planning Notes

### What We Need When 2nd Spark Arrives
1. Connect QSFP cable between the two Sparks (200GbE, carries RoCE traffic)
2. Verify RDMA connectivity (`ibstatus`, `ping 169.254.x.x`)
3. Set up passwordless SSH from head node to worker
4. Ensure same HuggingFace cache path on both nodes
5. Decide: keep Docker-based approach or go native on both nodes
6. With TP=2 we could run larger models or get better throughput on current Nemotron

### Considerations for Our Setup
- Current Nemotron-3-Super-120B uses 69.5 GiB on single node with TP=1
- With TP=2 across two nodes, each node holds ~35 GiB → much more KV cache headroom
- Could increase `--gpu-memory-utilization` from 0.65 to 0.90
- Could increase `--max-num-seqs` beyond 10
- The repo uses Ray for distributed inference — we'll need Ray regardless of Docker vs native
- NCCL over RoCE (RDMA) is the transport layer between nodes
