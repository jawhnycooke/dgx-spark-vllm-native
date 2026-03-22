---
description: "Manage the vLLM native service on DGX Spark (start/stop/status/restart)"
arguments:
  - name: action
    description: "Action to perform: status, start, stop, restart"
    required: true
    type: string
---

You are managing the `vllm-native.service` systemd user service on a DGX Spark. The user needs SSH access to their Spark.

If you don't already know the SSH target from this session, ask the user for it (e.g., `ssh user@192.168.1.100`).

## Action: {{ action }}

### If action is "status"

Run ALL of these checks in parallel over SSH and present a clean summary:

1. **Service status**: `systemctl --user status vllm-native.service`
2. **API health**: `curl -s --max-time 5 http://localhost:8000/v1/models`
3. **vLLM version**: `source ~/vllm-native/bin/activate && python3 -c "import vllm; print(vllm.__version__)"`
4. **GPU info**: `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || echo "nvidia-smi unavailable"`
5. **Uptime/PID**: `systemctl --user show vllm-native.service --property=MainPID,ActiveEnterTimestamp`

Present the results as a clean summary like:

```
vLLM Native Service Status
───────────────────────────
  Service:    active (running) since <timestamp>
  PID:        <pid>
  Uptime:     <duration>
  vLLM:       <version>
  Model:      <model name from /v1/models>
  API:        http://localhost:8000 (responding / not responding)
  GPU Memory: <used> / <total> GiB
  GPU Util:   <percent>%
```

If the API is not responding but the service is running, note that the model may still be loading (~7-8 minutes after start).

### If action is "start"

```bash
systemctl --user start vllm-native.service
```

Then check status to confirm it started. Remind the user the model takes ~7-8 minutes to load before the API becomes available.

### If action is "stop"

```bash
systemctl --user stop vllm-native.service
```

Then verify the service stopped and no vLLM processes remain:
```bash
systemctl --user is-active vllm-native.service
pgrep -af vllm || echo "No vLLM processes running"
```

### If action is "restart"

```bash
systemctl --user restart vllm-native.service
```

Then check status. Remind the user the model takes ~7-8 minutes to reload.

### If action is anything else

Tell the user the valid actions are: `status`, `start`, `stop`, `restart`

Show usage: `/project:service status`
