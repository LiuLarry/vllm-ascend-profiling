---
name: vllm-ascend-profiling
description: Profile running vLLM-Ascend services on Huawei Ascend NPU via /start_profile and /stop_profile API endpoints. Also covers Ascend-specific crash diagnosis and Docker completion setup on Huawei Cloud EulerOS.
version: 1.0.0
author: 千参
license: MIT
dependencies: [vllm, torch_npu, CANN]
metadata:
  hermes:
    tags: [vLLM, Ascend, NPU, Profiling, Huawei, 910, torch_npu, CANN]

---

# vLLM-Ascend Profiling & Diagnostics

## Profiling a Running vLLM-Ascend Service

vLLM 0.18.0+ exposes `/start_profile` and `/stop_profile` HTTP endpoints **only if** the server was started with `--profiler-config`. These allow profiling an already-running service without restart.

### Step 1: Ensure profiler config at startup

```bash
vllm serve MODEL \
  --profiler-config '{
    "profiler": "torch",
    "torch_profiler_dir": "/path/to/output",
    "torch_profiler_with_memory": true,
    "torch_profiler_record_shapes": true
  }' \
  ...other args...
```

If the server is already running, check its command line for `--profiler-config`. If missing, the service must be restarted with the flag.

### Step 2: Start profiling

```bash
curl -X POST http://localhost:8008/start_profile
# Returns 200 on success
```

### Step 3: Send inference requests (this period is captured)

For simple requests, curl works:

```bash
curl -X POST http://localhost:8008/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"MODEL_NAME","messages":[{"role":"user","content":"test prompt"}]}'
```

For precise token count control (e.g., 1K input tokens), write a Python script locally and scp it to the server — avoids SSH quoting hell with inline Python:

```bash
# Write /tmp/profile_req.py locally, then:
scp /tmp/profile_req.py root@SERVER:/tmp/profile_req.py
# IMPORTANT: /tmp on host is NOT visible inside container, must docker cp:
ssh root@SERVER "docker cp /tmp/profile_req.py <container>:/tmp/profile_req.py"
ssh root@SERVER "docker exec <container> python3 /tmp/profile_req.py"
```

**Token count estimation for Chinese text**: ~3.4 chars per token for DeepSeek-V4 tokenizer (varies by tokenizer). For ~1K tokens, use ~3400 chars of Chinese text. For English, ~4 chars per token. Always check `usage.prompt_tokens` in the response to verify.

### Step 4: Stop profiling

```bash
curl -X POST http://localhost:8008/stop_profile
# Returns 200 on success
```

### Step 5: Analyze results

Output directory structure (raw, before analysis):

```
torch_profiler_dir/
├── *.pt.trace.json.gz                    # Frontend (AsyncLLM) CPU trace → chrome://tracing
├── dp{X}_pp0_tp{Y}_dcp0_ep{Z}_rank{R}_*/  # Per-worker NPU profiling (DP×TP directories)
│   ├── profiler_info_{N}.json             # Worker profiler config
│   ├── profiler_metadata.json             # Env vars, parallel group info, torch_npu/cann version
│   └── PROF_*/host/ + device_{N}/         # Ascend底层: AICore, task time, HCCL
```

### Step 5a: Generate trace_view.json (REQUIRED for chrome://tracing NPU timeline)

Raw profiling data does NOT include trace_view.json. You must run `torch_npu.profiler` analysis inside the container:

```bash
docker exec <container> python3 -c "
from torch_npu.profiler.analysis._npu_profiler import NpuProfiler
NpuProfiler.analyse(
    input_path='<torch_profiler_dir>',
    analysis_type='tensorboard_trace_handler',  # NOT 'trace_view.json' — that only does a quick parse
    output_path='<torch_profiler_dir>'
)
"
```

**⚠️ Critical**: `analysis_type='trace_view.json'` only does a fast lightweight parse (takes <1s) and does NOT generate the trace_view.json file. You MUST use `analysis_type='tensorboard_trace_handler'` which does the full CANN data parse (takes 2-4 min per worker for real inference data).

After analysis, trace_view.json files appear at:
```
torch_profiler_dir/
├── dp{X}_..._ascend_pt/
│   └── ASCEND_PROFILER_OUTPUT/
│       └── trace_view.json              # ~2.3-2.4G per worker for 1K-token requests
```

Each trace_view.json can be opened directly in `chrome://tracing` for NPU operator timeline view.

Analysis tools:
- **Chrome Trace Viewer**: Open `trace_view.json` (or decompress `.pt.trace.json.gz` for frontend CPU trace) in `chrome://tracing`
- **MindStudio Insight**: Open `PROF_*` directories for NPU AICore utilization, operator timing, HCCL overhead
- **torch_npu.profiler Python API**: Use `torch_npu.profiler` module for programmatic analysis (inside the container)

**⚠️ msprof CLI is for COLLECTION only, not analysis.** `msprof --analyze` is not a valid mode — it just prints the help text. The `msprof` binary at `/usr/local/Ascend/cann-{version}/tools/profiler/bin/msprof` only supports `--application`, `--output`, and hardware profiling flags for starting a collection run. For post-collection analysis, use MindStudio Insight (GUI) or the `torch_npu.profiler` Python API.

---

## Operator-Level Profiling Analysis (MindStudio Insight Export)

MindStudio Insight can export operator timing data to Excel/CSV. The export contains columns: `名称, 持续时间(ms), 自用时间(ms), 平均持续时间(ms), 最大持续时间(ms), 最小持续时间(ms), 发生次数`. Use this structured approach to analyze it.

### Operator Categorization Scheme

Map raw operator names to semantic categories for bottleneck analysis:

| Category | Name Pattern | Typical Share (DeepSeek-V3 MoE) |
|----------|-------------|------|
| MoE | `Moe*`, `MoeDistribute*`, `MoeGating*` | 10-12% |
| MatMul / GEMM | `MatMul*`, `GroupedMatmul*`, `TransposeBatchMatMul*` | 15-20% |
| Attention | `SparseAttn*`, `Compressor*` | 5-8% |
| Quant / Dequant | `Quant*`, `Dequant*`, `DynamicQuant*` | 8-10% |
| Communication (HCCL) | `HcPre*`, `HcPost*` | 3-5% |
| Memory | `MEMCPY*`, `MemSet*`, `PadV3*`, `MEM_WRITE*` | 4-6% |
| Cast | `Cast_*` | 1-2% |
| RMSNorm | `RmsNorm*` | 1-2% |
| Rotary Embedding | `InplacePartialRotaryMul*` | <1% |
| Capture (CUDAGraph) | `CAPTURE_*` | 2-4% |

### Key Metrics to Check

1. **Total time share** — which category dominates? For MoE models, MatMul+MoE+Comm should be ~35-40%
2. **Variance ratio** (max/min) — values >5x indicate synchronization stalls or load imbalance
3. **MoE Dispatch vs Combine** — Dispatch is typically 15-25% slower than Combine; larger gap suggests All-to-All send bottleneck
4. **AI_CORE variance** — this aggregate metric having high max/min ratio (>10x) indicates pipeline bubbles

### Common Bottleneck Patterns on Ascend 910B

| Pattern | Symptoms | Root Cause | Fix |
|---------|----------|------------|-----|
| MoE communication hot | Dispatch+Combine >10% total, high variance | EP All-to-All over HCCS, load imbalance | Check topology affinity, reduce EP, add TP |
| Dispatch spike | max/min >15x on MoeDistributeDispatch | Rank desynchronization, uneven expert assignment | Expert rebalancing, check HCCL_BUFFSIZE |
| FP32 MatMul overhead | MatMulV3 FP32 >5% | Unnecessary precision in projection layers | Verify quantization coverage |
| Memory padding waste | PadV3+MemSet >4% | Excessive padding for alignment | Check tensor shapes, reduce padding |
| Cast overhead | Cast >2% | Redundant dtype conversions | Eliminate unnecessary precision transitions |

### Analysis Script Pattern (Python + openpyxl)

```python
import openpyxl
wb = openpyxl.load_workbook('profiling_export.xlsx')
ws = wb['Sheet1']
# Parse rows: name, total_ms, self_ms, avg_ms, max_ms, min_ms, count
# Categorize by name pattern, sort by total_ms descending
# Compute: category shares, variance ratios, MoE dispatch/combine ratio
# Flag: any operator with max/min > 5x as "unstable"
```

**Note**: When running Python analysis scripts, use `/usr/bin/python3` (system Python) rather than the venv Python if openpyxl needs to be installed — the venv may lack pip. Install with `pip install openpyxl --break-system-packages`.

### Actual data sizes (DP=4, TP=4, EP=16, DeepSeek-V4-Flash)

| Component | Size per worker | Total (16 workers) |
|-----------|----------------|-------------------|
| `FRAMEWORK/torch.op_range` | 134M | ~2.1G |
| `FRAMEWORK/torch.op_mark` | 76M | ~1.2G |
| `FRAMEWORK/torch.memory_usage` | 53M | ~848M |
| `PROF_*/host/data/` (HCCL, tensor, context) | 198M | ~3.2G |
| `PROF_*/device_0/data/` (AICore, task) | 3.1G | ~49.6G |
| **Total** | **~3.6G** | **~55G** |

Frontend trace (`*.pt.trace.json.gz`) is tiny (~832B).

### Pitfalls

- **No inference load = empty profile**: Must send actual requests between start/stop to capture meaningful data. A session with ~1000 total tokens produced 55GB of profiling data.
- **Profiler overhead**: `torch_profiler_with_memory=true` and `torch_profiler_record_shapes=true` add overhead; disable for production profiling
- **Large output**: 16 DP×TP workers can produce **50GB+** of data per capture with real inference load. After `tensorboard_trace_handler` analysis, each worker's `trace_view.json` is ~2.3-2.4G for a 1K-token request, so total output can reach **30GB+** including raw data. Ensure `torch_profiler_dir` has sufficient disk space.
- **`/start_profile` returns 404**: Server wasn't started with `--profiler-config` — must restart
- **Check inside the container, not the host**: Profiling tools (msprof, torch_npu.profiler) and data live inside the Docker container. Use `docker exec <container> ...` to access them. The host's `/usr/local/Ascend` may have different versions or missing tools.
- **trace_view.json `ts` and `dur` fields can be strings**: Always wrap with `float()` when parsing — `float(e.get("ts", 0))` and `float(e.get("dur", 0))`. Direct arithmetic on these fields will raise TypeError.
- **trace_view.json is a JSON list, not a dict**: The format is a flat `[]` array of event objects, NOT `{"traceEvents": [...]}`. Parse with `json.load(f)` directly.
- **urllib POST to /start_profile doesn't work reliably**: Use `subprocess.run(["curl", "-X", "POST", url])` instead. urllib's POST handling for these endpoints has issues.
- **Container cannot see host /tmp**: Scripts must be `scp`'d to host, then `docker cp`'d into container. Two-step: `scp script.py root@SERVER:/tmp/ && ssh root@SERVER "docker cp /tmp/script.py CONTAINER:/tmp/script.py && docker exec CONTAINER python3 /tmp/script.py"`

---

## trace_view.json Analysis (Programmatic)

### Prefill vs Decode Phase Separation

The `execution_fn` calls in the trace clearly separate phases:

```
Step 0: ~450ms   → Prefill (first forward pass on all input tokens)
Step 1-N: ~10ms  → Decode (one token per step)
MTP steps: ~7ms  → Multi-Token Prediction auxiliary steps
```

Search for `<string>(4): execution_fn` events — their duration reveals phase timing:
- **TTFT** ≈ Step 0 duration + worker scheduling overhead (~16ms)
- **TPOT** ≈ average of Step 1-N durations

### Operator Categorization for Bottleneck Analysis

```python
def categorize_op(name):
    if any(x in name for x in ["Moe","moe","MOE","MoeDistribute","MoeGating","MoeCombine"]): return "MoE"
    if any(x in name for x in ["MatMul","Matmul","matmul","GroupedMatmul","BatchMatMul"]): return "MatMul/GEMM"
    if any(x in name for x in ["SparseAttn","Compressor","FlashAttention","Attention","attn","FlashAttn"]): return "Attention"
    if any(x in name for x in ["Quant","quant","Dequant","dequant","DynamicQuant"]): return "Quant/Dequant"
    if any(x in name for x in ["HcPre","HcPost","hccl","HCCL","AllReduce","AlltoAll","HcomAllReduce","HcomBroadcast"]): return "Comm(HCCL)"
    if any(x in name for x in ["MEMCPY","Memcpy","MemSet","PadV3","MEM_WRITE","Copy","Slice"]): return "Memory"
    if "Cast" in name: return "Cast"
    if any(x in name for x in ["RmsNorm","rmsnorm","LayerNorm"]): return "Norm"
    if any(x in name for x in ["Rotary","rotary","PartialRotary"]): return "RotaryEmb"
    if any(x in name for x in ["CAPTURE","capture","CUDAGraph","cudagraph"]): return "CUDAGraph"
    if any(x in name for x in ["Silu","silu","SiLU","Gelu","gelu","ReLU","relu","Sigmoid"]): return "Activation"
    if any(x in name for x in ["Embedding","embedding","VocabParallel"]): return "Embedding"
    if any(x in name for x in ["TopK","topk","ArgMax","argmax","Sample","sample"]): return "Sampling"
    if any(x in name for x in ["Concat","concat","Stack","stack","Split","split","Reshape","reshape","Permute","permute","Transpose","transpose"]): return "Shape/Transform"
    if any(x in name for x in ["Softmax","softmax"]): return "Softmax"
    if any(x in name for x in ["Add","add","Sub","sub","Mul","mul","Div"]): return "Arithmetic"
    return "Other"
```

### Key NPU Kernel Bottlenecks (DeepSeek-V4-Flash w8a8, Ascend 910B)

From actual profiling (1K input / 10 output, DP=2/TP=4/EP=8/MTP):

| Operator | Count | Total (ms) | Share of NPU kernels | Root Cause |
|----------|-------|-----------|---------------------|------------|
| **aten::copy_** | 2,057 | 224.5 | **38.6%** | NPUGraph replay: copying new data into graph's fixed buffers every step |
| **aten::repeat_interleave** | 96 | 56.4 | 9.7% | MoE routing: expert repeat/expand after gate selection |
| **aten::item** | 525 | 55.3 | 9.5% | CPU←NPU sync for sampling (logit pull-back) |
| **aten::_local_scalar_dense** | 525 | 54.6 | 9.4% | Companion to aten::item (scalar materialization) |
| **aten::empty** | 3,788 | 27.6 | 4.7% | Tensor allocation overhead |

**Wait/Sync overhead** (CPU side, partially overlaps with NPU compute):
| Wait Type | Count | Total (ms) |
|-----------|-------|-----------|
| Notify_Wait | 26,867 | 1,937 |
| NOTIFY_WAIT_SQE | 25,479 | 1,681 |
| NOTIFY_WAIT | 4,193 | 1,129 |
| CAPTURE_WAIT | 283,329 | 856 |
| EVENT_WAIT | 819 | 799 |

### Optimization Priorities

| Priority | Fix | Expected Impact | Difficulty |
|----------|-----|----------------|------------|
| **P0** | Reduce aten::copy_ count (NPUGraph buffer copies) | TTFT -30~40% | Medium |
| **P0** | NPU-side sampling operator (avoid aten::item CPU sync) | TPOT -10~15% | High |
| **P1** | Fuse repeat_interleave into MoE kernel | TTFT -5~10% | Medium |
| **P2** | Reduce CAPTURE_WAIT count | TPOT -5% | Low |
| **P2** | HCCL communication (already small at ~1.5%) | <2% | Low |

### Communication Profile (EP AlltoAll)

For DP=2/TP=4/EP=8, total communication was only **75.2ms** (~1.5% of total), indicating EP AlltoAll is efficient:
- HcPreSinkhorn: 792 calls, 21.8ms
- AlltoAllV dequeue: 132 calls, 16.9ms
- HcPost: 792 calls, 14.1ms

---

## Ascend-Specific Crash Diagnosis

### Error pattern mapping

| Error | Meaning | Is root cause? |
|-------|---------|---------------|
| `ERR99999 UNKNOWN` (Device:-1, RankID:-1) | Ascend generic error, often masks OOM during graph capture | YES - Likely |
| `RuntimeError: Engine core initialization failed` + empty `Failed core proc(s): {}` | vLLM wrapper — "See root cause above" but root cause is often the ERR99999 | NO - Symptom |
| `TBE Subprocess "main process disappeared"` | TBE compilation subprocess lost main process — cascade failure | NO - Cascade |
| `ForkServerProcess ConnectionRefusedError` in `route.py:task_distribute` | Same cascade — TBE workers can't connect to dead manager | NO - Cascade |

### Typical crash timeline

```
Weight loading completes (logged)
  → ~30-50s silent gap (cudagraph capture / model compilation, nothing logged)
  → SharedFusedMoE check passes
  → ERR99999 UNKNOWN (Ascend底层失败)
  → RuntimeError "Engine core initialization failed"
  → TBE subprocess cascade failures (30+ errors)
  → ForkServerProcess ConnectionRefusedError cascade
```

The **47-second silent gap** between weight loading and SharedFusedMoE is the critical window — graph capture happens here with no logging. If it fails, Ascend returns ERR99999 instead of explicit OOM.

### Common fixes (priority order)

1. Lower `gpu_memory_utilization`: 0.90 → 0.85 or 0.80 (leave headroom for graph capture)
2. Change `cudagraph_mode`: `FULL_DECODE_ONLY` → `NO` (eliminate graph capture OOM risk)
3. Remove unknown env vars: `VLLM_ASCEND_ENABLE_FLASHCOMM1`, `VLLM_ASCEND_ENABLE_FUSED_MC2`, `VLLM_ASCEND_ENABLE_MLAPO`
4. Increase `VLLM_ENGINE_READY_TIMEOUT_S` (default may be too short for large models)
5. Lower `max_model_len` (reduces KV cache pre-allocation)

---

## Docker Bash Completion on Huawei Cloud EulerOS

Docker on HCE is often a static binary (not from rpm/yum), so completion files are missing.

```bash
# Download completion script from official source
curl -fsSL https://raw.githubusercontent.com/docker/docker-ce/master/components/cli/contrib/completion/bash/docker \
  -o /usr/share/bash-completion/completions/docker

# Add to ~/.bashrc for reliable loading (bash_completion.sh requires interactive shell)
if [ -f /usr/share/bash-completion/completions/docker ]; then
    source /usr/share/bash-completion/completions/docker
fi
```

**Why the .bashrc fallback?** `/etc/profile.d/bash_completion.sh` checks `PS1` is non-empty (interactive shell), so it won't load via non-interactive SSH. Adding to `.bashrc` ensures it works in all sessions.

---

## Key Paths Inside vLLM-Ascend Container

| Path | Description |
|------|-------------|
| `/usr/local/Ascend/cann-{ver}/tools/profiler/bin/msprof` | MindStudio Profiler CLI |
| `/usr/local/Ascend/ascend-toolkit/latest/bin/` | Ascend toolkit binaries |
| `/usr/local/Ascend/cann-{ver}/python/site-packages/torch_npu/profiler/` | torch_npu Python profiler |
| `/vllm-workspace/vllm/vllm/entrypoints/serve/profile/api_router.py` | vLLM profile API source |
| `/vllm-workspace/vllm/vllm/config/profiler.py` | ProfilerConfig definition |

## Resources

- vLLM-Ascend: https://github.com/vllm-project/vllm-ascend
- CANN docs: https://www.hiascend.com/document
- MindStudio Profiler: https://www.hiascend.com/mindstudio
