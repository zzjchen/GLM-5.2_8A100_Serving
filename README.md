# Serving GLM-5.2 with 8 A100 GPUs

Starting with a single eight-A100 server, no prior AI-infrastructure experience,
and a determination to synthesize high-quality data at scale, we set out to
serve [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) on the hardware available
to us. Drawing heavily on the open-source community, we built the reproducible
deployment documented here, retaining 99.75% of the matched OpenRouter control's
quality at 251.34 output tokens/s.

## Goal

Serve [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) on one node with
eight NVIDIA A100 80GB GPUs. The recipe combines an INT4 AWQ checkpoint, an
A100-compatible sparse-attention backend, and a pinned software environment.
Across the completed four-benchmark quality suite, it sustained 251.34 output
tokens/s at generation concurrency eight.

| Item | Project setting |
|---|---|
| Model | [Z.ai GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) (753B-parameter MoE) |
| Checkpoint | [cyankiwi/GLM-5.2-AWQ-INT4](https://huggingface.co/cyankiwi/GLM-5.2-AWQ-INT4) |
| Checkpoint revision | [`956f4d228e36c95f66a80058fe64b69af67360ca`](https://huggingface.co/cyankiwi/GLM-5.2-AWQ-INT4/tree/956f4d228e36c95f66a80058fe64b69af67360ca) |
| Weight precision | Asymmetric AWQ INT4, group size 32 |
| Hardware | 8× NVIDIA A100-SXM4-80GB on one node |
| Parallelism | Tensor parallelism 8 |
| Maximum context | 32,768 tokens |
| KV-cache precision | BF16 through vLLM `auto` |
| Serving engine | vLLM 0.23.0 with the local sm80 sparse-MLA integration |
| Matched quality | **99.75% macro-score retention versus the pinned OpenRouter FP8 control** |
| Evaluation throughput | **0.172s median TTFT; 251.34 output tok/s** |

> This is a 32k A100 serving recipe. It does not reproduce the model's native
maximum context, and it is not yet a hardened public-network deployment.

> The repository intentionally excludes model weights, datasets, credentials,
runtime logs, compilation caches, and evaluation outputs.

## Repository map

The project follows one path from reproducible environment to patched runtime,
serving, and evaluation:

```text
Environment locks + model weights
              │
              ▼
      A100 vLLM integration
              │
              ▼
      8-GPU OpenAI-compatible server
              │
              ├──► Serving-speed benchmark
              └──► 32k quality evaluation
```

| Stage | Main entry point | Purpose |
|:---|:---|:---|
| **1 · Environment** | [`environment/`](environment/) | Exact Conda artifacts and pinned Python packages. |
| | [`scripts/install_environment.sh`](scripts/install_environment.sh) | Install the validated runtime into the active `glm52-sm80` environment. |
| | [`scripts/create_environment.sh`](scripts/create_environment.sh) | Optional exact-prefix reconstruction for advanced use. |
| | [`scripts/download_model.sh`](scripts/download_model.sh) | Download the quantized checkpoint resumably. |
| | [`scripts/runtime_env.sh`](scripts/runtime_env.sh) | Shared optional Conda and CUDA/compiler setup for the public Bash entry points. |
| **2 · A100 compatibility** | [`patches/vllm-pr-38476/`](patches/vllm-pr-38476/) | Pinned [upstream patch](https://github.com/vllm-project/vllm/pull/38476), ported sparse-MLA files, tests, and Apache-2.0 license. |
| | [`scripts/apply_patch.py`](scripts/apply_patch.py) | Apply the vLLM 0.23.0 integration safely and idempotently. |
| | [`scripts/test_kernels.sh`](scripts/test_kernels.sh) | Validate the sparse-MLA and MQA-logits kernels on one A100. |
| **3 · Serve and measure** | [`scripts/serve_bench.sh`](scripts/serve_bench.sh) | Start the eight-GPU server and run the standard concurrency sweep. |
| | [`scripts/benchmark.py`](scripts/benchmark.py) | Measure streaming latency and wall-clock throughput through the OpenAI-compatible API. |
| **4 · Quality evaluation** | [`evaluation/glm52_eval/`](evaluation/glm52_eval/) | Deterministic manifest, bounded generation, scoring, and reporting stages. |
| | [`evaluation/configs/`](evaluation/configs/) | Public protocol template and ignored site-local configurations. |
| | [`evaluation/run_generation.sh`](evaluation/run_generation.sh) | Run the four-benchmark self-served core with one model load. |
| | [`evaluation/run_control.sh`](evaluation/run_control.sh) | Reuse sealed manifests for the three-benchmark OpenRouter control. |
| | [`evaluation/run_postprocess.sh`](evaluation/run_postprocess.sh) | Score, judge, and consolidate completed generations after GPU generation exits. |
| | [`evaluation/tests/`](evaluation/tests/) | CPU tests for evaluation integrity and resumability. |

Generated or private material has a predictable local home but is excluded by
`.gitignore`: `model/`, `datasets/`, `runs/`, `logs/`, caches, credentials, and
`internal-notes/`.

## Setup

### 1. Requirements

The validated system used the following hardware and software:

| Requirement | Validated value |
|---|---|
| GPU node | 8× A100-SXM4-80GB, compute capability 8.0 |
| Aggregate GPU memory | 640 GB |
| Checkpoint storage | At least 500 GB free; the 83 weight shards total about 474.19 GB |
| Host platform | Linux x86-64, glibc 2.28 |
| Python | 3.11.15 |
| NVIDIA driver | 590.48.01 on the validated host |
| CUDA toolchain | CUDA 13.0 |
| Host compiler | GCC 12.2, including MPFR/GMP/MPC runtime libraries for Triton JIT |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.12.1 |
| Triton | 3.6.0 |
| vLLM | 0.23.0 plus the local sm80 integration |
| Execution | Standard Bash on a host where the required GPUs are already visible |

GPU verification requires a driver compatible with the selected PyTorch/CUDA
build. CPU-only hosts can inspect files and create manifests, but cannot
validate the runtime.

### 2. Install the environment and checkpoint

Create a named Conda environment and install the validated runtime from the
repository root:

```bash
conda create --name glm52-sm80 python=3.11.15 pip -y
conda activate glm52-sm80
bash scripts/install_environment.sh
```

The installer reads `environment/pip-linux-x86_64.lock`, downloads and verifies
the vLLM wheel, applies the sm80 integration, and runs the non-GPU environment
checks.

With that environment still active, download the checkpoint:

```bash
# The helper defaults to the third-party hf-mirror.com endpoint.
# Use the official Hub when it is reachable:
export HF_ENDPOINT=https://huggingface.co

# Override any of these values as needed:
# MODEL_REVISION=956f4d228e36c95f66a80058fe64b69af67360ca \
# MODEL_PATH=/absolute/path/to/model \
# DOWNLOAD_LOG=/absolute/path/to/download.log \
#   bash scripts/download_model.sh
bash scripts/download_model.sh
```

The helper resumably downloads
[`cyankiwi/GLM-5.2-AWQ-INT4`](https://huggingface.co/cyankiwi/GLM-5.2-AWQ-INT4)
at the validated commit
[`956f4d228e36c95f66a80058fe64b69af67360ca`](https://huggingface.co/cyankiwi/GLM-5.2-AWQ-INT4/tree/956f4d228e36c95f66a80058fe64b69af67360ca)
into `model/`. It defaults to the third-party `hf-mirror.com` endpoint, disables
Xet, uses eight workers, and restarts if no bytes arrive for ten minutes.

You may instead use `hf download` directly. Review the checkpoint model card
and license before use. The optional MTP weights are present in the checkpoint,
but this serving configuration does not enable speculative decoding.

### 3. Reproducibility notes

The named-environment installer uses official PyPI by default and accepts
`PIP_INDEX_URL` as an optional site-local override. The complete pinned Python
package set is recorded in `environment/pip-linux-x86_64.lock`.

The exact Conda base from the validated host is also recorded in
`environment/conda-linux-64.public.lock`, using explicit URLs from Anaconda's
public `pkgs/main` repository. Reconstructing that base into an absolute prefix
is an advanced alternative, not required for the normal named-environment
workflow:

```bash
# Optional: exact prefix reconstruction. The target path must not exist.
#
# GLM52_CONDA=/absolute/path/to/conda \
#   bash scripts/create_environment.sh /absolute/new/prefix/glm52-sm80
```

The vLLM wheel is verified separately because it is the central binary
artifact:

| Artifact | Pinned value |
|---|---|
| Wheel | `vllm-0.23.0-2-cp38-abi3-manylinux_2_28_x86_64.whl` |
| Version | vLLM 0.23.0 |
| SHA-256 | `872aeb7c36a1ea942216af067ce870ffdf960804e829367e1b4eb36d4831c03c` |

The environment deliberately contains three dependency exceptions:

- FlashInfer is absent because this deployment uses the Triton attention path;
- llguidance 1.6.1 is retained because newer available wheels require a newer
  glibc than the validated host;
- xgrammar's Transformers constraint conflicts with the Transformers 5 model
  implementation required by GLM-5.2.

Guided decoding through llguidance or XGrammar is outside the validated service
contract, so `pip check` is not expected to be clean. Do not resolve these
exceptions by downgrading Transformers or blindly upgrading the locked
environment.

### 4. Reapply the vLLM integration

The installer applies the integration automatically. If vLLM is reinstalled
later, activate the environment and reapply it explicitly:

```bash
conda activate glm52-sm80
python scripts/apply_patch.py
```

The patcher targets the active Python environment by default. It is idempotent,
preserves unrelated vLLM changes, checks the expected vLLM layout, and verifies
that every modified Python module parses.

### 5. Configure the host

The public entry points are ordinary Bash scripts. Configure these host-specific
inputs before running them:

- `CUDA_VISIBLE_DEVICES` or the equivalent GPU-isolation mechanism;
- CUDA, GCC, MPFR, GMP, and MPC locations when they are not already on the
  standard executable and library paths;
- an activated `glm52-sm80` Conda environment;
- model and output storage paths;
- network exposure and access control.

The main runtime overrides are:

| Variable | Purpose | Default |
|---|---|---|
| `PROJECT_ROOT` | Repository root visible to the runtime host | Inferred from the script location |
| `MODEL_PATH` | Local checkpoint directory | `$PROJECT_ROOT/model` |
| `CONDA_SH`, `CONDA_ENV` | Optional activation for noninteractive jobs | Unset; prefer `conda activate glm52-sm80` |
| `CUDA_HOME` | CUDA toolkit used by Triton | Uses the current environment when unset |
| `GCC_ROOT` | GCC toolchain root | Uses the current environment when unset |
| `MAX_MODEL_LEN` | Service context ceiling | `32768` |
| `GPU_UTIL` | vLLM memory-utilization target | `0.90` |
| `MAX_NUM_SEQS` | Maximum running sequences | `32` |
| `PORT` | HTTP port | `39928` |

Command-line options override corresponding environment defaults, and output
directories are created safely.

## Deploy and benchmark

### 1. Validate the A100 kernels

Run the sparse-MLA and MQA-logits tests on one A100 before loading the full
checkpoint:

```bash
conda activate glm52-sm80
bash scripts/test_kernels.sh
```

This verifies that DeepGEMM is rejected on sm80, confirms
`TRITON_MLA_SPARSE` registration, imports the new Triton kernels, and runs the
ported upstream kernel tests.

### 2. Start the service

After activating the environment on a host with eight visible A100 GPUs:

```bash
conda activate glm52-sm80
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1

vllm serve model \
  --served-model-name GLM-5.2-AWQ-INT4 \
  --tensor-parallel-size 8 \
  --disable-custom-all-reduce \
  --attention-backend TRITON_MLA_SPARSE \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --kv-cache-dtype auto \
  --no-async-scheduling \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port 39928
```

The endpoint has no application authentication in this recipe and therefore
binds to loopback. Do not expose it directly to an untrusted network.

Basic service checks:

```bash
curl http://127.0.0.1:39928/health
curl http://127.0.0.1:39928/v1/models
```

### 3. Benchmark serving

The included script starts the server, waits for readiness, performs a coherence
request, runs the concurrency sweep, saves machine-readable results, and shuts
the server down:

```bash
conda activate glm52-sm80
bash scripts/serve_bench.sh
```

Override the service or sweep without editing the script:

```bash
bash scripts/serve_bench.sh \
  --model model \
  --max-model-len 24576 \
  --gpu-util 0.90 \
  --max-num-seqs 32 \
  --concurrency "1 8 32"
```

The standard speed test uses a 512-token prompt, exactly 128 greedily generated
tokens, streaming `/v1/completions`, and concurrency 1, 2, 4, 8, 16, 32, and
64. This follows the workload used by
[@timinar's eight-A100 reproduction](https://gist.github.com/timinar/c8d2eca4e2ea7d11db57a1e6e62d06a2)
while recording additional wall-clock metrics.

#### Measured results

The validated 32k baseline completed all 127 requests without an API error or
timeout. Each row is one batch at the stated client concurrency.

| Concurrent requests | Successful requests | p50 TTFT | p95 TTFT | p50 request latency | Summed stream decode tok/s | Wall output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 0.073s | 0.073s | 2.782s | 47.3 | 46.0 | 230.1 |
| 2 | 2/2 | 0.670s | 1.207s | 4.196s | 74.7 | 60.9 | 304.3 |
| 4 | 4/4 | 0.769s | 0.770s | 3.970s | 153.1 | 128.9 | 644.6 |
| 8 | 8/8 | 1.098s | 1.100s | 4.381s | 308.1 | 233.6 | 1,168.1 |
| 16 | 16/16 | 0.981s | 0.984s | 4.583s | 561.6 | 446.4 | 2,232.0 |
| 32 | 32/32 | 0.688s | 0.694s | 6.783s | 670.1 | **603.0** | **3,015.1** |
| 64 | 64/64 | 3.794s | 7.488s | 10.209s | 1,331.7 | 602.8 | 3,013.8 |

Actual output capacity saturated at about 603 tok/s at concurrency 32. At
concurrency 64, 32 requests ran while 32 waited: wall throughput stayed flat
and p50 TTFT increased, while the summed stream metric misleadingly doubled
because it excludes each request's pre-token queueing time.

Interpret the reported rates carefully:

- **Wall output tok/s** is all generated tokens divided by batch wall time. It
  is the primary service-capacity metric.
- **Total tok/s** includes prompt and generated tokens divided by batch wall
  time. It changes substantially with prompt length and prefix-cache reuse.
- **Summed stream decode tok/s** sums each request's post-first-token decode
  rate. It matches the earlier comparison methodology but excludes pre-token
  queueing and can exceed real wall-clock capacity.

The standard benchmark repeats one prompt and therefore benefits from prefix
cache reuse. Add unrelated-prompt and long-context workloads before using its
numbers for production capacity planning.

### 4. Evaluate quality

#### Evaluation settings

The evaluation harness communicates only through an OpenAI-compatible API. It
separates deterministic manifest creation, local generation, scoring, and
reporting so long runs are resumable and external judge latency does not occupy
the GPU node.

##### Model and control settings

We compare the self-served model with the
[official GLM-5.2 results](https://z.ai/blog/glm-5.2) and a completed
[OpenRouter control](https://openrouter.ai/z-ai/glm-5.2) routed to Z.AI. The
control uses the same 32k context limit, completion budgets, sampling settings,
and scorers as the local deployment.

The matched control covers AIME, HMMT, and GPQA-Diamond. It reuses the sealed
self-served manifests byte-for-byte, preserving prompts, seeds, token limits,
sampling, scorers, and fixed-incorrect treatment of cap hits. HLE remains part
of the self-served core and is reported separately against its official
reference; its API control is deferred. Dashes below mean deferred or
unreported, not zero.

All 2,610 control responses validated as Z.AI FP8 with fallbacks disabled.
OpenRouter returned the accepted dated alias `z-ai/glm-5.2-20260616` for the
pinned `z-ai/glm-5.2` route. Z.AI does not advertise seed support, so requests
still forward each frozen seed with `require_parameters: false`; provider-side
seed determinism is not claimed. The HLE control was deferred because of API
cost.

| Setting | Ours@32K context<br>Served AWQ INT4 GLM-5.2 | OpenRouter@32K context<br>FP8 GLM-5.2 | Original GLM-5.2<br>[Official Reported Results](https://z.ai/blog/glm-5.2) |
|:---|:---:|:---:|:---:|
| **Weights** | [`cyankiwi/GLM-5.2-AWQ-INT4`](https://huggingface.co/cyankiwi/GLM-5.2-AWQ-INT4) | Official | Official |
| **Serving hardware / engine** | 8× A100 80GB; patched vLLM 0.23.0 | - | - |
| **Total context limit** | 32,768 | 32,768 | 1,000,000 |
| **Safety margin** | 512 tokens | 512 tokens | - |
| **Reasoning completion ceiling** | 28,000 | 28,000 | 163,840 |
| **Reasoning effort** | `high` | `high` | - |
| **AIME/HMMT/GPQA/HLE sampling** | `temperature=1.0`, `top_p=0.95` | `temperature=1.0`, `top_p=0.95` | `temperature=1.0`, `top_p=0.95` |
| **AIME/HMMT judge** | DeepSeek V4 Pro, `high` | DeepSeek V4 Pro, `high` | GPT-5.5, `medium` |
| **HLE judge** | DeepSeek V4 Pro, `high` | Deferred | - |
| **GPQA scorer** | Exact choice | Exact choice | - |

##### Benchmark protocol

For benchmarks with fewer than 500 unique questions, we report mean@10. For
larger benchmarks, we report acc@1.

| Benchmark | Requests | Metric | GLM concurrency | Completion ceiling |
|---|---:|---|---:|---:|
| [AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026) | 300 | mean@10 | 8 | 28k |
| [HMMT February 2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026) | 330 | mean@10 | 8 | 28k |
| [GPQA-Diamond](https://github.com/idavidrein/gpqa) | 1,980 | mean@10 | 8 | 28k |
| [HLE, text-only](https://github.com/centerforaisafety/hle) | 2,158 | acc@1 | 8 | dynamic, at most 28k |

Every request is constrained by:

```text
min(task ceiling, 32768 - rendered prompt tokens - 512)
```

Prompts are never silently truncated. We use `high` reasoning effort because
`max` hits the completion ceiling too often under a 32k total-context limit.

#### Evaluation results

A completion-cap hit reaches its computed completion/context budget and is
conservatively scored incorrect.

##### Quality and cap-hit results

The self-served macro score is within 0.21 percentage points of the matched FP8
control. Comparisons with the official results are not isolated quantization
measurements because context ceilings and judging protocols differ; cap-hit
rates show that the 32k completion budget is a material constraint.

| Benchmark   | Ours@32K context<br>Served AWQ INT4 GLM-5.2 | OpenRouter@32K context<br>FP8 GLM-5.2 | Original GLM-5.2<br>[Official Reported Results](https://z.ai/blog/glm-5.2) |
|:---|:---:|:---:|:---:|
| **Measurement status** | **COMPLETE 4/4** | **COMPLETE 3/3** | Published headline results |
| **AIME 2026** | 90.00% | 90.67% | 99.20% |
| ↳ cap hit\% | 8.67% (26/300) | 9.33% (28/300) | — |
| **HMMT February 2026** | 73.94% | 73.03% | 92.50% |
| ↳ cap hit\% | 26.06% (86/330) | 26.97% (89/330) | — |
| **GPQA-Diamond** | 82.58% | 83.43% | 91.20% |
| ↳ cap hit\% | 11.92% (236/1,980) | 8.94% (177/1,980) | — |
| **Average, three matched benchmarks** | 82.17% | 82.38% | 94.30% |
| **Self-served retention vs matched FP8 control** | 99.75% | 100% | — |
| **Matched score retention vs official references** | 87.14% | 87.36% | 100% |
| **HLE text-only** | 22.24% | Deferred | 40.50% |
| ↳ cap hit\% | 44.07% (951/2,158) | — | — |
| **HLE score retention vs official reference** | 54.92% | — | 100% |
| **Matched completion-cap hit ratio** | 13.33% (348/2,610) | 11.26% (294/2,610) | — |
| **Four-benchmark core completion-cap hit ratio** | 27.24% (1,299/4,768) | — | — |

##### Evaluation throughput

These completed figures pool all 4,768 requests from the four-benchmark
self-served core. This diverse evaluation workload may be more representative
than the repeated-prompt
[serving benchmark](#3-benchmark-serving).

| Statistic | Result |
|:---|---:|
| **First-token latency / TTFT (p50 / p95)** | 0.172s / 1.291s |
| **Output throughput** | 251.34 tok/s |

Latency means the time from request submission until its first output token
arrives. Throughput is all generated tokens divided by active generation wall
time at the configured concurrency of eight.

#### Reproduce our self-served results

Run the following commands from the repository root after installing the
validated `glm52-sm80` environment and downloading the model into `model/`.
The generation stage builds deterministic manifests, starts the local server,
and runs the four required benchmarks with one model load.

##### Step 1. Prepare the configuration and datasets

```bash
conda activate glm52-sm80
```

Prepare a local configuration:

```bash
cp evaluation/configs/glm52_awq_32k_high.example.yaml \
  evaluation/configs/glm52_awq_32k_high.local.yaml
```

Download and normalize the pinned datasets. HLE is gated: first accept the
[HLE dataset terms](https://huggingface.co/datasets/cais/hle), then authenticate
the local Hugging Face client if needed:

```bash
hf auth login

python -m evaluation.glm52_eval.data download \
  --root datasets/glm52-evals/v1 --include-hle

python -m pip install --target /tmp/glm52-eval-prepare \
  -r evaluation/requirements-prepare.txt
PYTHONPATH=/tmp/glm52-eval-prepare:. \
  python -m evaluation.glm52_eval.data prepare \
  --root datasets/glm52-evals/v1
```

##### Step 2. Generate the complete suite with one model load

```bash
conda activate glm52-sm80
bash evaluation/run_generation.sh \
  --run-dir "$PWD/runs/glm52-awq-32k" \
  --config evaluation/configs/glm52_awq_32k_high.local.yaml \
  --model "$PWD/model"
```

The wrapper is safely resumable with the same run directory: it verifies the
frozen manifests and skips request IDs whose successful outputs are already
durable.

##### Step 3. Score and build the reports

After generation stops the local server and releases its GPU resources, run
exact scoring and any configured external judges from a CPU host. Judge
credentials must be supplied through the environment and must never be written
into the configuration or repository:

```bash
conda activate glm52-sm80
read -rsp 'OpenRouter API key: ' OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY
RUN_DIR="$PWD/runs/glm52-awq-32k" \
EVAL_CONFIG="$PWD/evaluation/configs/glm52_awq_32k_high.local.yaml" \
  bash evaluation/run_postprocess.sh
unset OPENROUTER_API_KEY
```

The wrapper preflights and resolves judge credentials only for selected
benchmarks whose score metadata is not yet complete. Once judge-scored
artifacts are complete, their integrity checks and reports can be reproduced
offline without the API key. Score metadata and new score rows carry a
secret-free protocol fingerprint binding the scorer, grader prompt/version,
judge route and model, reasoning effort, temperature, and judge completion
ceiling; resumability refuses to mix a changed protocol into an existing
artifact. The core order scores AIME, HMMT, and GPQA first and leaves HLE—the
largest judge workload—as the final priority.

##### Step 4. Generate and report the matched OpenRouter control

The control wrapper copies the three sealed manifests into a distinct run
directory without changing their JSONL bytes. Its config pins
`z-ai/glm-5.2`, allows only provider `z-ai`, filters to FP8, and disables
fallbacks. Every successful response must report the expected model and
provider before it can be retained or resumed. This is a direct CPU-host/API
workflow and does not require Slurm; it can run concurrently while the local
GLM server is generating another benchmark.

```bash
conda activate glm52-sm80
read -rsp 'OpenRouter API key: ' OPENROUTER_API_KEY
echo
export OPENROUTER_API_KEY

bash evaluation/run_control.sh \
  --source-run-dir "$PWD/runs/glm52-awq-32k" \
  --run-dir "$PWD/runs/glm52-openrouter-fp8-control" \
  --config evaluation/configs/glm52_openrouter_control_32k.example.yaml

RUN_DIR="$PWD/runs/glm52-openrouter-fp8-control" \
EVAL_CONFIG="$PWD/evaluation/configs/glm52_openrouter_control_32k.example.yaml" \
  bash evaluation/run_postprocess.sh
unset OPENROUTER_API_KEY
```

The control aggregate is complete only at `COMPLETE 3/3`. Quantization and
infrastructure comparisons use those three matched benchmarks; HLE stays in
the self-served `COMPLETE 4/4` aggregate and is compared with its official
text-only reference.

## Key deployment modifications

The deployment combines public packages, model weights, and upstream patches
with the following A100-specific integration and runtime choices.

### 1. A100 sparse-MLA support

Stock vLLM 0.23.0 cannot execute the required GLM-5.2 sparse-attention path on
sm80. The starting point for this project is
[vLLM PR #38476](https://github.com/vllm-project/vllm/pull/38476) by
[@haosdent](https://github.com/haosdent), motivated by vLLM issues
[#35021](https://github.com/vllm-project/vllm/issues/35021) and
[#38006](https://github.com/vllm-project/vllm/issues/38006).

That upstream work contributes the pure-Triton `TRITON_MLA_SPARSE` backend,
Triton MQA-logits kernels, and device-aware dispatch away from unavailable
DeepGEMM kernels on A100.

The local snapshot is pinned to upstream commit
[`3740c02bb1223d37823593664ae3eafa397b9937`](https://github.com/vllm-project/vllm/pull/38476/commits/3740c02bb1223d37823593664ae3eafa397b9937)
and patch SHA-256
`dbbeddcd58d53a3719b56611c91f56f5006afc6ecdb5c7a76ed0f16f37f04cf0`.
The PR remains open; treat this as an out-of-tree snapshot rather than merged
vLLM support.

> **Known issue:** the bundled paged-MQA kernel predates
> [vLLM commit `5201cdf`](https://github.com/vllm-project/vllm/commit/5201cdf459),
> which casts a KV-pool block index to int64 to prevent address overflow and
> possible silent logit corruption. Apply and test that fix before production
> use or publishing this repository as a ready-to-use deployment.

### 2. Local vLLM 0.23.0 integration

This repository adds an idempotent integration layer for the precompiled vLLM
wheel rather than rebuilding vLLM's CUDA extension. It:

- installs the new backend and kernel modules;
- preserves vLLM 0.23.0's unrelated XPU dispatch changes;
- registers the backend through the vLLM 0.23.0 interfaces;
- replaces import-based `has_deep_gemm()` checks with the device-aware
  `is_deep_gemm_supported()` where the MLA metadata builder also needs it;
- validates the expected source layout and Python syntax before returning.

This distinction matters on A100: DeepGEMM can import successfully while its
kernels remain unsupported on the actual GPU.

### 3. Runtime stability settings

The validated service also requires several operational choices:

- `--disable-custom-all-reduce` selects PyNCCL because vLLM's custom A100
  all-reduce failed during graph profiling on the validated node;
- `VLLM_USE_FLASHINFER_SAMPLER=0` prevents opportunistic imports of an
  unavailable, unused FlashInfer sampler;
- `--attention-backend TRITON_MLA_SPARSE` selects the intended backend through
  vLLM's supported command-line interface;
- BF16 KV cache, a 32,768-token context ceiling, and 90% memory utilization
  leave space for weights, runtime state, KV cache, and CUDA graphs;
- asynchronous scheduling is disabled on the validated path.

## Future directions

1. Strengthen correctness, numerical-stability, and recovery tests.
2. Compare quantization methods against matched full-precision or FP8 controls.
3. Extend useful context toward 128k while measuring quality, memory, latency,
   and throughput.
4. Tune A100 sparse-MLA, MQA-logits, and MoE paths; evaluate MTP speculative
   decoding; and track equivalent upstream vLLM support.

Performance changes should be accompanied by the exact software revision,
server command, hardware topology, workload definition, wall-clock throughput,
latency distribution, memory use, error rate, and quality-regression results.

## Acknowledgements

This project builds on substantial work by others:

- The [Z.ai GLM-5.2 team](https://huggingface.co/zai-org/GLM-5.2) for the model,
  tokenizer, and original weights.
- [cyankiwi](https://huggingface.co/cyankiwi) for the AWQ-INT4 checkpoint used
  by this deployment.
- [@haosdent](https://github.com/haosdent) and the contributors and reviewers
  of [vLLM PR #38476](https://github.com/vllm-project/vllm/pull/38476) for the
  A100-compatible sparse-MLA implementation.
- [@timinar](https://github.com/timinar) for the
  [independent eight-A100 reproduction and benchmark recipe](https://gist.github.com/timinar/c8d2eca4e2ea7d11db57a1e6e62d06a2)
  that motivated and informed this reproduction.
- [OpenAI simple-evals](https://github.com/openai/simple-evals) for compact
  evaluator and grading reference implementations.
- The HLE, MathArena, GPQA, MMLU-Pro, and Google SimpleQA Verified authors for
  the datasets and evaluation protocols linked above.

The pinned vLLM snapshot retains its Apache-2.0 notices and license in
`patches/vllm-pr-38476/LICENSE`. Adapted simple-evals material retains its MIT
notice in `evaluation/third_party/simple-evals-LICENSE`. No affiliation with
or endorsement by any upstream project is implied.

## License

This project's original code and documentation are licensed under the
[Apache License 2.0](LICENSE). Third-party materials retain their respective
licenses and notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Model weights and benchmark datasets are external artifacts and remain
governed by the terms published by their respective authors and distributors.
