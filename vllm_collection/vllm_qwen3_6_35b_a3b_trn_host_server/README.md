# vLLM server: Qwen3.6-35B-A3B on one Trainium2 device

This entry starts the vLLM server for `Qwen/Qwen3.6-35B-A3B` on one AWS Trainium2 device (for example
trn2.3xlarge) as a host process, without Docker. Its defaults are the server configuration of KRAI's MLPerf
Endpoints v1.0 submission. The benchmark task that drives it is
[`qwen3_6_35b_a3b_trn_using_endpoints`](../../mlcommons_endpoints_client_collection/qwen3_6_35b_a3b_trn_using_endpoints/README.md);
a run of that task starts and stops this server.

## Software
- vLLM 0.29.0 from the AWS Neuron DLAMI venv `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0`
  (neuronx-cc 2.28);
- vllm-neuron from [krai/vllm-neuron](https://github.com/krai/vllm-neuron), branch `krai_qwen3_6_35b_a3b_trn2`: the
  `gregnetau/vllm-neuron` branch `qwen3_5-mrv2` at `6673b79534b8eada06168c60ada1573674dab615` plus one KRAI commit
  (reasoning-parser fixes, FP8 routed experts quantized at load, fused FP8 MoE decode). `git diff 6673b795` of that
  checkout has the SHA-256 `c25c6bd01c16627aaf418d87e6303bb0916c00e572de211ae7841a2bc7782e39`;
- the cache-aware queue overlay, a Python module that a `.pth` line of the venv imports at start-up (SHA-256
  `7242e6cfd8cedbdaec2dbcbc01d62038adf2eeda8ad4b437aefeeb8c4827ebbc`). It does nothing unless
  `VLLM_NEURON_SCHED_CACHE_AWARE` is set, which this entry does.

The server venv is built from the stock DLAMI venv: a Python 3.12 venv with a `.pth` line that adds the stock venv's
site-packages, the vllm-neuron checkout installed in editable mode (`pip install -e`, so it comes first on
`sys.path`), a `vllm` launcher, and the overlay. The build scripts (they expect the base commit with the submission's
patch applied to the working tree) and the overlay are in the submission's source package (`src/vllm/`). The recipe
never installs anything.

## What the server runs
`<server_venv>/bin/vllm serve <model_path>` with these defaults:

| Option | Value | Query parameter (default) |
|---|---|---|
| `--enable-prefix-caching` | on | `prefix_caching` (`+`) |
| `--enable-auto-tool-choice` | on | |
| `--language-model-only` | off | `language_model_only` (`-`) |
| `--block-size` | 128 | `block_size` (128; 0 leaves it out) |
| `--served-model-name` | `Qwen/Qwen3.6-35B-A3B` | `served_model_name` |
| `--tensor-parallel-size` | 4 | `tp` (4) |
| `--max-model-len` | 262144 | `max_model_len` |
| `--max-num-seqs` | 4 | `max_num_seqs` |
| `--max-num-batched-tokens` | 1024 | `max_num_batched_tokens` (also the prefill bucket) |
| `--gpu-memory-utilization` | 0.90 | `gpu_memory_utilization` |
| `--kv-cache-dtype` | fp8 | `kv_cache_dtype` (`auto`, `fp8` or `bfloat16`) |
| `--optimization-level` | 2 | `optimization_level` |
| `--limit-mm-per-prompt` | `{"image":0,"video":0}` | |
| `--tool-call-parser`, `--reasoning-parser` | `qwen3_coder`, `qwen3` | |
| `--additional-config` | neuron config, below | |
| `--port` | 8000 | |

The neuron config (`--additional-config '{"neuron_config":{...}}'`):

| Key | Value | Query parameter (default) |
|---|---|---|
| `num_batched_tokens_buckets` | `[1024]` | `max_num_batched_tokens` |
| `num_seqs_buckets` | `[1,2,4]` | `seqs_buckets` (`seqs_buckets:=1:2:4`; its largest must equal `max_num_seqs`) |
| `decode_context_length_buckets` | `[16384,65536,131072]` | `decode_ctx_buckets` (`none` leaves it out) |
| `decode_steps_between_prefill_chunks` | 1 | `decode_interleave` (`none` leaves it out) |
| `quantization` | `fp8` | `fp8_experts` (1): FP8 E4M3 routed experts, weight-only, one scale per output channel, quantized at load from the BF16 checkpoint; 0 keeps BF16 experts |

The exported environment:

| Variable | Value | Query parameter (default) |
|---|---|---|
| `HF_HUB_OFFLINE`, `VLLM_USE_V2_MODEL_RUNNER`, `NEURON_SKIP_EFA_AFFINITY` | 1 | |
| `VLLM_NEURON_BACKEND` | `vllm_neuron` | |
| `NEURON_LIBTORCH_COMPILATION_TIMEOUT` | 3600 | |
| `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` | 0.27 | `kv_cap_fraction` (0.27, in (0.05, 0.40]): the KV pool per core is min(HBM x GMU - weights, HBM x GMU x fraction) |
| `NEURON_COMPILE_SERVICE_WORKERS` | 2 | |
| `VLLM_NEURON_QWEN3_5_MOE_FP8_FUSED_DECODE` | 1 | `fp8_fused_decode` (1): FP8 experts decode through the fused `moe_block_tkg` with their per-channel scales; needs `fp8_experts=1` |
| `VLLM_NEURON_QWEN3_5_MOE_UNFUSED_DECODE` | 0 | `moe_unfused_decode` (0): 1 sends BF16 experts through the unfused decode path; refused with `fp8_experts=1` |
| `VLLM_NEURON_SCHED_CACHE_AWARE` | `P5,600,3` | `sched_cache_aware` (`P5-600-3`; `0` turns it off): the waiting queue is ordered cached-first (the request with the largest cached part of its prompt first), and the oldest request waiting longer than 600 s is admitted at most once in every 3 admissions; only the order of admission changes |
| `TMPDIR`, `HF_HOME`, `XDG_CACHE_HOME`, `TORCHINDUCTOR_CACHE_DIR`, `NEURON_COMPILE_CACHE_URL`, `NKI_COMPILE_CACHE_URL`, `NKI_TRACE_CACHE_URL`, `TORCH_NEURONX_*` | folders under `neuron_cache_dir` | `neuron_cache_dir` (required) |
| `VLLM_CACHE_ROOT` | `<neuron_cache_dir>/vllm-qwen36/L<len>-s<seqs>-<fp8\|bf16>-<fused\|unfused>-kv<fraction>-<hash>` | `vllm_cache_root` overrides it |

The knobs are always exported, so a caller's environment cannot change the configuration; `PYTHONPATH` is not set.
`VLLM_CACHE_ROOT` is one folder per server configuration: the hash covers every setting, the fixed environment, the
model path and the vllm-neuron source, including GMU and prefix caching, which vLLM's own cache hash leaves out. The
folder records its configuration in `axs_cache_key.json`, and a start refuses a folder made for another one. The queue
order is not in the key: it changes no compiled graph.

## Site parameters
- `server_venv` (required): the venv described above.
- `vllm_neuron_src_path`: the vllm-neuron checkout; by default the folder that the venv's editable install names.
- `model_path`: the checkpoint `Qwen/Qwen3.6-35B-A3B` at revision `995ad96eacd98c81ed38be0c5b274b04031597b0`,
  unmodified (BF16).
- `neuron_cache_dir` (required): the folder for the compile caches. The first start of a configuration compiles the
  Neuron graphs into it; later starts load them.
- `server_path_extra` (default the stock DLAMI venv's `bin`): folders put on the server's `PATH` after
  `<server_venv>/bin`; the server finds the `neuronx-cc` executable there.
- `stop_grace_s` (120), `device_glob` (`/dev/neuron*`), `wait_for_server_timeout_s` (3600).

## Checks before the start
The folders exist; the venv loads `vllm_neuron` from the checkout as an editable install; the checkout descends from
`6673b795` and `git diff 6673b795` has the SHA-256 above (a checkout of `krai/vllm-neuron` `krai_qwen3_6_35b_a3b_trn2`, or the base
commit with the submission's patch applied and new files added with `git add -N`); `neuronx-cc` is on the server's
`PATH`; with the queue order on, a `.pth` file of the venv imports a module with the overlay's SHA-256; and the
configuration's `VLLM_CACHE_ROOT` holds this configuration's key. A failing check stops the run before anything starts.

## Usage
The benchmark task starts the server with the right query; see its README. The server alone:
```
axs byquery openai_server,inference_server=vllm,load_balancer=default,backend=trn,benchmark=mlperf_endpoints,\
model_name=qwen3.6-35b-a3b,server_runtime=host,model_path=<checkpoint>,server_venv=<venv>,\
neuron_cache_dir=<cache folder>,running_server+
axs byname <server entry> , get live_server_url
axs byname <server entry> , get stopped
```
The server log is `<server entry>/node_localhost_8000/server.log`, with `launch.json` (the argv, the environment and
the venv) next to it.
