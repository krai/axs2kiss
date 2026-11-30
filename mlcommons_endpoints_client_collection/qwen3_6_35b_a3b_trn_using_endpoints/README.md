# MLPerf Endpoints - Qwen3.6-35B-A3B on Trainium2 (agentic inference)

The MLPerf Endpoints agentic benchmark for Qwen3.6-35B-A3B
([upstream example](https://github.com/mlcommons/endpoints/tree/main/examples/10_Agentic_Inference),
`qwen_agentic_benchmark.yaml` at endpoints commit `8b6069c`), with the vLLM server on one AWS Trainium2 device. The
defaults are the configuration of KRAI's MLPerf Endpoints v1.0 submission. A run starts the server, the SWE-bench
service when the accuracy phase is on, and the client, and stops them all afterwards.

## Inputs
Downloaded on first use and checked against pinned SHA-256 hashes before every run, unless given as paths:
- the MLPerf agentic inference dataset (613 trajectories), from MLCommons storage
  (`agentic_inference_dataset_recipe`); or `perf_dataset_dir` and `perf_dataset_path`;
- the client tokenizer of `Qwen/Qwen3.6-35B-A3B` at revision `995ad96`
  (`qwen3_6_35b_a3b_client_tokenizer_recipe`); or `tokenizer_path`;
- the checkpoint `Qwen/Qwen3.6-35B-A3B` at revision `995ad96eacd98c81ed38be0c5b274b04031597b0` for the server
  (`qwen3_6_35b_a3b_model_recipe`, about 70 GB); or `model_path`.

The client sends `served_model_name` (default `Qwen/Qwen3.6-35B-A3B`), the name the server serves the model under.
Sampling follows the reference YAML: temperature 1.0, top-k 20, top-p 0.95, presence penalty 1.5, up to 8,192 new
tokens, streaming, `preserve_thinking`.

## Server
The run starts [`vllm_qwen3_6_35b_a3b_trn_host_server`](../../vllm_collection/vllm_qwen3_6_35b_a3b_trn_host_server/README.md)
as a host process from a venv that loads vllm-neuron from [krai/vllm-neuron](https://github.com/krai/vllm-neuron)
branch `endpoints_1.0`. This task passes its server parameters on in the server query:

| Parameter | Default | Meaning |
|---|---|---|
| `server_venv` | required | the server venv (vllm-neuron checkout as an editable install, the queue overlay) |
| `vllm_neuron_src_path` | from the venv | the vllm-neuron checkout |
| `neuron_cache_dir` | required | compile caches; the first start of a configuration compiles into it |
| `tp` | 4 | tensor parallelism over the 4 logical NeuronCores of one device |
| `max_model_len` | 262144 | |
| `max_num_seqs` | 4 | running sequences |
| `seqs_buckets` | `[1, 2, 4]` | `seqs_buckets:=1:2:4` |
| `max_num_batched_tokens` | 1024 | also the prefill bucket |
| `gpu_memory_utilization` | 0.90 | |
| `block_size` | 128 | |
| `kv_cache_dtype` | `fp8` | FP8 KV cache, default (unit) scales |
| `kv_cap_fraction` | 0.27 | KV budget cap fraction (`VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`) |
| `prefix_caching` | `+` | |
| `decode_ctx_buckets` | `[16384, 65536, 131072]` | |
| `decode_interleave` | 1 | decode steps between prefill chunks |
| `fp8_experts` | 1 | FP8 E4M3 routed experts, weight-only, per output channel, quantized at load |
| `fp8_fused_decode` | 1 | FP8 experts decode through the fused `moe_block_tkg` |
| `moe_unfused_decode` | 0 | BF16 experts only: the unfused decode path |
| `sched_cache_aware` | `P5-600-3` | cache-aware order of the waiting queue; `0` turns it off |
| `language_model_only` | `-` | `+` adds `--language-model-only` |
| `vllm_cache_root`, `stop_grace_s`, `device_glob` | server defaults | passed on when given |

The server's own README lists the resulting command line and environment. The server start loads the compiled graphs
from `neuron_cache_dir`, or compiles them on the first start; the run waits up to `wait_for_server_timeout_s`
(3600 s). To use a server that is already up instead: `start_server-,server_host=<host>,server_port=<port>`.

## SWE-bench service
Points with the accuracy phase (`with_accuracy+`, the default) run the client with `--mode both`, which scores
SWE-bench (200 instances, `swebench_template` `qwen_tools`) through the upstream SWE-bench service. The run starts the
service before the client and stops it afterwards (`swebench_service_recipe`); it needs Docker on this node. With
`SWEBENCH_SERVICE_AUTH_TOKEN` exported, the service requires that token and the client sends it. To use a service you
run yourself: `start_swebench_service-,swebench_service_url=http://<host>:<port>`. A run with `with_accuracy-` scores
the inline accuracy only and does not start the service.

## Run a point
```
axs byquery endpoints_output,task=qwen3_6_35b_a3b,backend=trn,target_concurrency=<C>,\
server_venv=<venv>,neuron_cache_dir=<cache folder>,model_path=<checkpoint>,tokenizer_path=<checkpoint>,\
perf_dataset_dir=<dataset folder>,perf_dataset_path=<dataset folder>/mlperf_agentic_inference_dataset.jsonl,\
target_cohort=<cohort> , get_path
```
- Every point runs the server configuration above; only `target_concurrency` changes between points. KRAI's points
  ran at concurrency 4, 6, 8, 10, 16, 20 and 34.
- The performance phase issues the 613 trajectories once (`dataset_passes` 1). `max_duration_ms` defaults to
  129,600,000 (36 h), long enough for the whole pass at every concurrency; `turn_timeout_s` is 14400.
- Seeds: `base_mlcommons_endpoints_recipe` reads `seedset.yaml` of
  [endpoints_policies](https://github.com/mlcommons/endpoints_policies) at `policies_commit` and binds the seed set
  and its ruleset for `target_cohort` (or the first cohort at least 22 days after today); every run writes the
  binding to `seed_set.json` in the run folder. With `submission_name=<name>` the first point records the binding and
  later points of that submission reuse it.
- For a submission add `for_submission+,submission_name=<name>,system_desc_path=<system_desc.json>,shared_src=src,shared_docs=docs`.
  `point_info` (model precision, notes, KV cache, speculative decoding) is written from the settings of the run.
- The client's configuration is the run folder's `config.yaml`; the server's command line and environment are in
  `launch.json` next to its log.

Check the run folder without uploading anything: `axs byname register_run , run --entry_name=<run folder name>
--dry_run+`.
