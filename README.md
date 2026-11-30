# axs2kiss: MLPerf Endpoints v1.0, Qwen3.6-35B-A3B on AWS Trainium2

Automated [KRAI X](https://github.com/krai/axs) workflows that reproduce KRAI's MLPerf Endpoints v1.0 submission of
`Qwen/Qwen3.6-35B-A3B` (agentic inference) on one AWS Trainium2 device. A run starts the vLLM server as a host
process, the SWE-bench service when the accuracy phase is on, and the
[MLCommons Endpoints](https://github.com/mlcommons/endpoints) client, writes a submission-ready run folder, and stops
everything afterwards.

## The entries that reproduce the submission
- [`mlcommons_endpoints_client_collection/qwen3_6_35b_a3b_trn_using_endpoints`](mlcommons_endpoints_client_collection/qwen3_6_35b_a3b_trn_using_endpoints/README.md):
  the benchmark task (dataset, tokenizer, sampling, SWE-bench accuracy, run settings), selected by
  `endpoints_output,task=qwen3_6_35b_a3b,backend=trn`.
- [`vllm_collection/vllm_qwen3_6_35b_a3b_trn_host_server`](vllm_collection/vllm_qwen3_6_35b_a3b_trn_host_server/README.md):
  the vLLM server with the submission's configuration (FP8 routed experts with the fused FP8 decode, FP8 KV cache,
  TP 4, 4 running sequences, the cache-aware waiting-queue order), which the task starts.

The defaults of both are the configuration of the submitted points; only the concurrency changes between points.
The other entries are the shared parts they build on: the client, endpoint and server base recipes, the model,
tokenizer and dataset recipes, the SWE-bench service, and the run registration and submission helpers
(`register_run`, `submission_create`).

## What you need
- a trn2 instance (for example trn2.3xlarge) with the AWS Neuron DLAMI venv
  `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0` (vLLM 0.29.0, neuronx-cc 2.28);
- a server venv that loads vllm-neuron from [krai/vllm-neuron](https://github.com/krai/vllm-neuron), branch
  `endpoints_1.0`, as an editable install, with the cache-aware queue overlay. The build scripts and the overlay are in
  the submission's source package (`src/vllm/`);
- the checkpoint `Qwen/Qwen3.6-35B-A3B` at revision `995ad96eacd98c81ed38be0c5b274b04031597b0` (downloaded on first
  use if not given);
- Docker on the node for the SWE-bench service (points with the accuracy phase);
- network access on first use: the recipes fetch Python 3.12, the Endpoints client at a pinned commit, the dataset
  and the tokenizer.

## How to run
Import this repository into your **work_collection**:
```
axs byquery git_repo,collection,repo_name=axs2kiss,checkout=endpoints_1.0
```
Run one point:
```
axs byquery endpoints_output,task=qwen3_6_35b_a3b,backend=trn,target_concurrency=<C>,\
server_venv=<server venv>,neuron_cache_dir=<cache folder>,model_path=<checkpoint>,tokenizer_path=<checkpoint>,\
target_cohort=<cohort> , get_path
```
The task README lists every parameter, the accuracy phase, and what to add for a submission. The run folder holds
the client's `config.yaml` and results; the server's command line and environment are in `launch.json` next to the
server log in the server entry.

## License
Unless explicitly stated otherwise, the software in this repository is provided under the permissive
[MIT license](https://github.com/krai/axs2kiss/blob/endpoints_1.0/LICENSE.txt).

## Contact
Please contact [info@krai.ai](mailto:info@krai.ai) for any queries.
