"""The MLPerf Endpoints agentic benchmark for Qwen3.6-35B-A3B with the server on one Trainium2 device
(vllm_collection/vllm_qwen3_6_35b_a3b_trn_host_server)."""


def get_swebench_service_url(start_swebench_service, __entry__=None):
    """With start_swebench_service+ (the default) the run starts its own SWE-bench service, or reuses one
    that is up, and stops it after the client. Otherwise the URL must be given.
    """
    if not start_swebench_service:
        raise ValueError("with start_swebench_service- pass the service's address: swebench_service_url=http://<host>:<port>")
    return __entry__["swebench_service_entry"].get("live_service_url")


def stop_swebench_service(with_accuracy, start_swebench_service, __entry__=None):
    """After the client: stop the service this run started. Runs without the accuracy phase start none."""
    if not (with_accuracy and start_swebench_service):
        return "no SWE-bench service was started by this run"
    return __entry__["swebench_service_entry"].get("stopped")


def as_query_list(value):
    """A list as one query term value: [16384, 65536, 131072] -> 16384:65536:131072 (with key:=, since a value
    cannot hold commas)."""
    return ":".join(str(v) for v in value)


def get_trn_endpoint_query_extra_params(neuron_cache_dir, server_runtime, kv_cache_dtype, prefix_caching,
                                        seqs_buckets, decode_ctx_buckets, decode_interleave, language_model_only,
                                        served_model_name, vllm_cache_root, server_venv, vllm_neuron_src_path,
                                        stop_grace_s, device_glob, fp8_experts, moe_unfused_decode,
                                        fp8_fused_decode, kv_cap_fraction, sched_cache_aware):
    """The tags that select the Trainium2 server recipe, and its settings. The sizes that vllm_server_parameters
    names (max_model_len, max_num_seqs, max_num_batched_tokens, gpu_memory_utilization, block_size) travel in the
    common part of the endpoint query. UNSET: the server recipe's default. The server recipe checks the values."""
    params = [ "benchmark=mlperf_endpoints", "model_name=qwen3.6-35b-a3b", f"neuron_cache_dir={neuron_cache_dir}",
               f"server_runtime={server_runtime}", f"kv_cache_dtype={kv_cache_dtype}",
               "prefix_caching+" if prefix_caching else "prefix_caching-",
               f"decode_interleave={decode_interleave}",
               "language_model_only+" if language_model_only else "language_model_only-",
               f"served_model_name={served_model_name}" ]
    for name, value in (("seqs_buckets", seqs_buckets), ("decode_ctx_buckets", decode_ctx_buckets)):
        if value != "UNSET":
            params.append(f"{name}:={as_query_list(value)}" if isinstance(value, list) else f"{name}={value}")
    for name, value in (("vllm_cache_root", vllm_cache_root), ("server_venv", server_venv),
                        ("vllm_neuron_src_path", vllm_neuron_src_path), ("stop_grace_s", stop_grace_s),
                        ("device_glob", device_glob)):
        if value != "UNSET":
            params.append(f"{name}={value}")
    params += [ f"fp8_experts={int(fp8_experts)}", f"moe_unfused_decode={int(moe_unfused_decode)}",
                f"fp8_fused_decode={int(fp8_fused_decode)}", f"kv_cap_fraction={kv_cap_fraction}",
                f"sched_cache_aware={sched_cache_aware}" ]
    return ",".join(params)


def get_trn_point_info_server(kv_cache_dtype, max_num_seqs, max_model_len, prefix_caching, language_model_only,
                              fp8_experts, moe_unfused_decode, fp8_fused_decode, kv_cap_fraction, sched_cache_aware):
    """point.yaml's server fields (precision, notes, KV cache, speculative decoding), from the settings of this run."""
    kv = "fp8" if kv_cache_dtype == "fp8" else "bfloat16"
    if fp8_experts:
        weights = ("BF16 as published; the routed experts of the 40 backbone layers quantized at load to FP8 E4M3,"
                   " weight-only, one FP32 scale per output channel (amax/240), no calibration data; attention,"
                   " linear attention, router, shared expert and the MTP layer BF16")
        precision = "BF16, routed experts FP8 E4M3 (weight-only, per output channel)"
        decode = ("fused MoE decode (moe_block_tkg with FP8 weights and per-channel scales)" if fp8_fused_decode
                  else "unfused MoE decode (router, then moe_tkg with FP8 weights and per-channel scales)")
    else:
        weights = "BF16 as published, no weight transformation"
        precision = "BF16"
        decode = ("unfused MoE decode (router, then moe_tkg)" if moe_unfused_decode
                  else "fused MoE decode (moe_block_tkg)")
    notes = (f"Approved checkpoint Qwen/Qwen3.6-35B-A3B@995ad96, {weights}"
             + ("; text model only (--language-model-only)" if language_model_only else "")
             + ". Served by vLLM 0.29.0 with vllm-neuron from krai/vllm-neuron branch krai_qwen3_6_35b_a3b_trn2"
             + " (gregnetau/vllm-neuron qwen3_5-mrv2 6673b795 plus KRAI's changes), Model Runner V2, on one"
             + f" Trainium2 device, TP 4; max-model-len {max_model_len}, {max_num_seqs} sequence(s); {decode}.")
    if sched_cache_aware not in ("UNSET", "none", None, "", 0, "0"):
        notes += (f" Waiting-queue order: cache-aware policy {sched_cache_aware} (cached-first with an age bound;"
                  " order of admission only).")
    method = (f"vLLM paged KV cache, {kv}"
              + (" with default (unit) scales, no calibration" if kv == "fp8" else ", no compression")
              + f"; pool sized by --gpu-memory-utilization with VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION {kv_cap_fraction}"
              + "; prefix caching " + ("on" if prefix_caching else "off"))
    transformation = ("docs/calibration.adoc (FP8 routed experts quantised at load from the BF16 checkpoint,"
                      " weight-only, per-channel scales from the weights, no calibration data)" if fp8_experts
                      else "Not applicable")
    return {
        "link_to_model_transformation": transformation,
        "model_precision": precision,
        "model_notes": notes,
        "speculative_decoding": "none",
        "kv_cache": { "dtype": kv, "method": method },
    }


def merge_point_info(point_info_common, point_info_server):
    """point.yaml's model disclosure: the benchmark's fields (point_info_common) and the fields that describe the
    server that ran (point_info_server)."""
    overlap = set(point_info_common) & set(point_info_server)
    if overlap:
        raise ValueError(f"point_info_server repeats benchmark fields: {sorted(overlap)}")
    return { **point_info_common, **point_info_server }
