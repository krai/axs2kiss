def get_kv_cache_dtype(quantization):
    if quantization == "fp8":
        kv_cache_dtype = "fp8"
    else:
        kv_cache_dtype = "auto"
    return kv_cache_dtype

def get_extra_server_params(backend, quantization, max_num_batched_tokens, max_model_len,
                            cuda_graph_sizes, max_cudagraph_capture_size, chat_template,
                            chat_template_path_in_container, enforce_eager,
                            sd_ngram_num_speculative_tokens, sd_ngram_prompt_lookup_max,
                            cudagraph_mode, num_scheduler_steps, disable_log_requests,
                            max_seq_len_to_capture, disable_custom_all_reduce,
                            use_kv_cache_dtype, swap_space, async_scheduling,
                            gpu_memory_utilization, max_num_seqs, block_size,
                            num_gpu_blocks_override):
    extra_server_params = ""
    
    if async_scheduling:
        extra_server_params += " --async-scheduling"
    if disable_log_requests:
        extra_server_params += " --disable-log-requests"
    if disable_custom_all_reduce:
        extra_server_params += " --disable-custom-all-reduce"
    if enforce_eager:
        extra_server_params += " --enforce-eager"

    if quantization != "None":
        extra_server_params += f" --quantization {quantization}"
    if max_num_batched_tokens > 0:
        extra_server_params += f" --max-num-batched-tokens {max_num_batched_tokens}"
    if max_model_len > 0:
        extra_server_params += f" --max-model-len {max_model_len}"
    if cuda_graph_sizes > 0:
        extra_server_params += f" --cuda-graph-sizes {cuda_graph_sizes}"
    if max_cudagraph_capture_size > 0:
        extra_server_params += f" --max-cudagraph-capture-size {max_cudagraph_capture_size}"
    if num_scheduler_steps > 0:
        extra_server_params += f" --num-scheduler-steps {num_scheduler_steps}"
    if max_seq_len_to_capture > 0:
        extra_server_params += f" --max-seq-len-to-capture {max_seq_len_to_capture}"
    if swap_space > 0:
        extra_server_params += f" --swap-space {swap_space}"
    if gpu_memory_utilization > 0:
        extra_server_params += f" --gpu-memory-utilization {gpu_memory_utilization}"
    if max_num_seqs > 0:
        extra_server_params += f" --max-num-seqs {max_num_seqs}"
    if block_size > 0:
        extra_server_params += f" --block-size {block_size}"
    if use_kv_cache_dtype:
        kv_cache_dtype = get_kv_cache_dtype(quantization)
        extra_server_params += f" --kv-cache-dtype {kv_cache_dtype}"
    if num_gpu_blocks_override > 0:
        extra_server_params += f" --num-gpu-blocks-override {num_gpu_blocks_override}"

    if chat_template:
        extra_server_params += f" --chat-template {chat_template_path_in_container}"
    
    if sd_ngram_num_speculative_tokens > 0 and sd_ngram_prompt_lookup_max > 0:
        extra_server_params += f" --speculative-config '{{\"method\": \"ngram\", \"num_speculative_tokens\": {sd_ngram_num_speculative_tokens}, \"prompt_lookup_max\": {sd_ngram_prompt_lookup_max}}}'"

    if cudagraph_mode != "UNSET":
        extra_server_params += f" --compilation-config '{{\"cudagraph_mode\":\"{cudagraph_mode}\"}}'"

    if backend == "trn":
        extra_server_params += " --additional-config='{\"override_neuron_config\":{\"enable_bucketing\":false}}'"

    return extra_server_params

def get_effective_dp(dp, dp_on_server):
    if dp_on_server:
        return dp
    else:
        return 1

def get_model_mount_dir(model_path):
    """The folder to mount for the model. A Hugging Face cache snapshot (.../models--org--name/snapshots/<revision>)
    holds links to ../../blobs, so the whole repository folder is mounted, at the same path, for them to resolve.
    """
    import os
    parts = os.path.normpath(model_path).split(os.sep)
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return os.sep.join(parts[:-2])
    return model_path
