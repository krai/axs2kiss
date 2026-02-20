def get_dtype(quantization):
    if quantization == "fp8" or quantization == "awq":
        dtype = "bfloat16"
    else:
        dtype = "auto"
    return dtype

def get_kv_cache_dtype(quantization):
    if quantization == "fp8":
        kv_cache_dtype = "fp8"
    else:
        kv_cache_dtype = "auto"
    return kv_cache_dtype

def get_load_format(quantization):
    if quantization == "bitsandbytes":
        load_format = "bitsandbytes"
    else:
        load_format = "auto"
    return load_format

def get_vllm_flags(disable_custom_all_reduce, enforce_eager, enable_chunked_prefill, enable_prefix_caching):
    vllm_flags = ""
    if disable_custom_all_reduce:
        vllm_flags += " --disable-custom-all-reduce"
    if enforce_eager:
        vllm_flags += " --enforce-eager"
    if enable_chunked_prefill:
        vllm_flags += " --enable-chunked-prefill"
    if enable_prefix_caching:
        vllm_flags += " --enable-prefix-caching"
    return vllm_flags

def get_tunableop_block(tunableop):
    if tunableop:
        return "--env PYTORCH_TUNABLEOP_ENABLED=1"
    else:
        return ""
    
def get_vllm_attention_block(vllm_attention_backend, flashinfer_workspace_size):
    if vllm_attention_backend == "flashinfer":
        return f"--env VLLM_ATTENTION_BACKEND=FLASHINFER --env FLASHINFER_WORKSPACE_SIZE={flashinfer_workspace_size}"
    else:
        return ""
    
def get_aiter_block(aiter, aiter_env_dict):
    if aiter:
        aiter_block = ""
        for key, value in aiter_env_dict.items():
            aiter_block += f"--env {key}={value} "
        return aiter_block
    else:
        return ""

def get_triton_attn_block(use_triton_flash_attn):
    if use_triton_flash_attn == 0:
        return " --env VLLM_USE_TRITON_FLASH_ATTN=0"
    else:
        return ""
    
def get_nccl_block(disable_nccl_p2p, disable_nccl_shm):
    nccl_block = ""
    if disable_nccl_p2p > 0:
        nccl_block += " --env NCCL_P2P_DISABLE=1"
    if disable_nccl_shm > 0:
        nccl_block += " --env NCCL_SHM_DISABLE=1"
    return nccl_block
    
def get_enforce_eager(enforce_eager):
    return True if enforce_eager else False

def get_async_scheduling(async_scheduling):
    return True if async_scheduling else False

def get_extra_server_params(quantization, max_num_batched_tokens, max_model_len,
                            cuda_graph_sizes, max_cudagraph_capture_size, chat_template,
                            chat_template_path_in_container,
                            sd_ngram_num_speculative_tokens, sd_ngram_prompt_lookup_max,
                            cudagraph_mode, num_scheduler_steps, disable_log_requests,
                            max_seq_len_to_capture, disable_custom_all_reduce,
                            use_kv_cache_dtype, use_dtype, swap_space,
                            gpu_memory_utilization, max_num_seqs, block_size):
    extra_server_params = ""
    
    if disable_log_requests > 0:
        extra_server_params += " --disable-log-requests"
    if disable_custom_all_reduce > 0:
        extra_server_params += " --disable-custom-all-reduce"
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
    if use_kv_cache_dtype > 0:
        kv_cache_dtype = get_kv_cache_dtype(quantization)
        extra_server_params += f" --kv-cache-dtype {kv_cache_dtype}"
    if use_dtype > 0:
        dtype = get_dtype(quantization)
        extra_server_params += f" --dtype {dtype}"

    if chat_template:
        extra_server_params += f" --chat-template {chat_template_path_in_container}"
    
    if sd_ngram_num_speculative_tokens > 0 and sd_ngram_prompt_lookup_max > 0:
        extra_server_params += f" --speculative-config '{{\"method\": \"ngram\", \"num_speculative_tokens\": {sd_ngram_num_speculative_tokens}, \"prompt_lookup_max\": {sd_ngram_prompt_lookup_max}}}'"

    if cudagraph_mode != "UNSET":
        extra_server_params += f" --compilation-config '{{\"cudagraph_mode\":\"{cudagraph_mode}\"}}'"

    return extra_server_params