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
    
def get_sd_ngram_in_command(sd_ngram_num_speculative_tokens, sd_ngram_prompt_lookup_max):
    sd_ngram_block = ""
    if sd_ngram_num_speculative_tokens > 0 and sd_ngram_prompt_lookup_max > 0:
        sd_ngram_block = f"--speculative-config '{{\"method\": \"ngram\", \"num_speculative_tokens\": {sd_ngram_num_speculative_tokens}, \"prompt_lookup_max\": {sd_ngram_prompt_lookup_max}}}'"
    return sd_ngram_block

def get_num_scheduler_steps_in_command(num_scheduler_steps):
    if num_scheduler_steps > 0:
        return f"--num-scheduler-steps {num_scheduler_steps}"
    else:
        return ""