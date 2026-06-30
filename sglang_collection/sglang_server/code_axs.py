def get_flashinfer_mla_disable_ragged(attention_backend, flashinfer_mla_disable_ragged):
    return attention_backend == "flashinfer" and flashinfer_mla_disable_ragged

def get_disable_chunked_prefix_cache(attention_backend, disable_chunked_prefix_cache):
    return attention_backend == "fa3" and disable_chunked_prefix_cache

def get_extra_server_params(schedule_conservativeness, chunked_prefill_size,
                            mem_fraction_static, max_running_requests,
                            torch_compile_max_bs, schedule_policy,
                            max_total_tokens, max_prefill_tokens,
                            stream_interval, attention_backend, quantization):
    extra_server_params = ""

    if quantization and quantization != "None":
        extra_server_params = f"--quantization {quantization}"
    if schedule_conservativeness > 0:
        extra_server_params += f" --schedule-conservativeness {schedule_conservativeness}"
    if chunked_prefill_size > 0:
        extra_server_params += f" --chunked-prefill-size {chunked_prefill_size}"
    if mem_fraction_static > 0:
        extra_server_params += f" --mem-fraction-static {mem_fraction_static}"
    if max_running_requests > 0:
        extra_server_params += f" --max-running-requests {max_running_requests}"
    if torch_compile_max_bs > 0:
        extra_server_params += f" --torch-compile-max-bs {torch_compile_max_bs}"
    if schedule_policy != "UNSET":
        extra_server_params += f" --schedule-policy {schedule_policy}"
    if max_total_tokens > 0:
        extra_server_params += f" --max-total-tokens {max_total_tokens}"
    if max_prefill_tokens > 0:
        extra_server_params += f" --max-prefill-tokens {max_prefill_tokens}"
    if stream_interval > 0:
        extra_server_params += f" --stream-interval {stream_interval}"
    if attention_backend != "UNSET":
        extra_server_params += f" --attention-backend {attention_backend}"
    
    return extra_server_params

def get_effective_dp(dp, dp_on_server):
    if dp_on_server:
        return dp
    else:
        return 1