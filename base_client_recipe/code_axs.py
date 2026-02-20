import hashlib
import math

def get_hash(__query):
    # Generate a 8-character hash of the input string
    hash_object = f"{__query}"
    hash_value = hashlib.sha256(hash_object.encode()).hexdigest()[:8]
    return hash_value

def get_hash_block(start_server, __query):
    if start_server:
        hash = get_hash(__query)
        return f"hash={hash}"
    else:
        return ""

def get_node_info(node_hosts):
    if len(node_hosts) > 0:
        node_hosts = [str(i) for i in node_hosts]
        return ",node_hosts:=" + ":".join(node_hosts)
    else:
        return ""

def get_server_docker_image(start_server, inference_server, backend):
    if not start_server:
        return None
    if inference_server == "vllm":
        if backend == "cuda":
            return "vllm/vllm-openai"
        elif backend == "rocm":
            return "rocm/vllm"
    elif inference_server == "sglang":
        return "lmsysorg/sglang"
    elif inference_server == "nim":
        if backend == "cuda":
            return "nvcr.io/nim/meta/llama-3.1-70b-instruct"
    elif inference_server == "trtllm":
        if backend == "cuda":
            return "nvcr.io/nvidia/tensorrt-llm/release"
    else:
        raise ValueError(f"Cannot determine a server docker container image name for inference_server={inference_server} and backend={backend}.")

def get_server_docker_image_tag(start_server, inference_server, backend):
    if not start_server:
        return None
    if inference_server == "vllm":
        if backend == "cuda":
            return "v0.11.0"
        elif backend == "rocm":
            return "rocm6.4.1_vllm_0.9.1_20250715"
    elif inference_server == "sglang":
        if backend == "cuda":
            return "v0.4.9.post2-cu126"
        if backend == "rocm":
            return "v0.4.9.post2-rocm630"
    elif inference_server == "nim":
        if backend == "cuda":
            return "latest"
    elif inference_server == "trtllm":
        if backend == "cuda":
            return "1.0.0rc3"
    else:
        raise ValueError(f"Cannot determine a server docker container image tag for inference_server={inference_server} and backend={backend}.")
    
def get_node_hosts_block(node_hosts):
    node_hosts_block = "node_hosts:="
    for node_host in node_hosts:
        node_hosts_block += f"{node_host}:"
    node_hosts_block = node_hosts_block[:-1]
    return node_hosts_block

def get_boolean_flag_block(name, value):
    flag_value_block = ""
    if value:
        flag_value_block = f"{name}+"
    else:
        flag_value_block = f"{name}-"
    return flag_value_block

def get_endpoint_query(endpoint_query_common_params, endpoint_query_inference_server_params):
    endpoint_params = endpoint_query_common_params + endpoint_query_inference_server_params
    endpoint_query_list = []
    for item in endpoint_params:
        if isinstance(item, list) and len(item) == 2:
            endpoint_query_list.append(f"{item[0]}={item[1]}")
        elif isinstance(item, str):
            endpoint_query_list.append(str(item))
    return ",".join(endpoint_query_list)

def get_sglang_optimization_block(enable_torch_compile, enable_mixed_chunk, enable_dp_attention,
                                  flashinfer_mla_disable_ragged, disable_chunked_prefix_cache,
                                  enable_dp_lm_head):
    sglang_optimization_list = []
    if enable_torch_compile:
        sglang_optimization_list.append("enable_torch_compile+")
    if enable_mixed_chunk:
        sglang_optimization_list.append("enable_mixed_chunk+")
    if enable_dp_attention:
        sglang_optimization_list.append("enable_dp_attention+")
    if flashinfer_mla_disable_ragged:
        sglang_optimization_list.append("flashinfer_mla_disable_ragged+")
    if disable_chunked_prefix_cache:
        sglang_optimization_list.append("disable_chunked_prefix_cache+")
    if enable_dp_lm_head:
        sglang_optimization_list.append("enable_dp_lm_head+")

    sglang_optimization_block = ""
    if len(sglang_optimization_list) == 1:
        sglang_optimization_block = sglang_optimization_list[0]
    elif len(sglang_optimization_list) > 1:
        sglang_optimization_block = ",".join(sglang_optimization_list)
    return sglang_optimization_block

def get_endpoint_parameter(endpoint_query, parameter_name, __query, __entry__=None):
    parameter = None
    server_entry = __entry__.get_kernel().call("byquery", [ endpoint_query ], {"hash": get_hash(__query)})
    if parameter_name not in [ "name" ]:
        parameter = server_entry.get(parameter_name)
    elif parameter_name == "name":
        parameter = server_entry.get_name()
    return parameter

def maybe_deactivate_endpoint(endpoint_entry_name, start_server, __query, __entry__=None):
    if start_server:
        endpoint_entry = __entry__.get_kernel().byname(endpoint_entry_name)
        result = endpoint_entry.call("get", [ "deactivated" ], {"hash": get_hash(__query)})
    else:
        pass

def get_num_gpus(tp, pp, dp, max_num_gpus=8):
    return math.min(tp * pp * dp, max_num_gpus)