import hashlib

def get_hash(__query):
    # Generate a 8-character hash of the input string
    hash_object = f"{__query}"
    hash_value = hashlib.sha256(hash_object.encode()).hexdigest()[:8]
    return hash_value

def get_server_keepalive_connections(openai_max_connections, num_openai_workers, dp):
    return int(openai_max_connections * num_openai_workers / dp) * 2

def maybe_deactivate_endpoint(endpoint_query, start_server, __query, __entry__=None):
    if start_server:
        endpoint_entry = __entry__.get_kernel().byquery(endpoint_query)
        result = endpoint_entry.call("get", [ "deactivated" ], {"hash": get_hash(__query)}) #get("deactivated")
    else:
        pass

def get_model_path(inference_server, backend, quantization, model_query_default, model_query_quantized, __entry__=None):
    model_query = ""    
    if inference_server == "vllm" and backend == "rocm" and quantization == "quark":
        model_query = model_query_quantized
    else:
        model_query = model_query_default

    model_entry = __entry__.get_kernel().byquery(model_query)
    model_path = model_entry.get_path()
    return model_path

def get_num_openai_connections(max_num_seqs, num_openai_workers):
    return max_num_seqs // num_openai_workers