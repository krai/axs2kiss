import hashlib

def get_hash(__query):
    # Generate a 8-character hash of the input string
    hash_object = f"{__query}"
    hash_value = hashlib.sha256(hash_object.encode()).hexdigest()[:8]
    return hash_value

def get_node_info(node_hosts):
    if len(node_hosts) > 0:
        node_hosts = [str(i) for i in node_hosts]
        return ",node_hosts:=" + ":".join(node_hosts)
    else:
        return ""

def get_load_balancer(dp, start_server):
    if start_server:
        dp = int(dp)
        if dp == 1:
            return "default"
        elif dp > 1:
            return "nginx"
        else:
            return "none"
    else:
        return "none"
    
def change_logs_ownership(start_server, inference_server, node_list, __entry__=None):
    if not start_server:
        return
    
    # TODO: Move this to the server manager logic
    if inference_server == "vllm":
        for host, _, node_container_name in node_list:
            remote_block = ""
            if host != "localhost":
                remote_block = f"-H ssh://{host}"

            __entry__.get_kernel().execute([
                ("byquery", "shell_tool,can_docker", {}),
                ("run", [], {
                    "docker_container": node_container_name,
                    "cmd_key": "exec",
                    "docker_global_options": remote_block,
                    "docker_options": "",
                    "run_in_docker": "chown -R $(id -u):$(id -g) /server_log"
                })
            ])
    else:
        print("Logs are not available for this inference server. Ownership change is not required.")

def clean_node_list(start_server, node_list, load_balancer, server_entry_name, __entry__=None):
    if start_server and load_balancer != "default":
        server_entry = __entry__.get_kernel().byname(server_entry_name)
        node_list_entry_name = server_entry.get("node_list_entry_name")
        node_list_entry = __entry__.get_kernel().byname(node_list_entry_name)
        node_list_entry.plant("running_server", False)
        node_list_entry.save()
        for host, _, node_container_name in node_list:
            remote_block = ""
            if host != "localhost":
                remote_block = f"-H ssh://{host}"

            __entry__.get_kernel().execute([
                ("byquery", "shell_tool,can_docker", {}),
                ("run", [], {
                    "docker_container": node_container_name,
                    "cmd_key": "stop",
                    "docker_global_options": remote_block
                })
            ])

def get_server_keepalive_connections(openai_max_connections, num_openai_workers, dp):
    return int(openai_max_connections * num_openai_workers / dp) * 2

def get_server_docker_image(start_server, inference_server, backend, model_family, model_variant):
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
        raise ValueError(f"Cannot determine a server docker container image name for inference_server={inference_server}, backend={backend}, model_family={model_family}, model_variant={model_variant}")

def get_server_docker_image_tag(start_server, inference_server, backend):
    if not start_server:
        return None
    if inference_server == "vllm":
        if backend == "cuda":
            return "v0.9.2"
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
        raise ValueError(f"Cannot determine a server docker container image tag for inference_server={inference_server}, backend={backend}")
    
def get_node_hosts_block(node_hosts):
    node_hosts_block = "node_hosts:="
    for node_host in node_hosts:
        node_hosts_block += f"{node_host}:"
    node_hosts_block = node_hosts_block[:-1]
    return node_hosts_block

def get_boolen_flag_block(name, value):
    flag_value_block = ""
    if value:
        flag_value_block = f"{name}+"
    else:
        flag_value_block = f"{name}-"
    return flag_value_block

def get_metrics(inference_server, server_host, server_port, output_dir, __entry__=None):
    if inference_server == "vllm":
        __entry__.get_kernel().execute([
            (
                ".shell.run", 
                f"curl http://{server_host}:{server_port}/metrics | grep time_to_first_token_seconds | tee {output_dir}/time_to_first_token.txt",
                {}
            ),
            (
                ".shell.run", 
                f"curl http://{server_host}:{server_port}/metrics | grep time_per_output_token_seconds | tee {output_dir}/time_per_output_token.txt",
                {}
            )
        ])
    else:
        print("Metrics collection is not supported for this inference server.")

def get_server_query(start_server, server_query_common_params, server_query_inference_server_params):
    if not start_server:
        return None
    server_params = server_query_common_params + server_query_inference_server_params
    server_query_list = []
    for item in server_params:
        if isinstance(item, list) and len(item) == 2:
            server_query_list.append(f"{item[0]}={item[1]}")
        elif isinstance(item, str):
            server_query_list.append(str(item))
    return ",".join(server_query_list)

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

def get_server_parameter(start_server, server_query, parameter_name, __entry__=None):
    parameter = None
    if start_server:
        server_entry = __entry__.get_kernel().byquery(server_query)
        if parameter_name not in [ "name" ]:
            parameter = server_entry.get(parameter_name)
        elif parameter_name == "name":
            parameter = server_entry.get_name()
    return parameter

def stop_server(start_server, server_container_name, server_query, __entry__=None):
    if start_server:
        __entry__.get_kernel().execute([
            ("byquery", "shell_tool,can_docker", {}),
            ("run", [], {
                "docker_container": server_container_name,
                "cmd_key": "stop"
            })
        ])
        server_entry = __entry__.get_kernel().byquery(server_query)
        server_entry.plant("running_server", False)
        completed = server_entry.get("__completed")
        server_entry.save(completed=completed)

def get_model_path(inference_server, backend, quantization, model_query_default, model_query_quantized, __entry__=None):
    model_query = ""    
    if inference_server == "vllm" and backend == "rocm" and quantization == "quark":
        model_query = model_query_quantized
    else:
        model_query = model_query_default

    model_entry = __entry__.get_kernel().byquery(model_query)
    model_path = model_entry.get_path()
    return model_path