def get_node_info(node_hosts):
    if len(node_hosts) > 0:
        node_hosts = [str(i) for i in node_hosts]
        return ",node_hosts:=" + ":".join(node_hosts)
    else:
        return ""

def get_load_balancer(dp):
    dp = int(dp)
    if dp == 1:
        return "default"
    elif dp > 1:
        return "nginx"
    else:
        return "none"
    
def change_logs_ownership(node_list, __entry__):
    for host, _, node_container_name in node_list:
        remote_block = ""
        if host != "localhost":
            remote_block = f"-H ssh://{host}"
        docker_tool = __entry__.get_kernel().byquery("shell_tool,can_docker").get("tool_path")
        __entry__.get_kernel().execute([(".shell.run", f"{docker_tool} {remote_block} exec {node_container_name} chown -R $(id -u):$(id -g) /server_log")])

def clean_node_list(node_list, load_balancer, server_entry_name, __entry__=None):
    if load_balancer != "default":
        server_entry = __entry__.get_kernel().byname(server_entry_name)
        node_list_entry_name = server_entry.get("node_list_entry_name")
        node_list_entry = __entry__.get_kernel().byname(node_list_entry_name)
        node_list_entry.plant("running_server", False)
        node_list_entry.save()
        for host, _, node_container_name in node_list:
            remote_block = ""
            if host != "localhost":
                remote_block = f"-H ssh://{host}"
            docker_tool = __entry__.get_kernel().byquery("shell_tool,can_docker").get("tool_path")
            __entry__.get_kernel().execute([(".shell.run", f"{docker_tool} {remote_block} stop {node_container_name}")])

def get_server_keepalive_connections(openai_max_connections, num_openai_workers, dp):
    return int(openai_max_connections * num_openai_workers / dp) * 2

def get_server_docker_image(inference_server, backend, model_family, model_variant):
    if inference_server == "vllm":
        if backend == "cuda":
            return "vllm/vllm-openai"
        elif backend == "rocm":
            return "rocm/vllm-dev" # 0.7.3
            # return "rocm/vllm" # 0.6.4
    elif inference_server == "sglang":
        return "lmsysorg/sglang"
    elif inference_server == "nim":
        if backend == "cuda":
            return "nvcr.io/nim/meta/llama-3.1-70b-instruct"
    else:
        raise ValueError(f"Cannot determine a server docker container image name for inference_server={inference_server}, backend={backend}, model_family={model_family}, model_variant={model_variant}")

def get_server_docker_image_tag(inference_server, backend):
    if inference_server == "vllm":
        if backend == "cuda":
            return "v0.7.3"
        elif backend == "rocm":
            return "nightly_main_20250219" # 0.7.3
            # return "rocm6.2_mi300_ubuntu20.04_py3.9_vllm_0.6.4" # 0.6.4
    elif inference_server == "sglang":
        if backend == "cuda":
            return "v0.4.3.post1-cu125"
        if backend == "rocm":
            return "v0.4.3.post2-rocm630-srt"
    elif inference_server == "nim":
        if backend == "cuda":
            return "latest"
    else:
        raise ValueError(f"Cannot determine a server docker container image tag for inference_server={inference_server}, backend={backend}")
    
def get_node_hosts_block(node_hosts):
    node_hosts_block = "node_hosts:="
    for node_host in node_hosts:
        node_hosts_block += f"{node_host}:"
    node_hosts_block = node_hosts_block[:-1]
    return node_hosts_block