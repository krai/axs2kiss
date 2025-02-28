#!/usr/bin/env python3

import hashlib
import time
import requests
import os
from pathlib import Path

def get_hash(__query):
    # Generate a 8-character hash of the input string
    hash_object = f"{__query}"
    hash_value = hashlib.sha256(hash_object.encode()).hexdigest()[:8]
    return hash_value

def get_cuda_visible_devices(visible_devices):
    if visible_devices == "all":
        return "--gpus all"
    else:
        return "--gpus '\"device=" + visible_devices + "\"'"

def get_visible_devices(visible_devices, backend):
    if backend == "default" or backend == "cuda":
        return get_cuda_visible_devices(visible_devices)
    else:
        raise ValueError(f"Error: Unsupported backend {backend}")

def get_endpoints(node_hosts, dp, default_port):
    endpoints = []
    if dp == 1 and len(node_hosts) == 1:
        endpoints.append((node_hosts[0], default_port))
    elif dp > 1:
        for node_host in node_hosts:
            for i in range(dp):
                endpoints.append((node_host, default_port + i))
    return endpoints

def wait_for_server(host, port, path="/v1/models", interval=2):
    url = f"http://{host}:{port}{path}"
    print(f"Waiting for {url} to return HTTP 200...")

    while True:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print("Server is up!")
                break
        except requests.RequestException:
            pass  # Ignore connection errors

        time.sleep(interval)  # Wait before retrying

def wait_for_server_shutdown(host, port, path="/v1/chat/completions", check_interval=1, timeout=30):
    """Waits until the server is fully shut down."""
    url = f"http://{host}:{port}{path}"
    start_time = time.time()
    print(f"Checking if there is another OpenAI server at {url}.", end='')
    while True:
        try:
            response = requests.get(url, timeout=1)
            if response.status_code == 200:
                print(".", end='')
                continue
        except requests.exceptions.ConnectionError:
            break  # Exit loop when the connection fails
        except requests.exceptions.Timeout:
            break  # Treat timeouts as a sign of shutdown
        time.sleep(check_interval)  # Wait before retrying
    print("done")

def get_node_list(iteration, node_hosts, default_port, backend, server_docker_image,
                  server_docker_image_tag, docker_args_shared, docker_command,
                  model_path, tp, pp, dp, max_model_len, block_size, num_gpus,
                  logging_config_path, __query, newborn_entry_path,
                  newborn_entry=None, __entry__=None):
    """Get the list of nodes with their configuration for NIM server deployment."""
    
    endpoints = get_endpoints(node_hosts, dp, default_port)
    hosts = list(set([endpoint[0] for endpoint in endpoints]))

    node_container_names = []
    gpus_per_server = num_gpus // len(endpoints)
    if gpus_per_server == 0:
        raise ValueError("Error: Not enough GPUs to allocate for server nodes")

    start_gpus = { host: 0 for host in hosts }
    end_gpus = { host: 0 for host in hosts }

    # Launching nodes
    for index, node in enumerate(endpoints):
        host = node[0]
        port = node[1]
        # Check if there is something already using the host and port
        wait_for_server_shutdown(host, port)
        # Set up the GPUs restriction
        end_gpus[host] = start_gpus[host] + gpus_per_server
        visible_devices = ",".join(str(i) for i in range(start_gpus[host], end_gpus[host]))
        start_gpus[host] = end_gpus[host]
        devices_restriction = get_visible_devices(visible_devices, backend)
        
        # Setting up the container name
        hash = get_hash(__query)
        node_container_name = f"nim_server_for_loadgen_{iteration}_{host}_{index}_{hash}"
        
        # Launch the container
        host_entries_mapping = (
            f"-v {model_path}:{model_path} "
            f"-v {newborn_entry_path}/node_{host}_{index}:/server_log "
            f"-v {logging_config_path}:/logging_config_path "
            f"-v ~/.cache/nim/:/opt/nim/.cache "
            f"-p {port}:8000"
        )

        remote_block = ""
        if host != "localhost":
            remote_block = f"-H ssh://{host}"
        docker_tool = __entry__.get_kernel().byquery("shell_tool,can_docker").get("tool_path")
        docker_options = f"-it -d --rm --name {node_container_name} {docker_args_shared} {devices_restriction} {host_entries_mapping}"
        node_container_id = __entry__.get_kernel().execute([
            (".shell.run", f"{docker_tool} {remote_block} run {docker_options} {server_docker_image}:{server_docker_image_tag} {docker_command}", {"capture_output": True})
        ])

        print(f"Docker container {node_container_id} on {host} is started.")
        time.sleep(1)
        node_container_names.append(node_container_name)

    # Waiting for nodes to start
    for node in endpoints:
        wait_for_server(node[0], node[1])
    
    node_list = [(host, port, container_name) for (host, port), container_name in zip(endpoints, node_container_names)]

    newborn_entry.plant("openai_host", node_list[0][0])
    newborn_entry.plant("openai_port", node_list[0][1])
    newborn_entry.plant("server_container_name", node_list[0][2])
    newborn_entry.plant("node_list", node_list)
    newborn_entry.save()

    return node_list

def get_path():
    return os.path.dirname(os.path.abspath(__file__))

def pipeline():
    node_list = get_node_list(
        iteration=dep_get('iteration'),
        node_hosts=dep_get('node_hosts'),
        default_port=dep_get('default_port'),
        backend=dep_get('backend'),
        server_docker_image=dep_get('server_docker_image'),
        docker_args_shared=dep_get('docker_args_shared'),
        docker_command=dep_get('docker_command'),
        model_path=dep_get('model_path'),
        tp=dep_get('tp'),
        pp=dep_get('pp'),
        dp=dep_get('dp'),
        max_model_len=dep_get('max_model_len'),
        block_size=dep_get('block_size'),
        num_gpus=dep_get('num_gpus'),
        logging_config_path=dep_get('logging_config_path'),
        __query=dep_get('hash'),
        newborn_entry_path=dep_get('newborn_entry_path')
    )
    return True