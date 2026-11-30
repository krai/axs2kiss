import hashlib
import time
import requests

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

def get_rocm_visible_devices(visible_devices):
    if visible_devices == "all":
        return "--device /dev/dri"
    else:
        device_list = [ f"--device /dev/dri/renderD{8*int(i)+128}" for i in visible_devices.split(",") ]
        return " ".join(device_list)
    
def get_trn_visible_devices(visible_devices):
    device_list = [ f"--device=/dev/neuron{i}" for i in visible_devices.split(",") ]
    return " ".join(device_list)

def get_visible_devices(visible_devices, backend):
    if backend == "default" or backend == "cuda":
        return get_cuda_visible_devices(visible_devices)
    elif backend == "rocm":
        rocm_visible_devices = get_rocm_visible_devices(visible_devices)
        return f"--device=/dev/kfd {rocm_visible_devices}"
    elif backend == "dmx":
        return ""
    elif backend == "dmx_mock":
        return ""
    elif backend == "trn":
        return get_trn_visible_devices(visible_devices)
    else:
        raise ValueError(f"Error: Unsupported backend {backend}")

def get_endpoints(node_hosts, dp, default_port, dp_on_server):
    endpoints = []
    if dp_on_server:
        endpoints.append((node_hosts[0], default_port))
    else:
        dp_per_server = dp // len(node_hosts)
        for node_host in node_hosts:
            for i in range(dp_per_server):
                endpoints.append((node_host, default_port + i))
    return endpoints

def get_server_flags_and_params_str(server_flags, server_params, extra_server_params):
    """Dict and list values (such as vLLM's --speculative-config) are written as quoted JSON."""
    import json, shlex
    server_flags_and_params_str = ""

    for key, value in server_flags.items():
        if value:
            server_flags_and_params_str += f" --{key}"
    
    for key, value in server_params.items():
        if isinstance(value, (dict, list)):
            value = shlex.quote(json.dumps(value, separators=(",", ":")))
        server_flags_and_params_str += f" --{key} {value}"

    if extra_server_params:
        server_flags_and_params_str += f" {extra_server_params}"

    return server_flags_and_params_str

def wait_for_server(host, port, path, wait_for_server_timeout_s, interval=2):
    """
    Wait for a server at the given host:port/path to return HTTP 200.
    
    Args:
        host (str): Hostname or IP of the server.
        port (int): Port number.
        path (str): URL path (e.g., '/health').
        interval (int): Seconds to wait between retries.
        timeout (int): Maximum time to wait for server, in seconds.

    Returns:
        bool: True if server responded with HTTP 200 within timeout, False otherwise.
    """
    url = f"http://{host}:{port}{path}"
    print(f"Waiting for {url} to return HTTP 200...")

    start_time = time.time()

    while time.time() - start_time < wait_for_server_timeout_s:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print("Server is up!")
                return True
        except requests.RequestException:
            pass  # Ignore connection errors

        time.sleep(interval)

    print(f"Timeout reached ({wait_for_server_timeout_s}s). Server did not respond with HTTP 200.")
    return False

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

def ensure_server_image(server_docker_image, server_docker_image_tag, server_docker_tarfile, node_hosts, __entry__=None):
    """Make the server image available on every node host without pulling it on each new worker:
    present in Docker - nothing to do; else the tarball exists - docker load it; else docker pull it and
    docker save it to the tarball (written under a temporary name, then renamed, group-readable).
    With server_docker_tarfile UNSET the image is left to docker run, as before.
    """
    import os, subprocess
    if server_docker_tarfile == "UNSET":
        return "image not managed (server_docker_tarfile UNSET)"
    image = f"{server_docker_image}:{server_docker_image_tag}"
    docker = __entry__.get_kernel().byquery("shell_tool,can_docker")["tool_path"]
    report = []
    for host in node_hosts:
        remote = [] if host == "localhost" else [ "-H", f"ssh://{host}" ]
        present = subprocess.run([ docker, *remote, "image", "inspect", image ], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL).returncode == 0
        if present:
            report.append(f"{host}: {image} present")
        elif os.path.exists(server_docker_tarfile):
            print(f"Loading {image} on {host} from {server_docker_tarfile}")
            subprocess.run([ docker, *remote, "load", "-i", server_docker_tarfile ], check=True)
            report.append(f"{host}: {image} loaded from {server_docker_tarfile}")
        else:
            print(f"Pulling {image} on {host}, then saving it to {server_docker_tarfile}")
            subprocess.run([ docker, *remote, "pull", image ], check=True)
            partial = f"{server_docker_tarfile}.partial"
            subprocess.run([ docker, *remote, "save", "-o", partial, image ], check=True)
            os.chmod(partial, 0o660)
            os.replace(partial, server_docker_tarfile)
            report.append(f"{host}: {image} pulled and saved to {server_docker_tarfile}")
    return "; ".join(report)

def get_node_list(inference_server, iteration, node_hosts, host_default_port, backend, dp, num_gpus,
                  server_docker_image, server_docker_image_tag, docker_args_shared,
                  docker_args_inference_server_specific, run_in_docker,
                  host_entries_mapping, port_in_docker_args, port_in_model_args,
                  wait_for_server_path, wait_for_server_timeout_s, dp_on_server,
                  __query, newborn_entry_path, newborn_entry=None, __entry__=None):
    endpoints = get_endpoints(node_hosts, dp, host_default_port, dp_on_server)
    hosts = list(set([endpoint[0] for endpoint in endpoints]))

    node_container_names = []

    gpus_per_server = num_gpus // len(endpoints)
    if gpus_per_server == 0:
        raise ValueError("Error: Not enough GPUs to allocate for server nodes")
    
    start_gpus = { host: 0 for host in hosts }
    end_gpus = { host: 0 for host in hosts }

    # Launching nodes
    for node in endpoints:

        host = node[0]
        port = node[1]

        # Check if there is something already using the host and port
        wait_for_server_shutdown(host, port)

        # Set up the GPUs restriction
        end_gpus[host] = start_gpus[host] + gpus_per_server
        if len(endpoints) == 1 and backend in [ "cuda", "default" ]:
            visible_devices = "all"
        else:
            visible_devices = ",".join(str(i) for i in range(start_gpus[host], end_gpus[host]))
        start_gpus[host] = end_gpus[host]
        devices_restriction = get_visible_devices(visible_devices, backend)

        # Settting up the container name
        hash = get_hash(__query)
        if not iteration or iteration == "None":
            iteration = "0"
        node_container_name = f"{inference_server}_server_for_loadgen_{iteration}_{host}_{port}_{hash}"

        # Launch the container
        remote_block = ""
        if host != "localhost":
            remote_block = f"-H ssh://{host}"

        port_block_in_docker_args = ""
        if port_in_docker_args:
            port_block_in_docker_args = f"-p {port}:{port}"
        
        port_block_in_model_params = ""
        if port_in_model_args:
            port_block_in_model_params = f"--port {port}"

        server_log_mapping = f"-v {newborn_entry_path}/node_{host}_{port}:/server_log"

        docker_options_list = [
            "-it -d --rm",
            f"--name {node_container_name}",
            docker_args_shared,
            docker_args_inference_server_specific,
            devices_restriction,
            host_entries_mapping,
            server_log_mapping,
            port_block_in_docker_args
        ]
        docker_options = " ".join(docker_options_list)
        node_container_id = __entry__.get_kernel().execute([
            ("byquery", "shell_tool,can_docker", {}),
            ("run", [], {
                "docker_image": server_docker_image,
                "docker_image_tag": server_docker_image_tag,
                "cmd_key": "run",
                "capture_output": True,
                "docker_global_options": remote_block,
                "docker_options": docker_options,
                "run_in_docker": f"{run_in_docker} {port_block_in_model_params}"
            })
        ])
        
        print(f"Docker container {node_container_id} on {host} is started.")
        time.sleep(1)
        node_container_names.append(node_container_name)

    # Waiting for nodes to start
    if not all(wait_for_server(h, p, wait_for_server_path, wait_for_server_timeout_s) for h, p in endpoints):
        newborn_entry.plant("server_started", False)
    
    node_list = [(h, p, container_name) for (h, p), container_name in zip(endpoints, node_container_names)]

    # These are only for one server without nginx. Nginx will overwrite these values if used.
    newborn_entry.plant("openai_host", node_list[0][0])
    newborn_entry.plant("openai_port", node_list[0][1])
    newborn_entry.plant("server_container_name", node_list[0][2])
    newborn_entry.plant("node_list", node_list)

    completed = newborn_entry.get("__completed")
    newborn_entry.save(completed=completed)

    return node_list
