def deactivate_endpoint(inference_server, node_list, server_container_name,
                        server_query, load_balancer, __entry__=None):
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

    if load_balancer != "default":
        node_list_entry_name = server_entry.get("node_list_entry_name")
        node_list_entry = __entry__.get_kernel().byname(node_list_entry_name)
        node_list_entry.plant("running_server", False)
        completed = server_entry.get("__completed")
        node_list_entry.save(completed=completed)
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

    __entry__.plant("running", False)
    completed = __entry__.get("__completed")
    __entry__.save(completed=completed)

    return False
