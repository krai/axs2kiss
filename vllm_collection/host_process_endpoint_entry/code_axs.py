def deactivate_host_endpoint(server_query, load_balancer, __entry__=None):
    """endpoint_entry_recipe's deactivate_endpoint for a host-process server: stop the server entry's process group.
    The server entry is looked up without producing one, so that stopping never starts a server."""
    if load_balancer != "default":
        raise ValueError(f"a host-process server has no load balancer (load_balancer {load_balancer})")
    server_entry = __entry__.get_kernel().byquery(server_query, produce_if_not_found=False)
    if server_entry is None:
        print(f"No running server entry matches {server_query}: nothing to stop.")
    else:
        print(server_entry.get("stopped"))

    __entry__.plant("running", False)
    __entry__.save(completed=__entry__.get("__completed"))
    return False
