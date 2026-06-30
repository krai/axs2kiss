def get_server_keepalive_connections(target_concurrency, dp):
    return 2 * (target_concurrency // dp)