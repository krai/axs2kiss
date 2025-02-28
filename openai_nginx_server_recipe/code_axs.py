import hashlib

def get_hash(__query):
    # Generate a 8-character hash of the input string
    hash_object = f"{__query}"
    hash_value = hashlib.sha256(hash_object.encode()).hexdigest()[:8]
    return hash_value

def get_upstream_nginx_conf_path(upstream_nginx_config_filename, nginx_port, node_list, nginx_lb_method, server_keepalive_connections, stored_newborn_entry=None):
    
    upstream_nginx_conf_path = stored_newborn_entry.get_path(upstream_nginx_config_filename)

    upstream_header = "upstream backend {"
    
    upstream_lb_method = ""
    if nginx_lb_method != "round_robin":
        upstream_lb_method = f"    {nginx_lb_method};"

    upstream_body = f"""    keepalive {server_keepalive_connections};
    keepalive_timeout 60s;
"""
    
    upstream_nodes = "\n".join(
        f"    server {host}:{port} max_fails=3 fail_timeout=3600s;"
        for host, port, _ in node_list
    )
    
    upstream_footer = "}"

    upstream_block = "\n".join([
        upstream_header,
        upstream_lb_method,
        upstream_body,
        upstream_nodes,
        upstream_footer
    ])

    server_block = f"""server {{
    listen {nginx_port};
    location / {{
        proxy_read_timeout 3600s;
        proxy_buffering off;
        proxy_http_version 1.1;
        proxy_set_header "Connection" "";
        proxy_pass http://backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }}
}}"""
    
    config = "\n".join([
        upstream_block,
        server_block
    ])
    
    with open(upstream_nginx_conf_path, "w") as f:
        f.write(config)
    print(f"Nginx config written to {upstream_nginx_conf_path}")

    return upstream_nginx_conf_path

def get_node_hosts_block(node_hosts):
    node_hosts_block = "node_hosts:="
    for node_host in node_hosts:
        node_hosts_block += f"{node_host}:"
    node_hosts_block = node_hosts_block[:-1]
    return node_hosts_block
