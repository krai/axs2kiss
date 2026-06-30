import hashlib

def get_hash(__query):
    # Generate a 8-character hash of the input string
    hash_object = f"{__query}"
    hash_value = hashlib.sha256(hash_object.encode()).hexdigest()[:8]
    return hash_value

def get_upstream_nginx_conf_path(upstream_nginx_config_filename, nginx_container_port, node_list,
                                 nginx_lb_method, server_keepalive_connections,
                                 lb_docker_network, stored_newborn_entry=None):
    
    upstream_nginx_conf_path = stored_newborn_entry.get_path(upstream_nginx_config_filename)

    upstream_header = "upstream backend {"
    
    upstream_lb_method = ""
    if nginx_lb_method != "round_robin":
        upstream_lb_method = f"    {nginx_lb_method};"

    upstream_body = f"""    keepalive {server_keepalive_connections};
    keepalive_timeout 60s;
"""
    
    upstream_nodes = "\n".join(
        f"    server {host if lb_docker_network in ['host', 'bridge'] else container_name}:{port} max_fails=3 fail_timeout=3600s;"
        for host, port, container_name in node_list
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
    listen {nginx_container_port};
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

def get_node_list_query(__query):
    if isinstance(__query, str):
        return __query.replace("load_balancer=nginx", "load_balancer=default,dp_on_server-")
    elif isinstance(__query, list):
        element = ['load_balancer', 'nginx']
        if element in __query:
            index = __query.index(element)
            __query[index] = ['load_balancer', 'default']
        query_list = []
        for item in __query:
            if isinstance(item, list) and len(item) == 2:
                query_list.append(f"{item[0]}={item[1]}")
            elif isinstance(item, str):
                query_list.append(str(item))
        return ",".join(query_list)+",dp_on_server-"
    else:
        return __query
