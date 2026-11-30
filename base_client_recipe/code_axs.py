import hashlib

def get_hash(__query):
    # Generate a 8-character hash of the input string
    hash_object = f"{__query}"
    hash_value = hashlib.sha256(hash_object.encode()).hexdigest()[:8]
    return hash_value

def get_hash_block(start_server, __query):
    if start_server:
        hash = get_hash(__query)
        return f"hash={hash}"
    else:
        return ""

def get_node_info(node_hosts):
    if len(node_hosts) > 0:
        node_hosts = [str(i) for i in node_hosts]
        return ",node_hosts:=" + ":".join(node_hosts)
    else:
        return ""

def get_node_hosts_block(node_hosts):
    node_hosts_block = "node_hosts:="
    for node_host in node_hosts:
        node_hosts_block += f"{node_host}:"
    node_hosts_block = node_hosts_block[:-1]
    return node_hosts_block

def get_boolean_flag_block(name, value):
    flag_value_block = ""
    if value:
        flag_value_block = f"{name}+"
    else:
        flag_value_block = f"{name}-"
    return flag_value_block

def get_endpoint_query(endpoint_query_common_params, endpoint_query_inference_server_params, endpoint_query_extra_params=""):
    endpoint_params = endpoint_query_common_params
    endpoint_query_list = []
    for item in endpoint_params:
        if isinstance(item, list) and len(item) == 2:
            endpoint_query_list.append(f"{item[0]}={item[1]}")
        elif isinstance(item, str):
            endpoint_query_list.append(str(item))
    endpoint_query_list.append(endpoint_query_inference_server_params)
    if endpoint_query_extra_params:     # e.g. tags that select a model-specific server recipe
        endpoint_query_list.append(endpoint_query_extra_params)
    return ",".join(endpoint_query_list)

def get_endpoint_parameter(endpoint_query, parameter_name, __query, __entry__=None):
    parameter = None
    server_entry = __entry__.get_kernel().call("byquery", [ endpoint_query ], {"hash": get_hash(__query)})
    if parameter_name not in [ "name" ]:
        parameter = server_entry.get(parameter_name)
    elif parameter_name == "name":
        parameter = server_entry.get_name()
    return parameter

def maybe_deactivate_endpoint(start_server, __query, __entry__=None):
    # endpoint_entry_name is looked up only when this run started the server: looking it up
    # queries the endpoint, which against a server started elsewhere creates an empty entry.
    if start_server:
        endpoint_entry = __entry__.get_kernel().byname(__entry__["endpoint_entry_name"])
        result = endpoint_entry.call("get", [ "deactivated" ], {"hash": get_hash(__query)})

def get_num_gpus(tp, pp, dp, max_num_gpus=8):
    return min(tp * pp * dp, max_num_gpus)

def get_params_list_from_file(source_file_path, __entry__):
    import json

    try:
        with open(source_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"File '{source_file_path}' does not contain valid JSON: {e}"
        ) from e

    if not isinstance(data, dict):
        raise ValueError(
            f"File '{source_file_path}' must contain a top-level JSON object"
        )

    params = []

    for key, _ in data.items():
        value = __entry__.get(key)
        if isinstance(value, (dict, list)):
            raise ValueError(
                f"Key '{key}' in '{source_file_path}' contains a nested object/array; only simple key-value pairs are allowed"
            )

        # `is`, not `==`: 1 == True and 0 == False in Python, and a number must travel as a number
        # (max_num_seqs=1 became the tag max_num_seqs+ and reached vLLM as --max-num-seqs True).
        if value is True:
            params.append(f"{key}+")
        elif value is False:
            params.append(f"{key}-")
        else:
            params.append(f"{key}={value}")

    return ",".join(params)

def get_params(base_params_entry_name, additional_params, __entry__=None):
    source_entry_path = __entry__.get_kernel().byname(base_params_entry_name).get_path()
    source_entry_filename = f"{source_entry_path}/data_axs.json"
    base_params = get_params_list_from_file(source_entry_filename, __entry__)

    params = base_params
    if additional_params != "":
        params = f"{params},{additional_params}"

    return params