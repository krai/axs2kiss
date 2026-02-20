def validate_model(model_name):
    # TODO: implement
    return True

def is_endpoint_available(server_host, server_port):
    # TODO: implement
    return True

def get_server_query(load_balancer, __query):
    server_query = __query.replace("endpoint,openai", "openai_server")

    if ",load_balancer" not in server_query:
        server_query += f",load_balancer={load_balancer}"

    server_query += ",running_server+"

    return server_query

def get_load_balancer(start_server, desired_load_balancer, dp):
    if not start_server:
        return "UNSET"

    if desired_load_balancer == "UNSET":
        dp = int(dp)
        if dp == 1:
            return "default"
        elif dp > 1:
            return "nginx"
        else:
            return "none"
    else:
        return desired_load_balancer
    
def maybe_get_from_server_entry(start_server, server_query, parameter_name, __entry__=None):
    if not start_server:
        return "UNSET"
    
    server_entry = __entry__.get_kernel().byquery(server_query)
    parameter_value = server_entry.get(parameter_name)
    return parameter_value
