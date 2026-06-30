def get_config_path(config_dict, config_file_name, newborn_entry_path):
    import yaml    
    output_file = f"{newborn_entry_path}/{config_file_name}"
    with open(output_file, 'w') as f:
        yaml.dump(config_dict, f, sort_keys=False, default_flow_style=False)
    return output_file

def get_home_path():
    import os
    return os.path.expanduser("~")

def init_evaluation():
    import nltk
    nltk.download("punkt")
    nltk.download("punkt_tab")

def get_n_samples_to_issue(target_qps, min_duration_ms):
    if target_qps <= 0:
        return None
    n_samples = target_qps * (min_duration_ms / 1000)
    return int(n_samples)

def get_metrics_tokenizer_workers(target_concurrency):
    import math
    return max(2, math.ceil(target_concurrency / 1024))

def get_server_keepalive_connections(target_concurrency):
    return target_concurrency * 2