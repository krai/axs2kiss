def get_quantization_block(quantization):
    quantization_block = ""
    if quantization and quantization != "None":
        quantization_block = f"--quantization {quantization}"
    return quantization_block

def get_flashinfer_mla_disable_ragged(attention_backend, flashinfer_mla_disable_ragged):
    return attention_backend == "flashinfer" and flashinfer_mla_disable_ragged

def get_disable_chunked_prefix_cache(attention_backend, disable_chunked_prefix_cache):
    return attention_backend == "fa3" and disable_chunked_prefix_cache