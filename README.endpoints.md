# Important note
All examples below have been tested on `chai`, so if you want to run them on a different machine, update parameters like `model_path` and `num_gpus` accordingly.

# Run the LoadGen experiment that uses its own inference server
```
axs byquery loadgen_output,task=llama2,framework=openai,inference_server=vllm,\
loadgen_mode=AccuracyOnly,loadgen_scenario=Offline,\
loadgen_dataset_size=128,loadgen_buffer_size=128,backend=cuda,\
model_path=/data/llama-3/llama-3.1-8b,num_loadgen_workers=1,num_openai_workers=4,\
openai_max_connections=256,tp=2,pp=1,dp=1,num_gpus=2,max_num_seqs=128
```

# Run the GenAI-Perf experiment that uses its own inference server
```
axs byquery profile,remote_type=docker,exchange_type=entries,\
client=genai_perf,service=openai,\
input_tokens_mean=128,output_tokens_mean=128,concurrency=128,backend=cuda,\
model_path=/data/llama-3/llama-3.1-8b,tp=2,pp=1,dp=1,num_gpus=2,max_num_seqs=128
```

# [Optional] Run a standalone inference server
```
axs byquery openai_server,inference_server=vllm,backend=cuda,\
model_path=/data/llama-3/llama-3.1-8b,tp=2,pp=1,dp=1,num_gpus=2,\
quantization=fp8,gpu_memory_utilization=0.95,max_num_batched_tokens=65536,\
max_num_seqs=128,max_seq_len_to_capture=2048,max_model_len=2048,\
block_size=16,load_balancer=default,running_server+
```

# Run the LoadGen client that uses a standalone inference server
```
axs byquery loadgen_output,task=llama2,framework=openai,inference_server=vllm,\
loadgen_mode=AccuracyOnly,loadgen_scenario=Offline,\
loadgen_dataset_size=128,loadgen_buffer_size=128,backend=cuda,\
model_path=/data/llama-3/llama-3.1-8b,num_loadgen_workers=1,num_openai_workers=4,\
openai_max_connections=256,server_host=localhost,server_port=8000,start_server-
```

# Run the GenAI-Perf client that uses a standalone inference server
```
axs byquery profile,remote_type=docker,exchange_type=entries,\
client=genai_perf,service=openai,\
input_tokens_mean=128,output_tokens_mean=128,concurrency=128,,backend=cuda,\
model_path=/data/llama-3/llama-3.1-8b,server_host=localhost,server_port=8000,start_server-
```
