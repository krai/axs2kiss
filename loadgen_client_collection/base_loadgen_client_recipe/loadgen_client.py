#!/usr/bin/env python3

import array
import json
import sys
import time
import math
from datetime import datetime

import threading
import queue

from multiprocessing import Process, Manager

import asyncio
import httpx

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, APIConnectionError, RateLimitError, APIStatusError
import mlperf_loadgen as lg

# Load the input parameters
input_parameters_file_path = sys.argv[1]
input_parameters = {}
with open(input_parameters_file_path) as f:
    input_parameters = json.load(f)

output_json_path = sys.argv[2]
metrics_filename = sys.argv[3]

# Non-preprocessed, non-tokenized original CNN/DM dataset as one JSON file
dataset_path                    = input_parameters["dataset_path"]

# Model parameters:
mlperf_conf_model_name          = input_parameters["mlperf_conf_model_name"]
model_path                      = input_parameters["model_path"]
checkpoint_path                 = input_parameters["checkpoint_path"]
model_name                      = input_parameters["model_name"]

# Loadgen parameters:
batch_size                      = input_parameters["batch_size"]
scenario_str                    = input_parameters["loadgen_scenario"]
mode_str                        = input_parameters["loadgen_mode"]
dataset_size                    = input_parameters["loadgen_dataset_size"]
loadgen_dataset_size            = dataset_size
buffer_size                     = input_parameters["loadgen_buffer_size"]
user_conf_path                  = input_parameters["loadgen_user_conf_path"]

# Sampling params:
top_k                           = int(input_parameters["top_k"])
top_p                           = int(input_parameters["top_p"])
temperature                     = float(input_parameters["temperature"])
openai_seed                     = int(input_parameters["openai_seed"])
min_tokens                      = int(input_parameters["min_tokens"])
max_tokens                      = int(input_parameters["max_tokens"])
max_model_len                   = int(input_parameters["max_model_len"])
frequency_penalty               = int(input_parameters["frequency_penalty"])
presence_penalty                = int(input_parameters["presence_penalty"])
max_length                      = int(input_parameters["max_length"])
max_new_tokens                  = int(input_parameters["max_new_tokens"])

# Multi-threading, multi-processing and async parameters
num_openai_workers              = int(input_parameters["num_openai_workers"])
num_loadgen_workers             = int(input_parameters["num_loadgen_workers"])
openai_retry_delay_ms           = int(input_parameters["openai_retry_delay_ms"])
openai_client_max_retries       = int(input_parameters["openai_client_max_retries"])
openai_client_timeout           = float(input_parameters["openai_client_timeout"])
openai_client_connect_timeout   = float(input_parameters["openai_client_connect_timeout"])
openai_max_connections          = int(input_parameters["openai_max_connections"])
loadgen_max_retry               = int(input_parameters["loadgen_max_retry"])
dp                              = int(input_parameters["dp"])
tp                              = int(input_parameters["tp"])
pp                              = int(input_parameters["pp"])
max_num_seqs                    = int(input_parameters["max_num_seqs"])
keepalive_expiry                = int(input_parameters["keepalive_expiry"])
task_sleep_limit_time           = int(input_parameters["task_sleep_limit_time"])
save_metrics                    = bool(input_parameters["save_metrics"])
enforced_distribution           = bool(input_parameters["enforced_distribution"])

# Workflow configuration
send_first_token                = bool(input_parameters["send_first_token"])
max_retry_allowed               = int(input_parameters["max_retry_allowed"])
server_started                  = bool(input_parameters["server_started"])

# Implementation configuration
uvloop                          = bool(input_parameters["uvloop"])
if uvloop:
    import uvloop

## OpenAI server parameters
#
openai_host                     = str(input_parameters["server_host"])
openai_port                     = str(input_parameters["server_port"])
openai_api_key                  = str(input_parameters["server_api_key"])

inference_server                = str(input_parameters["inference_server"])
backend                         = str(input_parameters["backend"])
start_server                    = bool(input_parameters["start_server"])

# Verbosity
# 0: Basic information about the process
# 1: Letter-based progress-bars
# 2: Detailed information about queue sizes
# 3: Detailed information about processing samples
verbosity                       = int(input_parameters["verbosity"])

# Check if the server has started in the first place
if start_server and not server_started:
    output_parameters = {
        "result_valid": False
    }
    with open(output_json_path, "w") as f:
        json.dump(output_parameters, f)
    sys.exit(0)

# Queue for storing requests received from LoadGen
request_queue = Manager().Queue()
if verbosity > 1:
    print(f"QR: {request_queue.qsize()}")
# Queue for storing responses to be sent to LoadGen
loadgen_queues = [Manager().Queue() for _ in range(num_loadgen_workers)]
if verbosity > 1:
    for i, loadgen_queue in enumerate(loadgen_queues):
        print(f"QL_{i}: {loadgen_queue.qsize()}")

stop_event = Manager().Event()

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)

loadgen_sent = 0

# Load the dataset
def load_and_substitute_dataset(dataset_path):

    df = pd.read_pickle(dataset_path)
    allowed_len = max_model_len - max_tokens
    all_prompts = []

    for prompt, ids, length in zip(
        df["input"], df["tok_input"], df["tok_input_length"]
    ):
        if length <= allowed_len:
            all_prompts.append(prompt)
            continue

        trimmed_ids = ids[:allowed_len]
        trimmed_prompt = tokenizer.decode(trimmed_ids, skip_special_tokens=False)
        all_prompts.append(trimmed_prompt)
        print(f"Too long prompt of length {length} tokens is trimmed to {allowed_len} tokens.")

    return all_prompts

print(f"Loading dataset from {dataset_path} ...")
all_prompts = load_and_substitute_dataset(dataset_path)
print(" done.\n")

# Helper functions
def tick(letter, quantity=1):
    if verbosity > 0:
        print(letter + (str(quantity) if quantity>1 else ''))

def load_query_samples(sample_indices):
    len_sample_indices = len(sample_indices)
    tick('B', len_sample_indices)

def unload_query_samples(sample_indices):
    len_sample_indices = len(sample_indices)
    tick('U', len_sample_indices)

def issue_queries(query_samples):
    global loadgen_sent
    tick('Q', len(query_samples))

    for j in range(0, len(query_samples), batch_size):
        batch = query_samples[j:j+batch_size]

        for index_in_batch, qs in enumerate(batch):
            global_index = qs.index
            prompt = all_prompts[global_index]
            request_id  = qs.id
            # Add to the queue
            request_queue.put((request_id, prompt))
            loadgen_sent += 1
            if verbosity > 1:
                print(f"QR: {request_queue.qsize()}")

    sys.stdout.flush()

def flush_queries():
    pass

# Request worker code
# An openai worker gets a task from the request_queue, sends a request to OpenAI,
# recieved a response from OpeanAI and puts the response to one of the loadgen_queues.
# If configured, it sends the first token to LoadGen before the full response.
# To do that it spawns a number of async tasks:
# - worker_task_producer: fetches requests from the multiprocessing request_queue and creates worker tasks;
# - worker_task: handles a single request: sends it to OpenAI API, processes the response from OpenAI,
#   sends the loadgen events (the first token and the whole response) to a loadgen_queue.
#   If there is an exception it restarts by sending a request to OpenAI API again.
# This implemenattion is chosen bevause OpanAI API does not support multi-processing (stream objects are not MP-safe).
def openai_worker_code(worker_id, request_queue, loadgen_queues, stop_event):
    async def worker_task_code(client, request_id, prompt, max_connections_semaphore, loadgen_queue, loadgen_queue_index, stop_event):
        if verbosity > 2:
            current_time = datetime.fromtimestamp(time.time()).strftime('%H:%M:%S.%f')
            print(f"[OpenAI worker - {worker_id}] {current_time} A new worker task is started.")
        retry_count = 0
        while True:
            async with max_connections_semaphore:
                try:
                    if verbosity > 2:
                        print_pool_info(client)
                    pre_step = time.time()

                    if stop_event.is_set():
                        if send_first_token:
                            loadgen_queue.put(((request_id, prompt, "4", True, None), 0))
                        loadgen_queue.put(((request_id, prompt, "42", False, (1, 2, 3)), 0))
                        current_time = datetime.fromtimestamp(time.time()).strftime('%H:%M:%S.%f')
                        print(f"[OpenAI worker - {worker_id}] {current_time} A fake response is sent to LoadGen.")
                        if verbosity > 1:
                            print(f"[OpenAI worker - {worker_id}] LQ_{worker_id}: {loadgen_queue.qsize()}")
                        break

                    messages = []
                    if inference_server in [ "nim" ]:
                        messages = [{"role": "user", "content": prompt}]
                    else: # in [ "vllm", "sglang" ]
                        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                    
                    extra_body = {}
                    if inference_server in [ "vllm", "sglang", "nim" ]:
                        extra_body["min_tokens"] = min_tokens
                        extra_body["seed"] = openai_seed
                    if inference_server in [ "vllm", "sglang" ]:
                        extra_body["top_k"] = top_k

                    openai_request_params = {
                        "messages": messages,
                        "temperature": temperature,
                        "top_p": top_p,
                        "presence_penalty": presence_penalty,
                        "frequency_penalty": frequency_penalty,
                        "stream": True,
                        "extra_body": extra_body
                    }

                    openai_request_params["model"] = model_path
                    openai_request_params["max_tokens"] = max_tokens
                    
                    request_time = time.time()
                    response = await client.chat.completions.create(**openai_request_params)
                    request_time_readable = datetime.fromtimestamp(request_time).strftime('%H:%M:%S.%f')
                    if verbosity > 2:
                        print(f"[OpenAI worker - {worker_id}] {request_time_readable} {request_id} - request sent")
                        print(f"[OpenAI worker - {worker_id}] {request_time_readable} Time taken: {(request_time - pre_step) * 1000:.2f}ms")

                    pre_step = time.time()
                    output_text = ""
                    first_token_sent = False
                    first_token_time = request_time
                    async for chunk in response:
                        delta = chunk.choices[0].delta.content
                        if delta:
                            if send_first_token and not first_token_sent:
                                first_token_time = time.time()
                                delta = delta.strip()
                                if delta:
                                    loadgen_queue.put(((request_id, prompt, output_text, True, None), 0))
                                    if verbosity > 1:
                                        print(f"[OpenAI worker - {worker_id}] LQ_{loadgen_queue_index}: {loadgen_queue.qsize()}")
                                    first_token_sent = True
                            output_text += delta
                    response_time = time.time()
                    loadgen_queue.put(((request_id, prompt, output_text, False, (request_time, first_token_time, response_time)), 0))
                    if verbosity > 1:
                        print(f"[OpenAI worker - {worker_id}] LQ_{worker_id}: {loadgen_queue.qsize()}")
                    response_time_readable = datetime.fromtimestamp(response_time).strftime('%H:%M:%S.%f')
                    if verbosity > 2:
                        print(f"[OpenAI worker - {worker_id}] {response_time_readable} {request_id} - response received")
                        print(f"[OpenAI worker - {worker_id}] {response_time_readable} Time taken: {(response_time - pre_step) * 1000:.2f}ms")
                    break
                except (APIConnectionError, RateLimitError, APIStatusError, Exception) as e:
                    current_time = datetime.fromtimestamp(time.time()).strftime('%H:%M:%S.%f')
                    if verbosity > 0:
                        # Handle specific error types with more detail
                        if isinstance(e, APIConnectionError):
                            print(f"[OpenAI worker - {worker_id}] {current_time} Error for the request {request_id}: The server could not be reached")
                            print(f"[OpenAI worker - {worker_id}] {current_time} Underlying exception: {e.__cause__}")
                        elif isinstance(e, RateLimitError):
                            print(f"[OpenAI worker - {worker_id}] {current_time} Error for the request {request_id}: Rate limit exceeded (429)")
                        elif isinstance(e, APIStatusError):
                            print(f"[OpenAI worker - {worker_id}] {current_time} Error for the request {request_id}: Non-200 status code received")
                            print(f"[OpenAI worker - {worker_id}] {current_time} Status code: {e.status_code}, Response: {e.response}")
                        # For any other general exceptions
                        else:
                            print(f"[OpenAI worker - {worker_id}] {current_time} Error for the request {request_id}: {e}")
                    retry_count += 1
                    if retry_count <= max_retry_allowed:
                        print(f"[OpenAI worker - {worker_id}] {current_time} Retrying request {request_id} with retry count {retry_count} ...")
                    else:
                        print(f"Initiating early stopping after {retry_count} retries.")
                        stop_event.set()
                    await asyncio.sleep(openai_retry_delay_ms/1000)
        if verbosity > 2:
            current_time = datetime.fromtimestamp(time.time()).strftime('%H:%M:%S.%f')
            print(f"[OpenAI worker - {worker_id}] {current_time} A worker task is closed.")

    def print_pool_info(client):
        try:
            _client = client._client
            transport = _client._transport
            pool = transport._pool
            print(f"[OpenAI worker - {worker_id}] Connections: {len(pool._connections)}, Requests: {len(pool._requests)}")
        except Exception as e:
            print(f"Cannot get the pool info: {e}")

    async def openai_worker_main(stop_event):
        limits = httpx.Limits(
            max_connections = openai_max_connections,
            max_keepalive_connections = openai_max_connections,
            keepalive_expiry = keepalive_expiry
        )

        timeout = httpx.Timeout(
            connect =   openai_client_connect_timeout,
            read    =   openai_client_timeout,
            write   =   openai_client_timeout,
            pool    =   openai_client_timeout
        )

        client = AsyncOpenAI(
            base_url=f"http://{openai_host}:{openai_port}/v1",
            api_key=openai_api_key,
            max_retries=openai_client_max_retries,
            http_client=DefaultAsyncHttpxClient(
                limits = limits,
                timeout = timeout
            )
        )

        max_connections_semaphore = asyncio.Semaphore(openai_max_connections)

        async def worker_task_producer(stop_event):
            if verbosity > 1:
                print(f"[OpenAI worker - {worker_id}] A worker task producer is started.")

            task_counter = 0
            task_sleep_limit = 0
            task_sleep_limit_step = int(dp * max_num_seqs / num_openai_workers)

            worker_tasks = set()
            worker_tasks_in_process = set()
            prev_tasks_in_process = 0

            while True:
                if enforced_distribution and task_counter >= math.ceil(loadgen_dataset_size / num_openai_workers):
                    break
                if verbosity > 1:
                    if prev_tasks_in_process != len(worker_tasks_in_process):
                        prev_tasks_in_process = len(worker_tasks_in_process)
                        print(f"[OpenAI worker - {worker_id}] There are {len(worker_tasks_in_process)}/{len(worker_tasks)} unfinished tasks.")
                try:
                    task = request_queue.get_nowait()
                    if verbosity > 1:
                        print(f"QR: {request_queue.qsize()}")
                except queue.Empty:
                    await asyncio.sleep(0)
                    continue
                if task is None:
                    break
                request_id, prompt = task
                loadgen_queue_index = task_counter % num_loadgen_workers
                loadgen_queue = loadgen_queues[loadgen_queue_index]
                worker_task = asyncio.create_task(worker_task_code(client, request_id, prompt, max_connections_semaphore, loadgen_queue, loadgen_queue_index, stop_event))
                worker_tasks.add(worker_task)
                worker_tasks_in_process.add(worker_task)
                worker_task.add_done_callback(worker_tasks_in_process.discard)
                task_counter += 1
                if task_sleep_limit > 0 and task_counter == task_sleep_limit:
                    task_sleep_limit += task_sleep_limit_step
                    await asyncio.sleep(task_sleep_limit_time)
            await asyncio.gather(*worker_tasks)
            if verbosity > 1:
                print(f"[OpenAI worker - {worker_id}] A worker task producer is finished.")

        worker_producer_task = asyncio.create_task(worker_task_producer(stop_event))
        await worker_producer_task

    if verbosity > 2:
        print(f"[OpenAI worker - {worker_id}] started")

    # Chosen async implementation
    if uvloop:
        uvloop.run(openai_worker_main(stop_event))
    else:
        asyncio.run(openai_worker_main(stop_event))

    if verbosity > 2:
        print(f"[OpenAI worker - {worker_id}] Shutting down.")

# LoadGen worker code
# A LoadGen worker gets a task from the loadgen_queue and sends a response to LoadGen.
# If configured, it sends the first token to LoadGen before the full response.
# LoadGen API is synchronous and does not work reliably in multi-processing environment, so multi-threading is used.
def loadgen_thread_code(worker_id, loadgen_queue):
    global loadgen_sent
    loadgen_received = 0
    if verbosity > 2:
        current_time = time.strftime("%H:%M:%S.%f", time.localtime())
        print(f"[Loadgen worker - {worker_id}] {current_time} started")
    while True:
        try:
            pre_step = time.time()
            task, retry = loadgen_queue.get_nowait()
        except queue.Empty:
            continue
        if verbosity > 1:
            print(f"QL_{worker_id}: {loadgen_queue.qsize()}")
        if task is None:
            break

        request_id, openai_request, openai_response, is_first_token, timestamps = task
        output_token_ids = tokenizer.encode(openai_response)
        output_tokens_array = np.array(output_token_ids, np.int32)
        n_output_tokens = len(output_tokens_array)
        response_array = array.array("B", output_tokens_array.tobytes())
        bi = response_array.buffer_info()

        try:
            if is_first_token:
                response = [ lg.QuerySampleResponse(request_id, bi[0], bi[1]) ]
                lg.FirstTokenComplete(response)
                tick('F')
                if verbosity > 2:
                    current_time = time.strftime("%H:%M:%S.%f", time.localtime())
                    print(f"[Loadgen worker - {worker_id}] {current_time} {request_id} - first token is sent to LoadGen")
                    print(f"[Loadgen worker - {worker_id}] {current_time} Time taken: {(time.time() - pre_step) * 1000:.2f}ms")
            else:
                response = [ lg.QuerySampleResponse(request_id, bi[0], bi[1], n_output_tokens) ]
                lg.QuerySamplesComplete(response)
                loadgen_received += 1
                print(f"[Loadgen worker - {worker_id}] Responses sent to LoadGen {loadgen_received}/{loadgen_sent} samples.")
                tick('R')
                if verbosity > 2:
                    current_time = time.strftime("%H:%M:%S.%f", time.localtime())
                    print(f"[Loadgen worker - {worker_id}] {current_time} {request_id} - response is sent to LoadGen")
                    print(f"[Loadgen worker - {worker_id}] {current_time} Time taken: {(time.time() - pre_step) * 1000:.2f}ms")
                if save_metrics and timestamps is not None:
                    # Creating a separate log file with additional metrics for each request
                    request_time, first_token_time, response_time = timestamps
                    input_token_ids = tokenizer.encode(openai_request)
                    input_tokens_array = np.array(input_token_ids, np.int32)
                    n_input_tokens = len(input_tokens_array)
                    latency = response_time - request_time
                    throughput = (n_input_tokens + n_output_tokens) / latency if latency > 0 else 0.0
                    throughput_per_gpu = throughput / (tp * pp * dp)
                    ttft = first_token_time - request_time
                    tpot = latency / n_output_tokens if n_output_tokens > 0 else 0.0
                    metrics = {
                        "request_id": request_id,
                        "latency": latency,
                        "throughput_per_gpu": throughput_per_gpu,
                        "input_tokens": n_input_tokens,
                        "output_tokens": n_output_tokens,
                        "request_time": request_time,
                        "response_time": response_time,
                        "ttft": ttft,
                        "tpot": tpot
                    }
                    with open(metrics_filename, "a") as f:
                        f.write(json.dumps(metrics) + "\n")

        except Exception as e:
            current_time = time.strftime("%H:%M:%S.%f", time.localtime())
            print(f"[Loadgen worker - {worker_id}] {current_time} Error from LoagGen API in the request {request_id}: {e}")
            if retry < loadgen_max_retry:
                loadgen_queue.put((task, retry + 1))
                if verbosity > 1:
                    print(f"QL_{worker_id}: {loadgen_queue.qsize()}")
                print(f"[Loadgen worker - {worker_id}] {current_time} Retrying request {request_id} ...")
                continue
            else:
                print(f"[Loadgen worker - {worker_id}] {current_time} Request {request_id} failed after {retry} retries.")
                break
    if verbosity > 2:
        current_time = time.strftime("%H:%M:%S.%f", time.localtime())
        print(f"[Loadgen worker - {worker_id}] {current_time} Shutting down.")

def healthcheck_settings(scenario):
    print("Running settings healthcheck...")
    print(f"Scenario={scenario}")
    # TODO: Save the updated value into the experiment entry
    # global send_first_token
    # if scenario == "Offline" and send_first_token == True:
    #     send_first_token = False
    #     print("Offline scenario detected. Disabling the first token sending.")
    # if scenario == "Server" and send_first_token == False:
    #     send_first_token = True
    #     print("Server scenario detected. Enabling the first token sending.")

    print(f"Inference server: {inference_server}")
    print(f"Backend: {backend}")
    if inference_server == "nim" and backend == "rocm":
        raise ValueError("NIM inference server is not available on ROCm backend.")
    print("...done.")

def benchmark_using_loadgen():
    # Perform the benchmark using python API for the LoadGen library

    total_examples  = len(all_prompts)
    print("Total examples available: {}".format(total_examples))

    global loadgen_dataset_size
    loadgen_dataset_size = dataset_size or total_examples
    print("Number of selected samples: {}".format(loadgen_dataset_size))

    scenario = {
        'SingleStream':     lg.TestScenario.SingleStream,
        'MultiStream':      lg.TestScenario.MultiStream,
        'Server':           lg.TestScenario.Server,
        'Interactive':      lg.TestScenario.Server,
        'Offline':          lg.TestScenario.Offline,
    }[scenario_str]

    mode = {
        'AccuracyOnly':     lg.TestMode.AccuracyOnly,
        'PerformanceOnly':  lg.TestMode.PerformanceOnly,
        'SubmissionRun':    lg.TestMode.SubmissionRun,
    }[mode_str]

    ts = lg.TestSettings()

    if(user_conf_path):
        ts.FromConfig(user_conf_path, mlperf_conf_model_name, scenario_str)

    ts.scenario = scenario
    ts.mode     = mode

    sut = lg.ConstructSUT(issue_queries, flush_queries)
    qsl = lg.ConstructQSL(dataset_size, buffer_size, load_query_samples, unload_query_samples)
    log_settings = lg.LogSettings()
    log_settings.enable_trace = False

    healthcheck_settings(scenario_str)

    # Start LoadGen workers (threads)
    loadgen_workers = []
    for i, loadgen_queue in enumerate(loadgen_queues):
        loadgen_thread = threading.Thread(target=loadgen_thread_code, args=(i, loadgen_queue), daemon=True)
        loadgen_workers.append(loadgen_thread)
        loadgen_thread.start()
    print(f"{num_loadgen_workers} LoadGen worker(s) started.")

    # Start OpenAI workers (processes)
    openai_workers = []
    for i in range(num_openai_workers):
        process = Process(target=openai_worker_code, args=(i, request_queue, loadgen_queues, stop_event), daemon=True)
        openai_workers.append(process)
        process.start()
    print(f"{num_openai_workers} request worker process(es) started.")

    # Start the LoadGen experiment
    lg.StartTestWithLogSettings(sut, qsl, ts, log_settings)

    # Signal openai workers to stop
    print("Stopping the OpenAI workers.")
    for i in range(num_openai_workers):
        request_queue.put(None)
        if verbosity > 1:
            print(f"QR: {request_queue.qsize()}")

    for process in openai_workers:
        process.join()
    print("OpenAI worker(s) joined.")

    # Signal LoadGen workers to stop
    print("Stopping the LoadGen workers.")
    for i, loadgen_queue in enumerate(loadgen_queues):
        loadgen_queue.put((None, 0))
        if verbosity > 1:
            print(f"QL_{i}: {loadgen_queue.qsize()}")
    
    for loadgen_worker in loadgen_workers:
        loadgen_worker.join()
    print("LoadGen worker(s) joined.")

    # Stop the LoadGen
    lg.DestroyQSL(qsl)
    lg.DestroySUT(sut)

    result_valid = True
    if stop_event.is_set():
        print("Marking the result as invalid.")
        result_valid = False
    output_parameters = {
        "result_valid": result_valid
    }
    with open(output_json_path, "w") as f:
        json.dump(output_parameters, f)

try:
    benchmark_using_loadgen()
except Exception as e:
    print('{}'.format(e))
