"""An inference server as a plain host process group instead of a Docker container.

For a server that runs from a venv on the host (the Trainium2 vLLM server runs from a venv built on the Neuron
DLAMI venv, and no server image matches it). A server recipe that is a child of this entry gives `server_command` (an absolute
executable), the arguments as for Docker (`run_in_docker`), `server_env` (added to the caller's environment) and
`server_venv`. Each started server is an entry whose parent is this one: it records the process group, the log and
the launch, answers `live_server_url`, and stops with `stopped`.

Stopping sends SIGTERM to the process group and to every process of the server's session and descendants, waits
`stop_grace_s`, then SIGKILL; it then checks that none of them is left and that none of them holds a file matching
`device_glob` (by default /dev/neuron*). A server that fails to become ready is stopped the same way and its entry is
marked as not running, so that the next query starts a new one.
"""

import fnmatch
import json
import os
import shlex
import signal
import socket
import subprocess
import time
import urllib.request


# ---------- processes

def proc_table():
    """{pid: (ppid, session id, state, start time in clock ticks)} for every process whose stat is readable."""
    table = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                stat = f.read()
        except OSError:
            continue
        fields = stat[stat.rindex(")") + 2:].split()     # state ppid pgrp session ... (field 3 onwards)
        table[int(name)] = (int(fields[1]), int(fields[3]), fields[0], int(fields[19]))
    return table


def process_tree(leader_pid, table=None):
    """The live (non-zombie) processes of the leader's session, plus the leader's descendants that left it."""
    table = table if table is not None else proc_table()
    tree = { pid for pid, (_, sid, _, _) in table.items() if sid == leader_pid }
    if leader_pid in table:
        tree.add(leader_pid)
    grown = True
    while grown:
        grown = False
        for pid, (ppid, _, _, _) in table.items():
            if ppid in tree and pid not in tree:
                tree.add(pid)
                grown = True
    return { pid for pid in tree if table.get(pid, (0, 0, "Z", 0))[2] != "Z" }


def alive(pids):
    table = proc_table()
    return { pid for pid in pids if pid in table and table[pid][2] != "Z" }


def reap(pids):
    """Collect the exit status of those that are children of this process (when start and stop run in one axs call)."""
    for pid in pids:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass


def device_holders(device_glob, pids=None):
    """[(pid, path)] of the processes (all readable ones, or only `pids`) with an open file matching device_glob."""
    holders = []
    for pid in (pids if pids is not None else proc_table().keys()):
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if fnmatch.fnmatch(target, device_glob):
                holders.append((pid, target))
    return holders


def signal_all(group, pids, sig):
    """sig to the process group `group` (None: no group) and to each of pids."""
    if group is not None:
        try:
            os.killpg(group, sig)
        except (ProcessLookupError, PermissionError):
            pass
    for pid in pids:
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


def stop_process_group(leader_pid, leader_start_ticks, stop_grace_s, device_glob):
    """TERM, wait, KILL; then the leftovers and device holders among the server's processes. Returns a report dict."""
    table = proc_table()
    report = { "leader_pid": leader_pid, "signals": [] }
    if leader_pid in table and table[leader_pid][3] != leader_start_ticks:
        # The pid was reused by another process: the server is gone, look only at what is left of its session.
        report["leader_pid_reused"] = True
        tree = { pid for pid, (_, sid, st, _) in table.items() if sid == leader_pid and pid != leader_pid and st != "Z" }
    else:
        tree = process_tree(leader_pid, table)
    report["pids_at_stop"] = sorted(tree)
    reused = report.get("leader_pid_reused", False)
    group = None if reused else leader_pid
    if tree:
        signal_all(group, tree, signal.SIGTERM)
        report["signals"].append("SIGTERM")
        deadline = time.time() + stop_grace_s
        while time.time() < deadline:
            reap(tree)
            tree |= set() if reused else process_tree(leader_pid)
            if not alive(tree):
                break
            time.sleep(1)
        left = alive(tree)
        if left:
            signal_all(group, left, signal.SIGKILL)
            report["signals"].append("SIGKILL")
            deadline = time.time() + 15
            while alive(left) and time.time() < deadline:
                reap(left)
                time.sleep(0.5)
        reap(tree)
    report["left"] = sorted(alive(tree))
    report["left_holding_device"] = device_holders(device_glob, report["left"])
    others = [ (pid, path) for pid, path in device_holders(device_glob) if pid not in tree ]
    report["other_device_holders"] = others     # other sessions' processes: reported, never touched
    report["stopped_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return report


# ---------- readiness

def http_ok(url, timeout_s=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            return response.status == 200
    except OSError:
        return False


def port_in_use(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex((host, int(port))) == 0


def wait_until_ready(url, process, timeout_s, log_path, interval_s=2):
    start = time.time()
    last_note = start
    print(f"Waiting for {url} to return HTTP 200 (at most {timeout_s} s); log: {log_path}")
    while time.time() - start < timeout_s:
        if process.poll() is not None:
            return f"the server exited with code {process.returncode} before it was ready"
        if http_ok(url):
            print(f"Server is up after {time.time() - start:.0f} s.")
            return None
        if time.time() - last_note >= 60:
            print(f"... still waiting, {time.time() - start:.0f} s")
            last_note = time.time()
        time.sleep(interval_s)
    return f"the server did not answer {url} with HTTP 200 in {timeout_s} s"


# ---------- recipe side

def check_host_server(server_command, server_venv):
    """The executable must exist on this host: the recipe never installs anything."""
    executable = shlex.split(server_command)[0]
    if not (os.path.isfile(executable) and os.access(executable, os.X_OK)):
        raise ValueError(f"the server executable {executable!r} does not exist here (server_venv {server_venv!r})")
    return f"host process: {executable}"


def host_environment(server_env, server_venv, server_path_extra=()):
    """The caller's environment without axs's PYTHONPATH and PYTHONHOME, with the venv activated as `source
    <venv>/bin/activate` does (VIRTUAL_ENV, PATH), then server_env on top. server_path_extra (folders) goes on PATH
    right after the venv's bin and before the caller's PATH: for a venv that takes executables from another venv
    (a venv that imports neuronx-cc from the stock DLAMI venv finds the neuronx-cc executable in that venv's bin)."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    front = [ server_path_extra ] if isinstance(server_path_extra, str) else list(server_path_extra or [])
    if server_venv and server_venv != "UNSET":
        env["VIRTUAL_ENV"] = server_venv
        front = [ os.path.join(server_venv, "bin") ] + front
    if front:
        env["PATH"] = os.pathsep.join(front + ([ env["PATH"] ] if env.get("PATH") else []))
    env.update({ name: str(value) for name, value in server_env.items() })
    return env


def start_host_server(inference_server, iteration, node_hosts, host_default_port, dp, dp_on_server,
                      run_in_docker, server_venv, server_env, server_env_dirs, port_in_model_args,
                      wait_for_server_path, wait_for_server_timeout_s, stop_grace_s, device_glob,
                      __query, newborn_entry_path, server_path_extra=(), newborn_entry=None):
    """The host-process counterpart of base_inference_server_recipe's get_node_list: one server on this host."""
    endpoints = [ (node_hosts[0], host_default_port) ] if dp_on_server else None
    if endpoints is None or len(node_hosts) != 1 or node_hosts[0] not in ("localhost", "127.0.0.1"):
        raise ValueError(f"a host-process server runs one server on this host (node_hosts {node_hosts}, dp {dp}, "
                         f"dp_on_server {dp_on_server})")
    host, port = endpoints[0]

    def give_up(message):
        newborn_entry.plant("running_server", False)
        newborn_entry.plant("server_started", False)
        newborn_entry.save(completed=newborn_entry.get("__completed"))
        raise RuntimeError(message)

    if port_in_use(host, port):
        give_up(f"port {port} on {host} is already in use: stop that server first")

    node_dir = os.path.join(newborn_entry_path, f"node_{host}_{port}")
    os.makedirs(node_dir, exist_ok=True)
    log_path = os.path.join(node_dir, "server.log")
    for name in server_env_dirs:     # mkdir -p of the cache folders
        os.makedirs(server_env[name], exist_ok=True)

    argv = shlex.split(run_in_docker) + ([ "--port", str(port) ] if port_in_model_args else [])
    env = host_environment(server_env, server_venv, server_path_extra)
    launch = { "argv": argv, "cwd": node_dir, "server_env": server_env, "server_venv": server_venv,
               "server_path_extra": server_path_extra, "PATH": env["PATH"], "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) }

    with open(log_path, "ab") as log:
        process = subprocess.Popen(argv, cwd=node_dir, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    leader_start_ticks = proc_table()[process.pid][3]
    launch["pid"] = process.pid
    launch_path = os.path.join(node_dir, "launch.json")
    with open(launch_path, "w") as f:
        json.dump(launch, f, indent=2)
    print(f"Started {argv[0]} as process group {process.pid}; log: {log_path}")

    newborn_entry.plant("server_pid", process.pid)
    newborn_entry.plant("server_pid_start_ticks", leader_start_ticks)
    newborn_entry.plant("server_log_path", log_path)
    newborn_entry.plant("server_launch_path", launch_path)
    newborn_entry.save(completed=newborn_entry.get("__completed"))

    problem = wait_until_ready(f"http://{host}:{port}{wait_for_server_path}", process, wait_for_server_timeout_s, log_path)
    if problem:
        report = stop_process_group(process.pid, leader_start_ticks, stop_grace_s, device_glob)
        newborn_entry.plant("stop_report", report)
        give_up(f"{problem}; stopped it ({report['signals']}, left {report['left']}); see {log_path}")

    name = f"host_pid_{process.pid}"
    node_list = [ (host, port, name) ]
    newborn_entry.plant("openai_host", host)
    newborn_entry.plant("openai_port", port)
    newborn_entry.plant("server_container_name", name)
    newborn_entry.plant("node_list", node_list)
    newborn_entry.plant("server_started", True)
    newborn_entry.save(completed=newborn_entry.get("__completed"))
    return node_list


# ---------- server entry side

def check_live_server(openai_host, openai_port, wait_for_server_path, server_pid, server_pid_start_ticks,
                      __entry__=None):
    """host:port, after checking that the recorded process is the server and answers."""
    table = proc_table()
    if server_pid not in table or table[server_pid][3] != server_pid_start_ticks or table[server_pid][2] == "Z":
        raise RuntimeError(f"server entry {__entry__.get_name()}: process {server_pid} is gone; clear the entry with "
                           f"`axs byname {__entry__.get_name()} , get stopped`")
    if not http_ok(f"http://{openai_host}:{openai_port}{wait_for_server_path}"):
        raise RuntimeError(f"server entry {__entry__.get_name()}: process {server_pid} does not answer on "
                           f"http://{openai_host}:{openai_port}{wait_for_server_path}")
    return f"{openai_host}:{openai_port}"


def stop_server(server_pid, server_pid_start_ticks, stop_grace_s, device_glob, __entry__=None):
    """Stop the server's processes, mark the entry as not running, record the stop report in the entry.
    Raises if any of the server's processes is left (the entry still says not running: nothing more can be done
    by axs, the leftover pids are in the message and in stop_report)."""
    report = stop_process_group(server_pid, server_pid_start_ticks, stop_grace_s, device_glob)
    __entry__.plant("stop_report", report)
    __entry__.plant("running_server", False)
    __entry__.save(completed=__entry__.get("__completed"))     # a plain save() would mark the entry incomplete
    with open(os.path.join(__entry__.get_path(), "stop_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if report["left"] or report["left_holding_device"]:
        raise RuntimeError(f"server process group {server_pid}: still running after {report['signals']}: "
                           f"{report['left']}; holding {device_glob}: {report['left_holding_device']}")
    return (f"stopped server process group {server_pid} ({', '.join(report['signals']) or 'already gone'}); "
            f"none of its {len(report['pids_at_stop'])} processes left, none holds {device_glob}")
