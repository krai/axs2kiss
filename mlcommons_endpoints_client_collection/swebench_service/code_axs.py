"""The upstream SWE-bench service (mlcommons/endpoints, src/inference_endpoint/evaluation/swebench_service)
as a background process: its venv is built by uv from the service's own uv.lock, and each running
service is an entry that records the process and stops it.
"""

import os


def clean_env():
    """The caller's environment without axs's PYTHONPATH, which would leak into the service's venv."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def make_venv(uv_bin_dir, python_path, service_project_dir, newborn_entry_path):
    """uv sync --frozen of the service project into <entry>/venv, with axs's Python."""
    import subprocess
    venv_dir = os.path.join(newborn_entry_path, "venv")
    env = clean_env()
    env["UV_PROJECT_ENVIRONMENT"] = venv_dir
    cmd = [ os.path.join(uv_bin_dir, "uv"), "sync", "--frozen", "--python", python_path, "--project", service_project_dir ]
    print("Building the SWE-bench service venv: " + " ".join(cmd))
    subprocess.run(cmd, env=env, check=True)
    return venv_dir


def wait_for_health(service_url, timeout_s, process=None, log_path=None):
    import time, urllib.request
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"the SWE-bench service exited with code {process.returncode}, see {log_path}")
        try:
            with urllib.request.urlopen(f"{service_url}/health", timeout=5) as response:
                if response.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(2)
    return False


def start_service(venv_python, host, port, service_url, health_timeout_s, __entry__=None):
    """Start the service in the background and wait for GET /health.
    With SWEBENCH_SERVICE_AUTH_TOKEN in the caller's environment the service requires it; without it the
    service runs unauthenticated, which is allowed only on the loopback interface.
    The token is passed on the command line, as upstream documents, and is never stored in the entry.
    A start that fails marks the entry as not running, so that the next query starts a new service.
    """
    try:
        pid, log_path = launch(venv_python, host, port, service_url, health_timeout_s, __entry__.get_path())
    except Exception:
        __entry__.plant("running", False)
        __entry__.save()
        raise
    __entry__.plant("pid", pid)
    __entry__.plant("log_path", log_path)
    __entry__.save()
    print(f"The SWE-bench service is up (pid {pid}).")
    return __entry__


def launch(venv_python, host, port, service_url, health_timeout_s, entry_path):
    import subprocess
    token = os.environ.get("SWEBENCH_SERVICE_AUTH_TOKEN")
    if not token and host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"an unauthenticated SWE-bench service must listen on 127.0.0.1, not {host}: "
                         "export SWEBENCH_SERVICE_AUTH_TOKEN to serve it on another interface")
    log_path = os.path.join(entry_path, "service.log")
    cmd = [ venv_python, "-m", "swebench_service", "--host", host, "--port", str(port),
            "--artifact-root", os.path.join(entry_path, "artifacts") ]
    cmd += [ "--auth-token", token ] if token else [ "--allow-unauthenticated" ]
    # The service runs the agent as `mini-extra` by name: put the venv's bin first on PATH, as `uv run` does.
    env = clean_env()
    venv_bin = os.path.dirname(venv_python)
    env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = os.path.dirname(venv_bin)
    print(f"Starting the SWE-bench service on {service_url}, log: {log_path}")
    with open(log_path, "ab") as log:
        process = subprocess.Popen(cmd, cwd=entry_path, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    if not wait_for_health(service_url, health_timeout_s, process, log_path):
        stop_process(process.pid)
        raise RuntimeError(f"the SWE-bench service did not become healthy in {health_timeout_s} s, see {log_path}")
    return process.pid, log_path


def check_service(service_url, pid, __entry__=None):
    """The service URL, after checking that the recorded process still answers."""
    if not wait_for_health(service_url, 10):
        raise RuntimeError(f"the SWE-bench service entry {__entry__.get_name()} (pid {pid}) is not answering on "
                           f"{service_url}: clear it with `axs byname {__entry__.get_name()} , get stopped`")
    return service_url


def stop_process(pid, grace_s=30):
    import signal, time
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + grace_s
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stop_service(pid, __entry__=None):
    """Stop the service's process group and mark the entry as not running."""
    stop_process(pid)
    __entry__.plant("running", False)
    __entry__.save(completed=__entry__.get("__completed"))   # a plain save() would mark the entry incomplete
    return f"stopped the SWE-bench service (pid {pid})"
