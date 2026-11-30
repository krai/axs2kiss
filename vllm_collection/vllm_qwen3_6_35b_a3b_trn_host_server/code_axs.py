"""The Qwen3.6-35B-A3B server on one Trainium2 device as a host process.

vLLM 0.29.0 with vllm-neuron from krai/vllm-neuron branch krai_qwen3_6_35b_a3b_trn2 (gregnetau/vllm-neuron qwen3_5-mrv2 at
6673b795 plus KRAI's changes), started from a venv that loads that checkout as an editable install. The query
parameters (see README.md) give the server's options, the neuron config and the exported environment; the start
checks the checkout, the venv, the compiler, the optional queue overlay and the configuration's cache folder.
"""

import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess

UNFUSED_DECODE_ENV = "VLLM_NEURON_QWEN3_5_MOE_UNFUSED_DECODE"
FP8_FUSED_DECODE_ENV = "VLLM_NEURON_QWEN3_5_MOE_FP8_FUSED_DECODE"
KV_CAP_ENV = "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION"
KV_CAP_RANGE = (0.05, 0.40)         # exclusive low, inclusive high
SCHED_ENV = "VLLM_NEURON_SCHED_CACHE_AWARE"


def as_int_list(value, name):
    """A bucket list from a query: 1 (one number), [1, 2, 4] (key:=1:2:4) or "none" / [] (leave the option out)."""
    if value in ("none", "UNSET", None, []):
        return []
    values = value if isinstance(value, list) else [ value ]
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values):
        raise ValueError(f"{name} must be positive integers (one value, or key:=a:b:c in a query), got {value!r}")
    return values


def as_switch(value, name):
    """0 or 1 from a query (name=1, name+ and name- also work)."""
    if value is True or value == 1:
        return 1
    if value is False or value == 0:
        return 0
    raise ValueError(f"{name} must be 0 or 1, got {value!r}")


def format_gmu(gpu_memory_utilization):
    """GMU as passed to vLLM ("0.90", not 0.9): two decimals when that is exact."""
    gmu = float(gpu_memory_utilization)
    if not 0 < gmu <= 1:
        raise ValueError(f"gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization!r}")
    return f"{gmu:.2f}" if abs(round(gmu, 2) - gmu) < 1e-12 else repr(gmu)


def get_qwen_settings(max_model_len, max_num_seqs, max_num_batched_tokens, gpu_memory_utilization, block_size,
                      kv_cache_dtype, prefix_caching, seqs_buckets, decode_ctx_buckets, decode_interleave,
                      language_model_only, optimization_level, tp, served_model_name, fp8_experts,
                      moe_unfused_decode, fp8_fused_decode):
    """The server settings, checked: one dict that the flags, the options, the environment and the cache key use."""
    for name, value in (("max_model_len", max_model_len), ("max_num_seqs", max_num_seqs),
                        ("max_num_batched_tokens", max_num_batched_tokens), ("tp", tp)):
        if not (isinstance(value, int) and value > 0):
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if kv_cache_dtype not in ("auto", "fp8", "bfloat16"):
        raise ValueError(f"kv_cache_dtype must be auto, fp8 or bfloat16, got {kv_cache_dtype!r}")
    if not (isinstance(block_size, int) and block_size >= 0):
        raise ValueError(f"block_size must be 0 (vLLM default) or a positive integer, got {block_size!r}")
    seqs = as_int_list(seqs_buckets, "seqs_buckets") or [ max_num_seqs ]
    if max(seqs) != max_num_seqs:
        raise ValueError(f"the largest of seqs_buckets {seqs} must equal max_num_seqs {max_num_seqs}")
    interleave = None if decode_interleave in ("none", "UNSET", None) else decode_interleave
    if interleave is not None and not (isinstance(interleave, int) and interleave >= 0):
        raise ValueError(f"decode_interleave must be a non-negative integer or none, got {decode_interleave!r}")
    fp8 = as_switch(fp8_experts, "fp8_experts")
    unfused = as_switch(moe_unfused_decode, "moe_unfused_decode")
    fused_fp8 = as_switch(fp8_fused_decode, "fp8_fused_decode")
    if fp8 and unfused:
        raise ValueError("moe_unfused_decode=1 is for BF16 experts; FP8 experts choose their decode path with "
                         "fp8_fused_decode (0: unfused, 1: fused)")
    if fused_fp8 and not fp8:
        raise ValueError("fp8_fused_decode=1 needs fp8_experts=1 (BF16 experts decode fused unless "
                         "moe_unfused_decode=1)")
    return {
        "max_model_len": max_model_len, "max_num_seqs": max_num_seqs, "prefill_bucket": max_num_batched_tokens,
        "gmu": format_gmu(gpu_memory_utilization), "block_size": block_size, "kv_cache_dtype": kv_cache_dtype,
        "prefix_caching": bool(prefix_caching), "seqs_buckets": seqs,
        "decode_ctx_buckets": as_int_list(decode_ctx_buckets, "decode_ctx_buckets"), "decode_interleave": interleave,
        "language_model_only": bool(language_model_only), "optimization_level": optimization_level, "tp": tp,
        "served_model_name": served_model_name,
        "fp8_experts": fp8, "moe_unfused_decode": unfused, "fp8_fused_decode": fused_fp8,
    }


def get_qwen_server_flags(qwen_settings):
    """The prefix-caching switch, the tool choice; --language-model-only only when asked."""
    return {
        "enable-prefix-caching":        qwen_settings["prefix_caching"],
        "no-enable-prefix-caching":     not qwen_settings["prefix_caching"],
        "enable-auto-tool-choice":      True,
        "language-model-only":          qwen_settings["language_model_only"],
    }


def get_qwen_server_params(qwen_settings):
    """The options with values, in order (the base recipe writes the flags first, then these, then --port). Dict
    values are written as compact JSON by the base recipe. FP8 experts add "quantization": "fp8" to the neuron config."""
    s = qwen_settings
    params = {}
    if s["block_size"]:
        params["block-size"] = s["block_size"]
    neuron_config = { "num_batched_tokens_buckets": [ s["prefill_bucket"] ], "num_seqs_buckets": s["seqs_buckets"] }
    if s["decode_ctx_buckets"]:
        neuron_config["decode_context_length_buckets"] = s["decode_ctx_buckets"]
    if s["decode_interleave"] is not None:
        neuron_config["decode_steps_between_prefill_chunks"] = s["decode_interleave"]
    if s["fp8_experts"]:
        neuron_config["quantization"] = "fp8"
    params.update({
        "served-model-name":            s["served_model_name"],
        "tensor-parallel-size":         s["tp"],
        "max-model-len":                s["max_model_len"],
        "max-num-seqs":                 s["max_num_seqs"],
        "max-num-batched-tokens":       s["prefill_bucket"],
        "gpu-memory-utilization":       s["gmu"],
        "kv-cache-dtype":               s["kv_cache_dtype"],
        "optimization-level":           s["optimization_level"],
        "limit-mm-per-prompt":          { "image": 0, "video": 0 },
        "tool-call-parser":             "qwen3_coder",
        "reasoning-parser":             "qwen3",
        "additional-config":            { "neuron_config": neuron_config },
    })
    return params


def get_kv_cap_fraction_value(kv_cap_fraction):
    """The KV budget cap fraction as the string the server reads. vllm-neuron sizes the KV pool per core as
    min(HBM x GMU - weights, HBM x GMU x fraction); a number in (0.05, 0.40]."""
    try:
        if isinstance(kv_cap_fraction, bool):
            raise ValueError
        x = float(kv_cap_fraction)
    except (TypeError, ValueError):
        raise ValueError(f"kv_cap_fraction must be a number in (0.05, 0.40], got {kv_cap_fraction!r}")
    low, high = KV_CAP_RANGE
    if not (math.isfinite(x) and low < x <= high):
        raise ValueError(f"kv_cap_fraction must be in ({low}, {high:.2f}] ({KV_CAP_ENV}), got {kv_cap_fraction!r}")
    return f"{x:.2f}" if abs(round(x, 2) - x) < 1e-12 else repr(x)


def get_sched_cache_aware_value(sched_cache_aware):
    """The value of VLLM_NEURON_SCHED_CACHE_AWARE: "0" (off) for 0 / UNSET / none, else "P5,<age_s>,<k>" from
    sched_cache_aware=P5[-<age_s>[-<k>]] (a query value cannot hold commas). age_s in [0, 3600], k in [1, 100]; the
    overlay parses the same form and refuses anything else."""
    if sched_cache_aware in ("UNSET", "none", None, "", 0, "0"):
        return "0"
    m = re.fullmatch(r"P5(?:-(\d+(?:\.\d+)?))?(?:-(\d+))?", str(sched_cache_aware))
    if not m:
        raise ValueError(f"sched_cache_aware must be P5[-<age_s>[-<k>]] or 0, got {sched_cache_aware!r}")
    age = float(m.group(1)) if m.group(1) else 600.0
    k = int(m.group(2)) if m.group(2) else 3
    if not (0.0 <= age <= 3600.0 and 1 <= k <= 100):
        raise ValueError(f"sched_cache_aware: age_s in [0, 3600] and k in [1, 100], got {sched_cache_aware!r}")
    age_text = str(int(age)) if age.is_integer() else str(age)
    return f"P5,{age_text},{k}"


def get_server_env_dirs(server_env_cache_subdirs):
    """The cache folders to create before the start."""
    return list(server_env_cache_subdirs.keys())


def get_qwen_cache_key(qwen_settings, server_env_fixed, model_path, vllm_neuron_base_commit, vllm_neuron_diff_sha256):
    """What the compiled graphs and the KV layout of one server configuration depend on: the settings (including
    GMU and prefix caching, which vLLM's own cache hash leaves out), the fixed environment (with the KV budget cap
    fraction), the model and the vllm-neuron source. The queue order is not in it: it changes no graph."""
    return { "settings": qwen_settings, "env": server_env_fixed, "model_path": model_path,
             "vllm_neuron_base_commit": vllm_neuron_base_commit, "vllm_neuron_diff_sha256": vllm_neuron_diff_sha256 }


def get_qwen_vllm_cache_root(vllm_cache_root, neuron_cache_dir, qwen_cache_key):
    """vllm_cache_root if given, else
    <neuron_cache_dir>/vllm-qwen36/L<len>-s<seqs>-<bf16|fp8>-<fused|unfused>-kv<fraction>-<8 hex of the key>."""
    if vllm_cache_root != "UNSET":
        return vllm_cache_root
    digest = hashlib.sha256(json.dumps(qwen_cache_key, sort_keys=True).encode()).hexdigest()[:8]
    s = qwen_cache_key["settings"]
    experts = "fp8" if s["fp8_experts"] else "bf16"
    unfused = s["moe_unfused_decode"] or (s["fp8_experts"] and not s["fp8_fused_decode"])
    decode = "unfused" if unfused else "fused"
    kv = qwen_cache_key["env"][KV_CAP_ENV]
    return os.path.join(neuron_cache_dir, "vllm-qwen36",
                        f"L{s['max_model_len']}-s{s['max_num_seqs']}-{experts}-{decode}-kv{kv}-{digest}")


def get_qwen_server_env(server_env_fixed, server_env_cache_subdirs, neuron_cache_dir, qwen_vllm_cache_root,
                        qwen_settings, sched_cache_aware_value):
    """The fixed exports, the cache variables under neuron_cache_dir with this configuration's own VLLM_CACHE_ROOT,
    and the MoE decode and queue knobs, always set ("0" or a value) so that a caller's export cannot change the
    configuration. No PYTHONPATH: the host start removes the caller's, and the server runs from its own venv."""
    env = dict(server_env_fixed)
    for name, subdir in server_env_cache_subdirs.items():
        env[name] = os.path.join(neuron_cache_dir, subdir)
    env["VLLM_CACHE_ROOT"] = qwen_vllm_cache_root
    env[UNFUSED_DECODE_ENV] = str(qwen_settings["moe_unfused_decode"])
    env[FP8_FUSED_DECODE_ENV] = str(qwen_settings["fp8_fused_decode"])
    env[SCHED_ENV] = sched_cache_aware_value
    if "PYTHONPATH" in env or "PYTHONHOME" in env:
        raise ValueError("the server runs from its own venv: server_env must not set PYTHONPATH or PYTHONHOME")
    return env


def site_packages(server_venv):
    return glob.glob(os.path.join(server_venv, "lib", "python3*", "site-packages"))


def editable_src_paths(server_venv):
    """The folders that the venv's editable vllm_neuron install puts on sys.path."""
    paths = []
    for sp in site_packages(server_venv):
        for pth in glob.glob(os.path.join(sp, "__editable__.vllm_neuron-*.pth")):
            with open(pth) as f:
                paths += [ line.strip() for line in f if line.strip() and not line.startswith("import ") ]
    return paths


def check_sched_overlay(server_venv, sched_cache_aware_value, sched_overlay_sha256):
    """With the queue order on, the venv must import the queue overlay at start-up: a .pth line `import <module>`
    whose <module>.py, next to it, has the SHA-256 sched_overlay_sha256. Off: nothing to check."""
    if sched_cache_aware_value == "0":
        return "cache-aware queue off"
    for sp in site_packages(server_venv):
        for pth in sorted(glob.glob(os.path.join(sp, "*.pth"))):
            with open(pth) as f:
                modules = [ line.split()[1] for line in f if re.fullmatch(r"import \w+\s*", line) ]
            for module in modules:
                path = os.path.join(sp, module + ".py")
                if os.path.isfile(path):
                    with open(path, "rb") as m:
                        if hashlib.sha256(m.read()).hexdigest() == sched_overlay_sha256:
                            return f"cache-aware queue {sched_cache_aware_value} (overlay {path})"
    raise ValueError(f"sched_cache_aware is set but server_venv {server_venv} imports no queue overlay with SHA-256 "
                     f"{sched_overlay_sha256} from a .pth file (see README.md); or pass sched_cache_aware=0")


def check_qwen_server(server_venv, vllm_neuron_src_path, vllm_neuron_base_commit, vllm_neuron_diff_sha256,
                      model_path, neuron_cache_dir, qwen_vllm_cache_root, qwen_cache_key, sched_cache_aware_value,
                      sched_overlay_sha256, server_path_extra=()):
    """Before the start: the folders exist; the venv loads vllm_neuron from the checkout as an editable install; the
    checkout descends from the base commit and `git diff <base>` has the expected SHA-256 (a checkout of
    krai/vllm-neuron krai_qwen3_6_35b_a3b_trn2, or the base with the patch applied and new files added with `git add -N`); the
    neuronx-cc executable is on the server's PATH; the queue overlay is there when the queue order is on; then the
    configuration's VLLM_CACHE_ROOT records its key, and an existing one must hold the same key."""
    for name, path in (("server_venv", server_venv), ("model_path", model_path), ("neuron_cache_dir", neuron_cache_dir)):
        if path == "UNSET" or not os.path.isdir(path):
            raise ValueError(f"{name} must name an existing folder on this host, got {path!r}")
    editable = editable_src_paths(server_venv)
    if vllm_neuron_src_path == "UNSET":
        if len(editable) != 1:
            raise ValueError(f"server_venv {server_venv} has no single editable vllm_neuron install ({editable}); "
                             f"pass vllm_neuron_src_path")
        vllm_neuron_src_path = editable[0]
    if os.path.realpath(vllm_neuron_src_path) not in { os.path.realpath(p) for p in editable }:
        raise ValueError(f"server_venv {server_venv} does not load vllm_neuron from {vllm_neuron_src_path} "
                         f"(editable install paths: {editable})")
    if not os.path.isdir(os.path.join(vllm_neuron_src_path, "vllm_neuron", "model", "qwen3_5")):
        raise ValueError(f"vllm_neuron_src_path {vllm_neuron_src_path!r} holds no vllm_neuron/model/qwen3_5")
    git = [ "git", "-C", vllm_neuron_src_path ]
    head = subprocess.run(git + [ "rev-parse", "HEAD" ], capture_output=True, text=True, check=True).stdout.strip()
    if subprocess.run(git + [ "merge-base", "--is-ancestor", vllm_neuron_base_commit, "HEAD" ]).returncode != 0:
        raise ValueError(f"{vllm_neuron_src_path} (HEAD {head}) does not descend from {vllm_neuron_base_commit}")
    diff = subprocess.run(git + [ "diff", vllm_neuron_base_commit ], capture_output=True, check=True).stdout
    diff_sha = hashlib.sha256(diff).hexdigest()
    if diff_sha != vllm_neuron_diff_sha256:
        raise ValueError(f"`git diff {vllm_neuron_base_commit[:8]} | sha256sum` of {vllm_neuron_src_path} is {diff_sha}, "
                         f"expected vllm_neuron_diff_sha256 {vllm_neuron_diff_sha256}")
    extra = [ server_path_extra ] if isinstance(server_path_extra, str) else list(server_path_extra or [])
    compiler_path = os.pathsep.join([ os.path.join(server_venv, "bin") ] + extra)
    compiler = shutil.which("neuronx-cc", path=compiler_path)
    if compiler is None:
        raise ValueError(f"no neuronx-cc executable in {compiler_path!r}: the server's first compile would fail; "
                         f"pass server_path_extra:=<the stock Neuron venv's bin>")
    sched = check_sched_overlay(server_venv, sched_cache_aware_value, sched_overlay_sha256)

    os.makedirs(qwen_vllm_cache_root, exist_ok=True)
    key_path = os.path.join(qwen_vllm_cache_root, "axs_cache_key.json")
    if os.path.exists(key_path):
        with open(key_path) as f:
            recorded = json.load(f)
        if recorded != json.loads(json.dumps(qwen_cache_key)):
            raise ValueError(f"VLLM_CACHE_ROOT {qwen_vllm_cache_root} was made for another server configuration "
                             f"(see {key_path}); use a fresh vllm_cache_root")
    else:
        with open(key_path, "w") as f:
            json.dump(qwen_cache_key, f, indent=2, sort_keys=True)
    return (f"vllm-neuron {vllm_neuron_src_path} at {head[:8]}, diff {diff_sha[:8]}, venv {server_venv}, neuronx-cc "
            f"{compiler}; {sched}; VLLM_CACHE_ROOT {qwen_vllm_cache_root}")
