def drop_unset(value):
    """A null setting is left out of the client config, so that the client's own default applies."""
    if isinstance(value, dict):
        return {k: drop_unset(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [drop_unset(v) for v in value]
    return value

def get_config_path(config_dict, config_file_name, newborn_entry_path, seed_binding):
    """Write the client's config, and next to it seed_set.json: the seed set the config's ruleset
    pins, the targeted cohort and how both were chosen (Submission Rules 4.6)."""
    import json, yaml
    output_file = f"{newborn_entry_path}/{config_file_name}"
    with open(output_file, 'w') as f:
        yaml.dump(drop_unset(config_dict), f, sort_keys=False, default_flow_style=False)
    with open(f"{newborn_entry_path}/seed_set.json", 'w') as f:
        json.dump(seed_binding, f, indent=2)
    return output_file

def run_prepare(with_accuracy, prepare_needs_accuracy, __entry__=None):
    """Run the task's preparation step, unless it only serves the accuracy phase and that is off.
    A step that returns a non-zero exit code stops the run here, not later in the client.
    """
    if prepare_needs_accuracy and not with_accuracy:
        return "skipped: the accuracy phase is off"
    result = __entry__["prepare"]
    if isinstance(result, int) and not isinstance(result, bool) and result != 0:
        raise RuntimeError(f"the preparation step failed with exit code {result}")
    return result

def check_sha256sums(checks):
    """Check pinned inputs before a run: checks is a list of [directory, {file name: sha256}].
    A missing file or a different hash stops the run.
    """
    import hashlib, os
    checked = []
    for directory, sums in checks:
        for name, expected in sums.items():
            path = os.path.join(directory, name)
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"{path}: sha256 {digest.hexdigest()}, expected {expected}")
            checked.append(path)
    return f"sha256 OK: {', '.join(checked)}"

def check_run_results(newborn_entry_path):
    """The client exits 0 even when every request failed, or when an accuracy evaluation (such as an
    external SWE-bench run) did not complete: stop here in those cases, before point.yaml is written,
    so a broken run is not taken for a result.
    """
    import json, os
    report = []
    summary_path = os.path.join(newborn_entry_path, "performance", "result_summary.json")
    if os.path.exists(summary_path):
        summary = json.load(open(summary_path))
        issued, succeeded = summary.get("n_samples_issued"), summary.get("n_samples_succeeded")
        if issued and not succeeded:
            raise RuntimeError(f"none of the {issued} requests succeeded, see the errors in "
                               f"{os.path.join(newborn_entry_path, 'events.jsonl')}")
        report.append(f"{succeeded} of {issued} requests succeeded")
    accuracy_path = os.path.join(newborn_entry_path, "accuracy", "accuracy_results.json")
    if os.path.exists(accuracy_path):
        for score in json.load(open(accuracy_path)).get("accuracy_scores", []):
            if not score.get("complete", True):
                raise RuntimeError(f"the accuracy evaluation of {score['dataset_name']} did not complete, "
                                   f"see {os.path.join(newborn_entry_path, 'report.txt')}")
            report.append(f"{score['dataset_name']}: {score['score']}")
    return "; ".join(report) or "no results to check"

def make_dir(path):
    import os
    os.makedirs(path, exist_ok=True)
    return path

def get_extra_env(hf_home, hf_token, passthrough_env_keys):
    """HF_TOKEN reaches the client only when there is a token: the hf_token parameter if given,
    otherwise the caller's own HF_TOKEN (axs does not pass the caller's environment on).
    A literal "UNSET" token makes Hugging Face reject even public downloads.
    passthrough_env_keys names other variables of the caller's environment the client needs,
    such as secrets the config refers to as ${VAR} instead of holding them.
    """
    import os
    env = { "HF_HOME": hf_home }
    token = hf_token if hf_token != "UNSET" else os.environ.get("HF_TOKEN")
    if token:
        env["HF_TOKEN"] = token
    for key in passthrough_env_keys:
        if key in os.environ:
            env[key] = os.environ[key]
    return env

def get_hf_home():
    """The Hugging Face cache for the client's downloads: the caller's HF_HOME if set, otherwise
    the library's own default (~/.cache/huggingface), so that runs share one cache.
    """
    import os
    return os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")

def init_evaluation():
    import nltk
    nltk.download("punkt")
    nltk.download("punkt_tab")

def get_n_samples_to_issue(dataset_passes, perf_dataset_size):
    """The performance phase issues whole passes over the performance dataset: the rules
    require a positive integer multiple of the dataset size at every point.
    """
    return dataset_passes * perf_dataset_size

def get_metrics_tokenizer_workers(target_concurrency):
    import math
    return max(2, math.ceil(target_concurrency / 1024))

def get_server_keepalive_connections(target_concurrency):
    return target_concurrency * 2

def compute_regions(c_min, c_max):
    """The concurrency regions of endpoints_rules.md 5.4: Ultra Low is 1..c_min, then three
    regions of equal width in log2 space up to c_max, and a 10% margin above c_max.
    Python's round() is the banker's rounding the rules ask for.
    """
    import math
    interval = math.log2(c_max - c_min) / 3
    low_end = round(c_min + 2 ** interval)
    med_end = round(c_min + 2 ** (2 * interval))
    return [
        ("low_latency",      1,           c_min),
        ("low_concurrency",  c_min + 1,   low_end),
        ("med_concurrency",  low_end + 1, med_end),
        ("high_concurrency", med_end + 1, c_max),
        ("margin",           c_max + 1,   math.ceil(1.10 * c_max)),
    ]

def get_point_region(target_concurrency, c_min, c_max, submitters_choice):
    if submitters_choice:
        return "submitters_choice"
    for name, low, high in compute_regions(c_min, c_max):
        if low <= target_concurrency <= high:
            return name
    raise ValueError(f"concurrency {target_concurrency} is outside 1..{c_max} and its margin")

def get_min_duration_ms(target_concurrency, long_min_duration_ms):
    """endpoints_rules.md 6.2: 600 s up to concurrency 32, then long_min_duration_ms
    (1200 s for the legacy LLM benchmarks, 2400 s for the agentic ones).
    """
    return 600000 if target_concurrency <= 32 else long_min_duration_ms

def steady_state_block(result_summary_path, min_duration_ms):
    """The point.yaml steady_state block (endpoints_rules.md 4.4) from the client's verdict
    in result_summary.json, or None when the client wrote none.
    """
    import json, os
    if not os.path.exists(result_summary_path):
        return None
    ss = json.load(open(result_summary_path)).get("steady_state")
    if not ss:
        return None
    window = ss.get("window")
    block = {}
    if window:
        duration_s = (window["end_ns"] - window["start_ns"]) / 1e9
        passes = window["n_super_passes"]
        if passes < 4:
            block["status"] = "insufficient_passes"
        elif duration_s * 1000 < min_duration_ms:
            block["status"] = "insufficient_duration"
        else:
            block["status"] = "windowable"
        block["window"] = {
            "super_pass_start": window["sp_lo"],
            "super_pass_end": window["sp_hi"] - 1,
            "super_pass_size": ss["superpass_size"],
            "n_samples": window["n_samples"],
            "duration_s": duration_s,
        }
    else:
        block["status"] = "insufficient_passes" if ss["n_super_passes"] - ss["warmup"] >= 1 else "partial_dataset"
    if not ss["found"]:
        block["verdict"] = "not found"
    elif (ss.get("anomaly") or {}).get("detected"):
        block["verdict"] = "anomaly"
    elif ss.get("drifting_up"):
        block["verdict"] = "drifting_up"
    else:
        block["verdict"] = "STEADY STATE"
    return block

def warmup_declaration(events_path, target_concurrency, dataset_name, salt):
    """The point.yaml warmup block (endpoints_rules.md 6.3.3) from the client's events.jsonl:
    warmup requests are those issued after the warmup phase starts and before the performance
    phase; the duration runs from the first of them to session.start_performance_tracking
    (TEST_STARTED); a request counts as completed once a response arrived for it.
    The client's warmup phase issues performance-dataset samples at the run's load pattern.
    """
    import json
    in_warmup = False
    issued = set()
    answered = set()
    first_issue_ns = None
    test_started_ns = None
    with open(events_path) as f:
        for line in f:
            event = json.loads(line)
            kind = event["event_type"]
            if kind == "session.phase_start":
                in_warmup = (event["data"][1] == "warmup")
            elif kind == "session.start_performance_tracking" and test_started_ns is None:
                test_started_ns = event["timestamp_ns"]
            elif kind == "sample.issued" and in_warmup:
                issued.add(event["sample_uuid"])
                if first_issue_ns is None:
                    first_issue_ns = event["timestamp_ns"]
            elif kind in ("sample.recv_first", "sample.complete") and event["sample_uuid"] in issued:
                answered.add(event["sample_uuid"])
    if not issued or test_started_ns is None:
        raise ValueError(f"no warmup requests or no TEST_STARTED found in {events_path}")
    return {
        "duration_s": round((test_started_ns - first_issue_ns) / 1e9, 3),
        "requests_issued": len(issued),
        "requests_completed": len(answered),
        "data_source": f"{dataset_name}: samples of the performance dataset" + (", salted" if salt else ", NOT salted"),
        "concurrency": target_concurrency,
        "initialization_steps": [ "server started and passed its readiness check before the warmup" ],
        "logs_retained": True,
        "link_logs": "events.jsonl in the run folder",
    }

def write_submission_files(for_submission, newborn_entry_path, system_desc_path, target_concurrency,
                           c_min, c_max, submitters_choice, elect_offline, perf_dataset_size,
                           long_min_duration_ms, seed_binding, shared_src, shared_docs,
                           with_accuracy, point_info, division):
    """Write point.yaml and system_desc.json into the run folder, next to the client's output,
    so that `endpoints-submission-cli runs create --path <run folder>` finds all it needs.
    system_desc.json is the user's prefilled file, with max_supported_concurrency set to c_max.
    The load pattern, chunk streaming, agentic and warmup settings are taken from the client's
    resolved config.yaml in the run folder, so that point.yaml states what the client did.
    """
    if not for_submission:
        return None
    import json, os, yaml
    seed_set, target_cohort = seed_binding["seed_set"], seed_binding["target_cohort"]
    if system_desc_path == "UNSET" or not os.path.isfile(system_desc_path):
        raise ValueError(f"for_submission needs --system_desc_path=<prefilled system_desc.json>, got {system_desc_path}")
    if point_info == "UNSET":
        raise ValueError("this task defines no point_info, so it cannot produce point.yaml yet")

    config = yaml.safe_load(open(os.path.join(newborn_entry_path, "config.yaml")))
    settings = config["settings"]
    warmup = settings["warmup"]
    load_pattern = settings["load_pattern"]["type"]
    agentic = next((d["agentic_inference"] for d in config["datasets"]
                    if d["type"] == "performance" and d.get("agentic_inference")), None)
    min_duration_ms = get_min_duration_ms(target_concurrency, long_min_duration_ms)
    point = {
        "concurrency": target_concurrency,
        "region": get_point_region(target_concurrency, c_min, c_max, submitters_choice),
        "dataset": point_info["dataset"],
        "runtime_settings": {
            "load_pattern": load_pattern,
            "min_duration_ms": min_duration_ms,
            "stream_all_chunks": settings["client"]["stream_all_chunks"],
            "runtime": {
                "scheduler_rng_seed": seed_set["scheduler_rng_seed"],
                "sample_index_rng_seed": seed_set["sample_index_rng_seed"],
                "model_seed": seed_set["model_seed"],
            },
        },
        "warmup": warmup_declaration(os.path.join(newborn_entry_path, "events.jsonl"), target_concurrency,
                                     point_info["dataset_name"], warmup["salt"]) if warmup["enabled"] else {
            "duration_s": 0,
            "requests_issued": 0,
            "requests_completed": 0,
            "data_source": "none: no warmup",
            "concurrency": 0,
            "initialization_steps": [ "server started and passed its readiness check before TEST_STARTED" ],
        },
        "division": division,
        "max_supported_concurrency": c_max,
        "dataset_type": "Accuracy + Performance" if with_accuracy else "Performance",
        "offline": "elected" if elect_offline and target_concurrency == c_max else "none",
        "seed_set": seed_set["id"],
        "target_cohort": target_cohort,
    }
    # The submission's --shared-src and --shared-docs folders, as point.yaml must name them (8.3).
    if shared_src is not None:
        point["shared_src"] = shared_src
    if shared_docs is not None:
        point["shared_docs"] = shared_docs
    if agentic:
        # A trajectory count, not a query count: the agentic points state theirs here instead.
        point["runtime_settings"]["agentic_inference"] = {k: v for k, v in agentic.items() if k != "routing_headers"}
    else:
        point["runtime_settings"]["min_sample_count"] = perf_dataset_size
    if warmup["enabled"]:
        point["runtime_settings"]["warmup"] = warmup
    point.update({k: v for k, v in point_info.items() if k != "dataset"})
    steady_state = steady_state_block(os.path.join(newborn_entry_path, "performance", "result_summary.json"), min_duration_ms)
    if steady_state:
        point["steady_state"] = steady_state

    point_path = os.path.join(newborn_entry_path, "point.yaml")
    with open(point_path, "w") as f:
        yaml.safe_dump(point, f, sort_keys=False, default_flow_style=False)

    system_desc = json.load(open(system_desc_path))
    system_desc["max_supported_concurrency"] = c_max
    with open(os.path.join(newborn_entry_path, "system_desc.json"), "w") as f:
        json.dump(system_desc, f, indent=2)
    return point_path


# --- Seed sets (Submission Rules §4.2 calendar, §4.6 seed rotation, endpoints_rules.md §9.1) ---------------

def cohort_dates(year, month):
    """The two cohort dates of a month (§4.2): its 1st and 3rd Wednesday, as (cohort id, date)."""
    import datetime
    first = datetime.date(year, month, 1)
    first_wednesday = first + datetime.timedelta(days=(2 - first.weekday()) % 7)
    return [ (f"{year:04d}-{month:02d}-C0", first_wednesday),
             (f"{year:04d}-{month:02d}-C1", first_wednesday + datetime.timedelta(days=14)) ]

def cohort_on_or_after(day):
    """The first cohort whose publication date is on or after day."""
    year, month = day.year, day.month
    while True:
        for cohort_id, date in cohort_dates(year, month):
            if date >= day:
                return cohort_id, date
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)

def parse_cohort(value):
    import re
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])-C[01]", value):
        raise ValueError(f"not a cohort id (YYYY-MM-C0 or YYYY-MM-C1): {value!r}")
    return value

def load_seed_sets(seedset_path):
    """seedset.yaml of endpoints_policies: {id: {seeds..., cohorts: [...]}} and the cohort version."""
    import yaml
    data = yaml.safe_load(open(seedset_path))["cohort"]
    sets = {}
    for s in data["seed_sets"]:
        if not s.get("cohorts"):
            raise ValueError(f"{seedset_path}: seed set {s['id']} has no cohorts: window, so its adoption cannot be checked")
        sets[str(s["id"])] = s
    return sets, str(data["version"])

def seed_set_record(seed_set, version):
    published = seed_set["cohorts"][0]
    return {
        "id": str(seed_set["id"]),
        "cohort": published,
        "adoptable_for": list(seed_set["cohorts"]),
        "scheduler_rng_seed": seed_set["scheduler_rng_seed"],
        "sample_index_rng_seed": seed_set["sample_index_rng_seed"],
        "model_seed": seed_set["model_seed"],
        "ruleset": f"mlperf-endpoints-v{version}-{published}-{seed_set['id']}",
    }

def resolve_seed_binding_core(seedset_path, binding_path, for_submission, seed_set_id, target_cohort,
                              today, lead_days):
    """Which seed set a run uses, and the cohort it targets.

    A submission binds to one seed set at its first point (§4.6). binding_path is that binding: when it
    exists, the run takes its set and target cohort, and stops if it asks for another set or cohort, or
    if the bound set is no longer in seedset.yaml (or its seeds changed). Adoption is not checked again:
    the binding outlives the set's adoption window.

    Without a binding the run picks: the target cohort is target_cohort, or the first cohort date at
    least lead_days after today (§4.2 calendar); the set is seed_set_id, or the newest set adoptable for
    the target cohort (§9.1: published for it or one of the three before it). With for_submission the
    pick is written to binding_path, so it is made once per submission, by its first point.
    """
    import datetime, json, os
    sets, version = load_seed_sets(seedset_path)
    current_cohort = cohort_on_or_after(today)[0]

    if binding_path and os.path.exists(binding_path):
        bound = json.load(open(binding_path))
        bound_id, bound_target = bound["seed_set"]["id"], bound["target_cohort"]
        if seed_set_id not in (None, "UNSET") and str(seed_set_id) != bound_id:
            raise RuntimeError(f"this submission is bound to seed set {bound_id} ({binding_path}); "
                               f"this point asks for seed set {seed_set_id}. Every point of a submission "
                               f"must use the set its first point bound (Submission Rules 4.6).")
        if target_cohort not in (None, "UNSET") and target_cohort != bound_target:
            raise RuntimeError(f"this submission targets cohort {bound_target} ({binding_path}); "
                               f"this point asks for {target_cohort}.")
        if bound_id not in sets:
            raise RuntimeError(f"seed set {bound_id}, bound by this submission ({binding_path}), is absent "
                               f"from {seedset_path}: the checker would fail seed-set-membership.")
        record = seed_set_record(sets[bound_id], version)
        for key in ("scheduler_rng_seed", "sample_index_rng_seed", "model_seed"):
            if record[key] != bound["seed_set"][key]:
                raise RuntimeError(f"seed set {bound_id}: {key} is {record[key]} in {seedset_path} but "
                                   f"{bound['seed_set'][key]} in the binding {binding_path}")
        return { **bound, "current_cohort": current_cohort, "source": "binding", "seedset_path": seedset_path }

    if target_cohort in (None, "UNSET"):
        target_cohort, target_date = cohort_on_or_after(today + datetime.timedelta(days=int(lead_days)))
        how = f"first cohort date on or after {today} + {lead_days} days ({target_date})"
    else:
        target_cohort = parse_cohort(target_cohort)
        how = "given"
    adoptable = sorted((s for s in sets.values() if target_cohort in s["cohorts"]), key=lambda s: s["cohorts"][0])
    if seed_set_id not in (None, "UNSET"):
        chosen = sets.get(str(seed_set_id))
        if chosen is None:
            raise RuntimeError(f"seed set {seed_set_id} is not in {seedset_path} (sets: {', '.join(sets)})")
        if chosen not in adoptable:
            raise RuntimeError(f"seed set {seed_set_id} is adoptable for {', '.join(chosen['cohorts'])}, "
                               f"not for the target cohort {target_cohort}")
    elif adoptable:
        chosen = adoptable[-1]
    else:
        windows = "; ".join(f"{i}: {', '.join(s['cohorts'])}" for i, s in sets.items())
        raise RuntimeError(f"no seed set in {seedset_path} is adoptable for the target cohort {target_cohort} "
                           f"({windows}). Use a newer endpoints_policies commit, or give target_cohort.")
    binding = {
        "seed_set": seed_set_record(chosen, version),
        "target_cohort": target_cohort,
        "target_cohort_from": how,
        "chosen": "given seed_set_id" if seed_set_id not in (None, "UNSET") else "newest set adoptable for the target cohort",
        "picked_on": str(today),
    }
    if for_submission:
        os.makedirs(os.path.dirname(binding_path), exist_ok=True)
        with open(binding_path, "x") as f:       # "x": two first points cannot both bind
            json.dump(binding, f, indent=2)
        source = "new binding"
    else:
        source = "picked, not bound (not for submission)"
    return { **binding, "current_cohort": current_cohort, "source": source, "seedset_path": seedset_path }

def get_today(today):
    """The calendar date for the cohort arithmetic: today in Pacific Time (§4.2 publishes at 8:00 PT),
    or the given YYYY-MM-DD."""
    import datetime
    if today not in (None, "UNSET"):
        return datetime.date.fromisoformat(str(today))
    from zoneinfo import ZoneInfo
    return datetime.datetime.now(ZoneInfo("America/Los_Angeles")).date()

def get_seed_binding_path(submission_name, seed_binding_dir, __entry__=None):
    import os
    if submission_name in (None, "UNSET"):
        return None
    if seed_binding_dir in (None, "UNSET"):
        seed_binding_dir = os.path.join(__entry__.get_kernel().work_collection().get_path(), "endpoints_seed_bindings")
    return os.path.join(seed_binding_dir, f"{submission_name}.json")

def resolve_seed_binding(seedset_path, seed_binding_path, for_submission, submission_name, seed_set_id,
                         target_cohort, today, target_cohort_lead_days):
    if for_submission and seed_binding_path is None:
        raise ValueError("for_submission+ needs submission_name=<name>: a submission binds its seed set once, "
                         "at its first point, and every later point must find that binding (Submission Rules 4.6)")
    return resolve_seed_binding_core(seedset_path, seed_binding_path, for_submission, seed_set_id, target_cohort,
                                     get_today(today), target_cohort_lead_days)
