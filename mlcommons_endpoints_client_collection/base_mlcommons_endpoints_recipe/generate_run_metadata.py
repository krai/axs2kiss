#!/usr/bin/env python3
"""
Parse a benchmark result directory and emit a populated result JSON.

Usage:
    python parse_bench_report.py <result_dir> [--out run_metadata.json] [options]

Reads automatically from the directory:
  - report.txt       → all measured latency/throughput fields
  - data_axs.json    → parallelism, concurrency, batch, run date
  - config.yaml      → config_summary (name + SHA-1 hash), link_config

All parallelism degrees default to "1" if not present in data_axs.json.
CLI flags override anything parsed from files.
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find(pattern: str, text: str, group: int = 1, flags: int = 0) -> str:
    m = re.search(pattern, text, flags)
    return m.group(group).strip() if m else ""


def _section(header: str, text: str) -> str:
    """Extract the block of lines under a given section header."""
    pattern = rf"{re.escape(header)}\s*\n(.*?)(?=\n[A-Z]|\Z)"
    m = re.search(pattern, text, re.DOTALL)
    return m.group(1) if m else ""


def _percentile(section_text: str, pct: str) -> str:
    m = re.search(rf"^\s*{re.escape(pct)}:\s+([\d.]+)", section_text, re.MULTILINE)
    return m.group(1) if m else ""


# ---------------------------------------------------------------------------
# report.txt parser
# ---------------------------------------------------------------------------

def parse_report(text: str) -> dict:
    result = {}

    # Top-level summary
    result["measured_total_requests"] = _find(r"Total samples succeeded:\s+([\d,]+)", text).replace(",", "")
    result["measured_run_duration"]   = _find(r"Duration:\s+([\d.]+)\s+seconds", text)
    result["qps"]                     = _find(r"QPS:\s+([\d.]+)", text)
    result["system_tps"]              = _find(r"TPS:\s+([\d.]+)", text)

    # Total output tokens
    total_req       = int(result["measured_total_requests"]) if result["measured_total_requests"] else None
    avg_out_tok_str = _find(r"Output sequence lengths:.*?Avg\.:\s+([\d.]+)", text, flags=re.DOTALL)
    if total_req and avg_out_tok_str:
        result["measured_total_output_tokens"] = str(round(total_req * float(avg_out_tok_str)))
    else:
        result["measured_total_output_tokens"] = ""

    # TTFT
    ttft_block = _section("TTFT:", text)
    result["measured_latency_ttft_min"]     = _find(r"Min:\s+([\d.]+)", ttft_block)
    result["measured_latency_ttft_average"] = _find(r"Avg\.:\s+([\d.]+)", ttft_block)
    result["measured_latency_ttft_p50"]     = _percentile(ttft_block, "50.0")
    result["measured_latency_ttft_p90"]     = _percentile(ttft_block, "90.0")
    result["measured_latency_ttft_p95"]     = _percentile(ttft_block, "95.0")
    result["measured_latency_ttft_p99"]     = _percentile(ttft_block, "99.0")
    result["measured_latency_ttft_p999"]    = _percentile(ttft_block, "99.9")
    result["measured_latency_ttft_max"]     = _find(r"Max:\s+([\d.]+)", ttft_block)
    result["ttft"]                          = result["measured_latency_ttft_p50"]

    # TPOT
    tpot_block = _section("TPOT:", text)
    result["measured_latency_tpot_min"]     = _find(r"Min:\s+([\d.]+)", tpot_block)
    result["measured_latency_tpot_average"] = _find(r"Avg\.:\s+([\d.]+)", tpot_block)
    result["measured_latency_tpot_p50"]     = _percentile(tpot_block, "50.0")
    result["measured_latency_tpot_p90"]     = _percentile(tpot_block, "90.0")
    result["measured_latency_tpot_p95"]     = _percentile(tpot_block, "95.0")
    result["measured_latency_tpot_p99"]     = _percentile(tpot_block, "99.0")
    result["measured_latency_tpot_p999"]    = _percentile(tpot_block, "99.9")
    result["measured_latency_tpot_max"]     = _find(r"Max:\s+([\d.]+)", tpot_block)
    result["tps_per_user"] = (
        str(round(1000 / float(result["measured_latency_tpot_p50"]), 4))
        if result["measured_latency_tpot_p50"] else ""
    )

    # End-to-end latency
    lat_block = _section("Latency:", text)
    result["measured_latency_request_min"]     = _find(r"Min:\s+([\d.]+)", lat_block)
    result["measured_latency_request_average"] = _find(r"Avg\.:\s+([\d.]+)", lat_block)
    result["measured_latency_request_p50"]     = _percentile(lat_block, "50.0")
    result["measured_latency_request_p90"]     = _percentile(lat_block, "90.0")
    result["measured_latency_request_p95"]     = _percentile(lat_block, "95.0")
    result["measured_latency_request_p99"]     = _percentile(lat_block, "99.0")
    result["measured_latency_request_p999"]    = _percentile(lat_block, "99.9")
    result["measured_latency_request_max"]     = _find(r"Max:\s+([\d.]+)", lat_block)

    return result


# ---------------------------------------------------------------------------
# data_axs.json parser
# ---------------------------------------------------------------------------

def parse_axs(axs: dict) -> dict:
    result = {}

    # Parallelism — default to "1" if key absent
    result["tensor_parallel"]   = str(axs.get("tp", 1))
    result["pipeline_parallel"] = str(axs.get("pp", 1))
    result["data_parallel"]     = str(axs.get("dp", 1))
    result["expert_parallel"]   = str(axs.get("ep", 1))

    # Concurrency / batch
    result["concurrency"] = str(axs.get("target_concurrency", axs.get("concurrency", "")))
    result["batch"]       = str(axs.get("max_num_seqs", ""))

    # Run date — keep full __completed timestamp, not just the date
    result["run_date"] = axs.get("__completed", "")

    # Original query
    result["config_summary_notes"] = axs.get("__query")

    return result


# ---------------------------------------------------------------------------
# config.yaml parser
# ---------------------------------------------------------------------------

def parse_config_yaml(config_path: Path) -> dict:
    result = {}
    text = config_path.read_text()

    # name field: first occurrence of ^name: <value>
    m = re.search(r"^name:\s*(.+)$", text, re.MULTILINE)
    name = m.group(1).strip() if m else config_path.parent.name

    # SHA-1 of the file contents (first 8 hex chars is enough to be useful)
    sha1 = hashlib.sha1(text.encode()).hexdigest()[:8]

    result["config_summary"] = f"{name} [{sha1}]"
    result["link_config"]    = config_path.name   # relative: just "config.yaml"

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Parse benchmark result directory → JSON")
    parser.add_argument("result_dir", help="Path to the benchmark result directory")
    parser.add_argument("--out", default="run_metadata.json",
                        help="Output JSON path relative to result_dir, or absolute (default: stdout)")
    parser.add_argument("--date", default=None, help="Override run_date (YYYY-MM-DD)")
    parser.add_argument("--concurrency", default=None)
    parser.add_argument("--batch", default=None)
    parser.add_argument("--tp", default=None, help="Tensor parallel degree")
    parser.add_argument("--pp", default=None, help="Pipeline parallel degree")
    parser.add_argument("--dp", default=None, help="Data parallel degree")
    parser.add_argument("--ep", default=None, help="Expert parallel degree")
    parser.add_argument("--config", default=None, dest="config_summary")
    parser.add_argument("--notes", default=None, dest="config_summary_notes")
    parser.add_argument("--link-config", default=None, dest="link_config")
    parser.add_argument("--link-logs", default=None, dest="link_logs")
    parser.add_argument("--tps-utilization", default=None, dest="tps_utilization")
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    if not result_dir.is_dir():
        print(f"Error: {result_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    # Parse report.txt
    report_path = result_dir / "report.txt"
    if not report_path.exists():
        print(f"Error: {report_path} not found", file=sys.stderr)
        sys.exit(1)
    result = parse_report(report_path.read_text())

    # Parse data_axs.json (optional but expected)
    axs_path = result_dir / "data_axs.json"
    if axs_path.exists():
        axs = json.loads(axs_path.read_text())
        result.update(parse_axs(axs))
    else:
        print(f"Warning: {axs_path} not found, parallelism fields will be empty", file=sys.stderr)
        for key in ["tensor_parallel", "pipeline_parallel", "data_parallel",
                    "expert_parallel", "concurrency", "batch", "run_date"]:
            result.setdefault(key, "")

    # Parse config.yaml (optional but expected)
    config_yaml_path = result_dir / "config.yaml"
    if config_yaml_path.exists():
        result.update(parse_config_yaml(config_yaml_path))
    else:
        print(f"Warning: {config_yaml_path} not found", file=sys.stderr)
        result.setdefault("config_summary", "")
        result.setdefault("link_config", "")

    # Fixed fields
    result["disaggregated"]        = "N/A"
    result["tps_utilization"]      = "N/A"
    result["link_logs"] = "events.jsonl" if (result_dir / "events.jsonl").exists() else ""

    # CLI overrides (only when explicitly provided)
    overrides = {
        "run_date":              args.date,
        "concurrency":           args.concurrency,
        "batch":                 args.batch,
        "tensor_parallel":       args.tp,
        "pipeline_parallel":     args.pp,
        "data_parallel":         args.dp,
        "expert_parallel":       args.ep,
        "config_summary":        args.config_summary,
        "config_summary_notes":  args.config_summary_notes,
        "link_config":           args.link_config,
        "link_logs":             args.link_logs,
        "tps_utilization":       args.tps_utilization,
    }
    for key, val in overrides.items():
        if val is not None:
            result[key] = val

    # Final fallback for run_date
    result.setdefault("run_date", str(date.today()))

    # Enforce canonical key order
    key_order = [
        "run_date", "config_summary", "disaggregated", "expert_parallel",
        "tensor_parallel", "pipeline_parallel", "data_parallel", "batch",
        "config_summary_notes", "concurrency", "system_tps", "tps_per_user",
        "ttft", "qps", "tps_utilization", "measured_total_output_tokens",
        "measured_run_duration", "measured_total_requests",
        "link_config", "link_logs",
        "measured_latency_ttft_min", "measured_latency_ttft_average",
        "measured_latency_ttft_p50", "measured_latency_ttft_p90",
        "measured_latency_ttft_p95", "measured_latency_ttft_p99",
        "measured_latency_ttft_p999", "measured_latency_ttft_max",
        "measured_latency_tpot_min", "measured_latency_tpot_average",
        "measured_latency_tpot_p50", "measured_latency_tpot_p90",
        "measured_latency_tpot_p95", "measured_latency_tpot_p99",
        "measured_latency_tpot_p999", "measured_latency_tpot_max",
        "measured_latency_request_min", "measured_latency_request_average",
        "measured_latency_request_p50", "measured_latency_request_p90",
        "measured_latency_request_p95", "measured_latency_request_p99",
        "measured_latency_request_p999", "measured_latency_request_max",
    ]
    ordered = {k: result.get(k, "") for k in key_order}

    out_json = json.dumps(ordered, indent=2)

    out_path = Path(args.out) if Path(args.out).is_absolute() else result_dir / args.out
    out_path.write_text(out_json)
    print(f"Written to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()