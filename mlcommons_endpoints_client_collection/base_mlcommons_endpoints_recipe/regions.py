import math

def compute_regions(M: int) -> dict:
    assert M > 32, "Maximum Supported Concurrency must be > 32"

    # Low Latency region (fixed boundaries)
    low_latency = {"start": 1, "end": 32}

    # Compute log-space interval
    I = math.log2(M - 32) / 3

    # Throughput region boundaries (banker's rounding)
    low_tput_end = round(32 + 2**I)
    med_tput_end = round(32 + 2**(2 * I))

    low_throughput  = {"start": 33,              "end": low_tput_end}
    med_throughput  = {"start": low_tput_end+1,  "end": med_tput_end}
    high_throughput = {"start": med_tput_end+1,  "end": M}

    # Extended High Throughput margin (10%)
    margin_end = math.ceil(M * 1.10)

    return {
        "low_latency":      low_latency,
        "low_throughput":   low_throughput,
        "med_throughput":   med_throughput,
        "high_throughput":  high_throughput,
        "margin":           {"start": M+1, "end": margin_end},
    }

regions = compute_regions(2048)
print(regions)
