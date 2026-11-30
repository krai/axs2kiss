import re

def extract_result(report_file_path, iteration=-1):
# Parsing the entry and extracting results.
    extracted_result = {}

    try:
        with open(report_file_path) as f:
            text = f.read()

        m = re.search(r"^TPS:\s*([\d.]+)", text, re.MULTILINE)
        tps = float(m.group(1)) if m else None

        extracted_result["Quality"] = tps
    except:
        extracted_result["Quality"] = -100

    extracted_result["Iteration"] = iteration

    return extracted_result