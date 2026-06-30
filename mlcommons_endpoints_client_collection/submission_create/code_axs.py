def get_run_ids(runs):
    runs_list = runs.split(":")
    run_ids_list = [ f"--run-ids {r}" for r in runs_list ]
    return " ".join(run_ids_list)