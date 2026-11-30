"""Dry check of the seed binding in code_axs.py, without axs, the client or a server.

    python3 -I test_seed_binding.py <seedset.yaml> [<client rules.py>]

<seedset.yaml> is endpoints_policies' registry (e.g. `git show <commit>:seedset.yaml > seedset.yaml`).
With the client's src/inference_endpoint/config/rulesets/mlcommons/rules.py, it also checks that each
set's ruleset name is one the client registers. Exits non-zero on the first failure.
"""
import datetime
import importlib.util
import json
import os
import re
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("recipe", os.path.join(HERE, "code_axs.py"))
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)

SEEDSET = sys.argv[1]
RULES = sys.argv[2] if len(sys.argv) > 2 else None
D = datetime.date
results = []


def check(name, fn):
    try:
        fn()
        results.append(("PASS", name, ""))
    except AssertionError as e:
        results.append(("FAIL", name, str(e)))


def raises(fn, *fragments):
    try:
        fn()
    except (RuntimeError, ValueError) as e:
        message = str(e)
        for fragment in fragments:
            assert fragment in message, f"message lacks {fragment!r}: {message}"
        return message
    raise AssertionError("no error raised")


def resolve(binding_path=None, for_submission=False, seed_set_id="UNSET", target_cohort="UNSET",
            today=D(2026, 11, 20), lead_days=22, seedset=SEEDSET):
    return recipe.resolve_seed_binding_core(seedset, binding_path, for_submission, seed_set_id,
                                            target_cohort, today, lead_days)


def calendar():
    # Submission Rules 4.5 lists these cohort dates.
    expected = {"2026-10-C1": D(2026, 10, 21), "2026-11-C0": D(2026, 11, 4), "2026-11-C1": D(2026, 11, 18),
                "2026-12-C0": D(2026, 12, 2), "2026-12-C1": D(2026, 12, 16), "2027-01-C0": D(2027, 1, 6),
                "2027-01-C1": D(2027, 1, 20)}
    for cohort, date in expected.items():
        y, m = int(cohort[:4]), int(cohort[5:7])
        assert dict(recipe.cohort_dates(y, m))[cohort] == date, cohort
    assert recipe.cohort_on_or_after(D(2026, 11, 18)) == ("2026-11-C1", D(2026, 11, 18))
    assert recipe.cohort_on_or_after(D(2026, 11, 19)) == ("2026-12-C0", D(2026, 12, 2))
    assert recipe.cohort_on_or_after(D(2026, 12, 17)) == ("2027-01-C0", D(2027, 1, 6))


def default_pick():
    b = resolve()
    assert b["current_cohort"] == "2026-12-C0", b["current_cohort"]
    assert b["target_cohort"] == "2026-12-C1", b["target_cohort"]   # first cohort on/after 2026-12-12
    assert b["seed_set"]["id"] == "B", b["seed_set"]["id"]
    assert b["source"].startswith("picked"), b["source"]


def newest_adoptable():
    assert resolve(target_cohort="2026-12-C0")["seed_set"]["id"] == "B"     # A and B adoptable: newest
    assert resolve(target_cohort="2026-10-C1")["seed_set"]["id"] == "A"     # only A
    assert resolve(target_cohort="2026-12-C0", seed_set_id="A")["seed_set"]["id"] == "A"


def explicit_set_outside_window():
    raises(lambda: resolve(target_cohort="2026-12-C1", seed_set_id="A"), "not for the target cohort 2026-12-C1")
    raises(lambda: resolve(seed_set_id="Z"), "seed set Z is not in")


def no_set_for_target():
    raises(lambda: resolve(target_cohort="2027-02-C0"), "no seed set", "2027-02-C0", "newer endpoints_policies")
    raises(lambda: resolve(target_cohort="2026-13-C0"), "not a cohort id")


def binding_once_per_submission():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bindings", "qwen-trn.json")
        first = resolve(path, for_submission=True)                         # first point binds B for 2026-12-C1
        assert first["source"] == "new binding" and os.path.exists(path)
        # A later point, weeks later, when B's window has closed: still B and 2026-12-C1, no re-pick.
        later = resolve(path, for_submission=True, today=D(2027, 1, 10))
        assert later["seed_set"]["id"] == "B" and later["target_cohort"] == "2026-12-C1"
        assert later["source"] == "binding"
        assert later["seed_set"] == first["seed_set"]
        # A smoke run of the same submission without for_submission also takes the binding.
        assert resolve(path)["seed_set"]["id"] == "B"


def point_with_different_set_fails():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "qwen-trn.json")
        resolve(path, for_submission=True, target_cohort="2026-12-C0", seed_set_id="A")   # first point: A
        raises(lambda: resolve(path, for_submission=True, seed_set_id="B"),
               "bound to seed set A", "asks for seed set B")
        raises(lambda: resolve(path, for_submission=True, target_cohort="2026-12-C1"),
               "targets cohort 2026-12-C0", "asks for 2026-12-C1")
        assert resolve(path, for_submission=True, seed_set_id="A")["seed_set"]["id"] == "A"  # same set: fine


def bound_set_absent_or_changed():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "qwen-trn.json")
        resolve(path, for_submission=True, target_cohort="2026-12-C0", seed_set_id="A")
        data = yaml.safe_load(open(SEEDSET))
        without_a = os.path.join(tmp, "seedset_without_A.yaml")
        data_no_a = json.loads(json.dumps(data))
        data_no_a["cohort"]["seed_sets"] = [s for s in data_no_a["cohort"]["seed_sets"] if s["id"] != "A"]
        yaml.safe_dump(data_no_a, open(without_a, "w"))
        raises(lambda: resolve(path, seedset=without_a), "seed set A", "is absent from")
        changed = os.path.join(tmp, "seedset_changed.yaml")
        data_changed = json.loads(json.dumps(data))
        data_changed["cohort"]["seed_sets"][0]["model_seed"] = 1
        yaml.safe_dump(data_changed, open(changed, "w"))
        raises(lambda: resolve(path, seedset=changed), "model_seed is 1")


def submission_needs_name():
    raises(lambda: recipe.resolve_seed_binding(SEEDSET, None, True, "UNSET", "UNSET", "UNSET", "2026-11-20", 22),
           "for_submission+ needs submission_name")


def ruleset_names():
    names = {s: resolve(target_cohort=c)["seed_set"]["ruleset"] for s, c in (("A", "2026-10-C1"), ("B", "2026-12-C1"))}
    assert names == {"A": "mlperf-endpoints-v1.0-2026-10-C1-A", "B": "mlperf-endpoints-v1.0-2026-11-C0-B"}, names
    if RULES:
        registered = {"mlperf-" + v for v in re.findall(r'version="(endpoints-v[^"]+)"', open(RULES).read())}
        missing = set(names.values()) - registered
        assert not missing, f"not registered in {RULES}: {sorted(missing)} (registered: {sorted(registered)})"


for name, fn in [("calendar (4.2, 4.5 dates)", calendar), ("default pick on 2026-11-20", default_pick),
                 ("newest adoptable set", newest_adoptable), ("explicit set outside its window", explicit_set_outside_window),
                 ("no set for the target cohort", no_set_for_target),
                 ("binding made once per submission", binding_once_per_submission),
                 ("FAILING CASE: point uses another set than the bound one", point_with_different_set_fails),
                 ("bound set absent from or changed in seedset.yaml", bound_set_absent_or_changed),
                 ("for_submission needs submission_name", submission_needs_name),
                 ("ruleset names" + (" registered in the client" if RULES else ""), ruleset_names)]:
    check(name, fn)

for status, name, detail in results:
    print(f"{status}  {name}" + (f": {detail}" if detail else ""))
sys.exit(any(r[0] == "FAIL" for r in results))
