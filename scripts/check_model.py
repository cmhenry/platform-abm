#!/usr/bin/env python3
"""Semantic and integrity checks for the bounded platform-ecology pilot.

Run with: python3 -B scripts/check_model.py

Exits nonzero if any check fails.  Writes artifacts/checks.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_experiment as R  # noqa: E402

ARTIFACTS = R.ARTIFACTS


RESULTS: list[dict] = []


def close(a, b, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def record(name: str, fn) -> None:
    try:
        detail = fn()
        RESULTS.append({"name": name, "passed": True, "detail": detail})
        print(f"PASS {name}: {detail}")
    except Exception as exc:
        RESULTS.append({"name": name, "passed": False,
                        "detail": f"{type(exc).__name__}: {exc}"})
        print(f"FAIL {name}: {type(exc).__name__}: {exc}")


def load_events() -> list[dict]:
    path = ARTIFACTS / "events.jsonl"
    if not path.exists():
        raise AssertionError(f"missing {path}; run run_experiment.py first")
    events = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def load_results() -> list[dict]:
    path = ARTIFACTS / "results.csv"
    if not path.exists():
        raise AssertionError(f"missing {path}; run run_experiment.py first")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def split_runs(events: list[dict]) -> dict:
    runs = {}
    for event in events:
        key = (event["seed"], event["condition"],
               float(event["cross_cost"]))
        runs.setdefault(key, []).append(event)
    return runs


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Pure probes


def check_alignment_formula() -> str:
    assert close(R.alignment(-1, -1), 1.0)
    assert close(R.alignment(1, 1), 1.0)
    assert close(R.alignment(-1, 1), 0.0)
    assert close(R.alignment(0, -1), 0.5)
    assert close(R.alignment(0, 1), 0.5)
    assert close(R.alignment(0.5, 1), 0.75)
    assert close(R.alignment(-0.5, -1), 0.75)
    # Same preference and same governance produce the same alignment
    # irrespective of platform index or the surrounding portfolio: there is
    # no universal platform-quality bonus.
    for pref in (-1.0, -0.4, 0.0, 0.3, 1.0):
        for gov in (-1, 1):
            expected = 1.0 - abs(pref - gov) / 2.0
            assert close(R.alignment(pref, gov), expected)
        assert close(R.alignment(pref, R.GOVERNANCE["homogeneous"][0]),
                     R.alignment(pref, R.GOVERNANCE["mixed"][0]))
    return "alignment is a platform-index-free function of preference and governance"


def check_permeability_bundle() -> str:
    assert R.PERM_BY_GOVERNANCE == {-1: 0.2, 1: 1.0}
    assert R.GOVERNANCE["homogeneous"][0] == R.GOVERNANCE["mixed"][0] == -1
    assert R.PERM_BY_GOVERNANCE[R.GOVERNANCE["homogeneous"][0]] == \
        R.PERM_BY_GOVERNANCE[R.GOVERNANCE["mixed"][0]]
    assert R.PERM_BY_GOVERNANCE[-1] < R.PERM_BY_GOVERNANCE[1]
    return "focal governance and permeability identical; +1 is permissive"


def check_action_alternatives() -> str:
    gov = [-1, 1, -1]
    # Inactivity when there are no mainstream targets at all.
    choice = R.choose_extremist_action(0, [0], gov, 0.1, [])
    assert choice["action"] == "inactive"
    assert choice["target"] is None and choice["victims"] == []
    assert close(choice["payoff"], 0.0) and close(choice["dose"], 0.0)
    # Local action with a local victim.
    choice = R.choose_extremist_action(0, [0, 0], gov, 0.1, [1])
    assert choice["action"] == "local" and choice["target"] == 0
    assert choice["victims"] == [1]
    assert close(choice["dose"], R.permeability(gov[0]) * R.DOSE_SCALE)
    assert close(choice["payoff"], R.ATTACK_BENEFIT * choice["dose"] * 1)
    # Cross action when the attractive high-permeability target has victims.
    choice = R.choose_extremist_action(0, [0, 0, 1, 1], gov, 0.1, [2, 3])
    assert choice["action"] == "cross" and choice["target"] == 1
    assert choice["victims"] == [2, 3]
    expected_dose = R.permeability(gov[1]) * R.DOSE_SCALE
    assert close(choice["dose"], expected_dose)
    assert close(choice["payoff"],
                 R.ATTACK_BENEFIT * expected_dose * 2 - 0.1)
    # High cross cost suppresses that same cross opportunity.
    choice = R.choose_extremist_action(0, [0, 0, 1, 1], gov, 1.0, [2, 3])
    assert choice["action"] == "inactive"
    assert choice["victims"] == [] and choice["target"] is None
    # Local beats a low-return cross target.
    choice = R.choose_extremist_action(0, [0, 0, 0, 1], gov, 0.1,
                                       [1, 2, 3])
    assert choice["action"] == "local" and choice["target"] == 0
    assert choice["victims"] == [1, 2]
    # No-target behavior: a platform with no mainstream residents is not a
    # candidate, and the local target is selected instead.
    choice = R.choose_extremist_action(0, [0, 0, 0], gov, 0.1, [1, 2])
    assert choice["action"] == "local"
    assert all(v in (1, 2) for v in choice["victims"])
    return "inactive/local/cross, high-cost suppression, and no-victim handling"


def check_home_probes() -> str:
    # Mainstream positive-preference agent sorts to the +1 platform in the
    # mixed portfolio.
    dest, score, move, forecast, fpop = R.best_home_mainstream(
        0, [0], [0.9], R.GOVERNANCE["mixed"],
        [0.0, 0.0, 0.0], [1, 1, 1])
    assert dest == 2, f"expected dest 2, got {dest}"
    assert close(move, R.MOVE_COST), f"move {move}"
    assert close(score, R.alignment(0.9, 1) - R.MOVE_COST), f"score {score}"
    assert close(forecast, 0.0), f"forecast {forecast}"
    assert fpop == 1, f"fpop {fpop}"
    # Prior high exposure at destination 2 deters the move; the chosen home
    # 0 has its own (zero) forecast.
    dest, score, move, forecast, fpop = R.best_home_mainstream(
        0, [0], [0.9], R.GOVERNANCE["mixed"],
        [0.0, 0.0, 10.0], [1, 1, 1])
    assert dest == 0, f"expected deterred dest 0, got {dest}"
    assert close(move, 0.0), f"move {move}"
    assert close(forecast, 0.0) and fpop == 1, (forecast, fpop)
    forecast2, fpop2 = R.forecast_for([0.0, 0.0, 10.0], [1, 1, 1], 2)
    assert close(forecast2, 10.0) and fpop2 == 1, (forecast2, fpop2)
    # Zero prior population is explicit, not a silent division.
    forecast, fpop = R.forecast_for([1.0, 0.0, 0.0], [0, 1, 1], 0)
    assert close(forecast, 0.0) and fpop == 0, (forecast, fpop)
    # Extremist home choice uses aligned-home payoff only.
    dest, move = R.best_home_extremist(
        0, [0], [-1.0], R.GOVERNANCE["mixed"])
    assert dest == 0 and close(move, 0.0), (dest, move)
    return "mainstream sorting/deterrence, zero-population forecast, extremist home"


# ---------------------------------------------------------------------------
# Event-ledger checks


def check_event_structure(runs: dict) -> str:
    expected_cells = {
        (seed, condition, float(cost))
        for seed in R.SEEDS for condition in R.CONDITIONS
        for cost in R.CROSS_COSTS
    }
    assert set(runs) == expected_cells, (
        f"runs mismatch: {sorted(runs)} vs {sorted(expected_cells)}")
    required = {"seed", "condition", "cross_cost", "period", "actor",
                "actor_type", "home_before", "home_after", "movement_cost",
                "alignment", "target", "action", "victims", "doses",
                "attack_payoff"}
    for key, events in runs.items():
        assert events and events[0]["type"] == "run_meta", key
        assert sum(1 for e in events if e["type"] == "run_meta") == 1
        acts = [e for e in events if e["type"] == "activation"]
        snaps = [e for e in events if e["type"] == "snapshot"]
        assert len(acts) == R.PERIODS * R.N_AGENTS, key
        assert len(snaps) == R.PERIODS * R.N_AGENTS, key
        for event in acts:
            assert required.issubset(event), (key, required - set(event))
            assert event["action"] in {"none", "inactive", "local", "cross"}
        for event in snaps:
            assert event["type"] == "snapshot"
            assert event["actor_type"] in {"mainstream", "extremist"}
            assert "welfare" in event and "harm_received" in event
    return f"{len(runs)} runs, {len(next(iter(runs.values())))} events in first"


def check_timeline_and_targeting(runs: dict) -> str:
    checked_attacks = 0
    checked_moves = 0
    for key, events in runs.items():
        meta = events[0]
        seed, condition, cross_cost = key
        assert meta["seed"] == seed
        assert meta["condition"] == condition
        assert close(meta["cross_cost"], cross_cost)
        assert meta["periods"] == R.PERIODS
        assert meta["platform_count"] == R.PLATFORM_COUNT
        assert meta["initial_homes"] == R.INITIAL_HOMES
        assert meta["preferences"] == R.PREFERENCES
        assert meta["governance"] == R.GOVERNANCE[condition]
        assert meta["permeability"] == [
            R.permeability(g) for g in R.GOVERNANCE[condition]]
        gov = meta["governance"]
        mainstream = set(meta["mainstream_ids"])
        extremists = set(meta["extremist_ids"])
        assert mainstream | extremists == set(range(R.N_AGENTS))
        assert len(extremists) == 4 and len(mainstream) == 20
        homes = list(meta["initial_homes"])
        period = -1
        harm_ledger = {}
        move_ledger = {}
        attack_ledger = {}
        focal_ledger = {}
        act_counts = {}
        snap_counts = {}
        act_orders = {}

        for event in events[1:]:
            p = event["period"]
            if event["type"] == "activation" and p != period:
                period = p
                harm_ledger = {i: 0.0 for i in range(R.N_AGENTS)}
                move_ledger = {}
                attack_ledger = {}
                focal_ledger = {}
                act_counts = {}
                snap_counts = {}
                act_orders[p] = []
            assert p == period, (key, "snapshot/activation period order")
            actor = event["actor"]
            if event["type"] == "activation":
                act_counts[actor] = act_counts.get(actor, 0) + 1
                assert act_counts[actor] == 1, (key, p, actor,
                                                "duplicate activation")
                act_orders[p].append(actor)
                assert actor in mainstream or actor in extremists
                assert event["home_before"] == homes[actor], (
                    key, p, actor, "home_before mismatch")
                before = event["home_before"]
                after = event["home_after"]
                move_expected = R.MOVE_COST if after != before else 0.0
                assert close(event["movement_cost"], move_expected), (
                    key, p, actor, "movement charge")
                if after != before:
                    checked_moves += 1
                assert close(
                    event["alignment"],
                    R.alignment(meta["preferences"][actor], gov[after]))
                move_ledger[actor] = event["movement_cost"]
                attack_ledger[actor] = event["attack_payoff"]
                focal_ledger[actor] = (actor in mainstream
                                       and before == R.FOCAL_PLATFORM)
                if actor in mainstream:
                    assert event["actor_type"] == "mainstream"
                    assert event["action"] == "none"
                    assert event["target"] is None
                    assert event["victims"] == []
                    assert close(event["attack_payoff"], 0.0)
                    assert event["focal_resident_at_activation"] == \
                        (before == R.FOCAL_PLATFORM)
                else:
                    assert event["actor_type"] == "extremist"
                    action = event["action"]
                    if action == "inactive":
                        assert event["target"] is None
                        assert event["victims"] == []
                        assert close(event["dose"], 0.0)
                        assert close(event["attack_payoff"], 0.0)
                    else:
                        target = event["target"]
                        victims = event["victims"]
                        doses = event["doses"]
                        assert isinstance(target, int)
                        assert victims, (key, p, actor, "empty attack")
                        assert len(victims) == len(doses)
                        assert len(set(victims)) == len(victims)
                        assert all(v in mainstream for v in victims), (
                            key, p, actor, "extremist victim")
                        expected_victims = sorted(
                            j for j in mainstream if homes[j] == target)
                        assert sorted(victims) == expected_victims, (
                            key, p, actor, "victim set is not current "
                            "mainstream residents at target")
                        assert action == ("local" if target == after
                                          else "cross")
                        expected_dose = (R.permeability(gov[target])
                                         * R.DOSE_SCALE)
                        assert close(event["dose"], expected_dose)
                        assert all(close(d, expected_dose) for d in doses)
                        cost = (R.LOCAL_ACTION_COST if action == "local"
                                else cross_cost)
                        expected_payoff = (R.ATTACK_BENEFIT
                                           * expected_dose * len(victims)
                                           - cost)
                        assert close(event["attack_payoff"],
                                     expected_payoff)
                        assert close(event["action_cost"], cost)
                        for victim, dose in zip(victims, doses):
                            harm_ledger[victim] += dose
                        checked_attacks += 1
                homes[actor] = after
            else:
                snap_counts[actor] = snap_counts.get(actor, 0) + 1
                assert snap_counts[actor] == 1, (key, p, actor,
                                                 "duplicate snapshot")
                assert event["seed"] == seed
                assert event["condition"] == condition
                assert close(event["cross_cost"], cross_cost)
                assert event["actor_type"] == (
                    "mainstream" if actor in mainstream else "extremist")
                assert event["home"] == homes[actor], (
                    key, p, actor, "snapshot home mismatch")
                assert event["initial_home"] == R.INITIAL_HOMES[actor]
                assert close(event["movement_cost"],
                             move_ledger.get(actor, 0.0)), (
                    key, p, actor, "movement double charge/missing")
                assert close(event["alignment"],
                             R.alignment(meta["preferences"][actor],
                                         gov[homes[actor]]))
                assert close(event["harm_received"],
                             harm_ledger.get(actor, 0.0)), (
                    key, p, actor, "harm ledger mismatch")
                assert close(event["attack_payoff"],
                             attack_ledger.get(actor, 0.0))
                if actor in mainstream:
                    expected_welfare = (event["alignment"]
                                        - event["movement_cost"]
                                        - event["harm_received"])
                    assert event["focal_resident_at_activation"] == \
                        focal_ledger[actor]
                else:
                    assert close(event["harm_received"], 0.0)
                    expected_welfare = (event["alignment"]
                                        - event["movement_cost"]
                                        + event["attack_payoff"])
                    assert event["focal_resident_at_activation"] is False
                assert close(event["welfare"], expected_welfare), (
                    key, p, actor, "snapshot welfare identity")
        for p in range(R.PERIODS):
            assert len(act_orders[p]) == R.N_AGENTS
            assert len(set(act_orders[p])) == R.N_AGENTS
            assert all(act_counts.get(i) == 1 for i in range(R.N_AGENTS))
            assert all(snap_counts.get(i) == 1 for i in range(R.N_AGENTS))
        assert period == R.PERIODS - 1
    return (f"{checked_attacks} attacks and {checked_moves} moves verified "
            "against live home state")


def check_treatment_isolation(runs: dict) -> str:
    by_seed = {}
    for (seed, condition, cost), events in runs.items():
        by_seed.setdefault(seed, {})[(condition, cost)] = events[0]
    for seed, cells in by_seed.items():
        assert len(cells) == 4, (seed, len(cells))
        metas = list(cells.values())
        for field in ("preferences", "initial_homes", "periods",
                      "platform_count", "focal_platform", "move_cost",
                      "dose_scale", "attack_benefit", "local_action_cost",
                      "extremist_ids", "mainstream_ids", "order_schedule"):
            first = metas[0][field]
            assert all(m[field] == first for m in metas), (seed, field)
        focal_gov = {m["governance"][R.FOCAL_PLATFORM] for m in metas}
        focal_perm = {m["permeability"][R.FOCAL_PLATFORM] for m in metas}
        assert focal_gov == {-1}, (seed, focal_gov)
        assert focal_perm == {0.2}, (seed, focal_perm)
        # Actual activation order must match across all four cells.
        orders = {}
        for key, events in runs.items():
            if key[0] != seed:
                continue
            porder = {}
            for event in events:
                if event["type"] == "activation":
                    porder.setdefault(event["period"], []).append(
                        event["actor"])
            orders[(key[1], key[2])] = porder
        first_key = next(iter(orders))
        for key, porder in orders.items():
            assert porder == orders[first_key], (seed, first_key, key)
        # Population and prevalence fixed.
        for meta in metas:
            assert len(meta["initial_homes"]) == R.N_AGENTS
            assert len(meta["extremist_ids"]) == 4
            assert len(meta["mainstream_ids"]) == 20
            for p in range(R.PLATFORM_COUNT):
                assert sum(1 for h in meta["initial_homes"] if h == p) == \
                    sum(1 for h in R.INITIAL_HOMES if h == p)
    return "focal platform, movement cost, preferences, initial states and order matched"


def check_event_to_results(runs: dict, results: list[dict]) -> str:
    expected = {(seed, condition, float(cost))
                for seed in R.SEEDS for condition in R.CONDITIONS
                for cost in R.CROSS_COSTS}
    got = {(int(row["seed"]), row["condition"], float(row["cross_cost"]))
           for row in results}
    assert got == expected, (sorted(got), sorted(expected))
    compared = 0
    for row in results:
        key = (int(row["seed"]), row["condition"],
               float(row["cross_cost"]))
        summary = R.summarize(runs[key])
        for field in R.CSV_FIELDS:
            want = summary.get(field)
            have = row.get(field)
            if want is None:
                assert have == "", (key, field, have, want)
            elif isinstance(want, float):
                assert have != "", (key, field)
                assert close(float(have), want, tol=1e-8), (
                    key, field, have, want)
            elif isinstance(want, int):
                assert int(have) == want, (key, field, have, want)
            else:
                assert str(have) == str(want), (key, field, have, want)
            compared += 1
    return f"{len(results)} rows and {compared} fields reconcile from events"


def check_focal_denominator(results: list[dict]) -> str:
    minimum = None
    for row in results:
        flag = int(row["focal_empty_flag"])
        count = int(row["focal_mainstream_person_periods"])
        if flag:
            assert count == 0, row
        else:
            assert count > 0, row
        minimum = count if minimum is None else min(minimum, count)
    return f"nonempty focal denominators; minimum person-periods = {minimum}"


def check_fixed_population(runs: dict) -> str:
    for key, events in runs.items():
        snaps = [e for e in events if e["type"] == "snapshot"]
        for p in range(R.PERIODS):
            period_snaps = [e for e in snaps if e["period"] == p]
            assert len(period_snaps) == R.N_AGENTS, (key, p)
            assert sum(1 for e in period_snaps
                       if e["actor_type"] == "extremist") == 4
            assert sum(1 for e in period_snaps
                       if e["actor_type"] == "mainstream") == 20
    return "24 agents and 4 extremists every period in every run"


def check_report_provenance() -> str:
    text = (ARTIFACTS / "report.md").read_text(encoding="utf-8")
    entries = re.findall(r"- `([^`]+)`: `([0-9a-f]{64})`", text)
    assert entries, "report has no hashed provenance entries"
    listed = set()
    for rel, expected in entries:
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        assert path.exists(), f"provenance path missing: {rel}"
        assert sha256_file(path) == expected, f"stale hash: {rel}"
        listed.add(path.name)
    required = {"run_experiment.py", "check_model.py",
                "supervisor_audit.py", "report_diagnostics.py"}
    assert required <= listed, (required - listed)
    parameters = json.loads(
        (ARTIFACTS / "parameters.json").read_text(encoding="utf-8"))
    for rel, expected in parameters["provenance"].items():
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        assert path.exists(), f"parameter provenance missing: {rel}"
        assert sha256_file(path) == expected, f"stale parameter hash: {rel}"
    return f"{len(entries)} report hashes and {len(parameters['provenance'])} parameter hashes match"


def check_report_semantics() -> str:
    text = (ARTIFACTS / "report.md").read_text(encoding="utf-8")
    lowered = text.lower()
    required = [
        "focal-at-activation",
        "changing denominator",
        "fixed-initial",
        "never-moving",
        "post-treatment",
        "direct alignment",
        "sorting",
        "myopic",
        "not a requirement",
        "target-dose hhi",
        "residential hhi",
        "end-period",
        "rounded to 12",
        "structural duplicates",
        "inactive",
        "local",
        "cross",
    ]
    missing = [phrase for phrase in required if phrase not in lowered]
    assert not missing, f"report missing semantics: {missing}"
    forbidden = [
        "platform count and concentration are fixed",
        "focal mainstream welfare",
        "sorting gains with lower system harm",
    ]
    present = [phrase for phrase in forbidden if phrase in lowered]
    assert not present, f"report retains stale claims: {present}"
    assert re.search(r"0\s+extremist home moves", lowered), \
        "report must state observed extremist home-move count"
    return f"{len(required)} semantic markers present; stale labels absent"


def check_reporting_edges(events: list[dict]) -> str:
    from copy import deepcopy
    from report_diagnostics import build_diagnostics
    diagnostics = build_diagnostics(events)
    for metric, field in (("system welfare", "system_mainstream_welfare"),
                          ("focal-at-activation welfare", "focal_mainstream_welfare"),
                          ("fixed-initial cohort welfare", "focal_initial_cohort_welfare")):
        ranges = []
        for condition in R.CONDITIONS:
            for cost in R.CROSS_COSTS:
                values = [R.summarize(es)[field] for key, es in split_runs(events).items()
                          if key[1:] == (condition, cost)]
                ranges.append(max(values) - min(values))
        assert close(diagnostics['invariance'][metric]['max_range'], max(ranges))
    assert diagnostics['cells'][('mixed', 1.0)]['never_gain'] == 0.0
    for mode in ('empty_focal', 'zero_harm'):
        synthetic = deepcopy(events)
        for event in synthetic:
            if mode == 'empty_focal' and 'focal_resident_at_activation' in event:
                event['focal_resident_at_activation'] = False
            if mode == 'zero_harm':
                if event['type'] == 'snapshot' and event['actor_type'] == 'mainstream':
                    event['harm_received'] = 0.0
                    event['welfare'] = event['alignment'] - event['movement_cost']
                if event['type'] == 'activation' and event['actor_type'] == 'extremist':
                    event.update(action='inactive', target=None, victims=[], doses=[],
                                 dose=0.0, victim_count=0, attack_payoff=0.0, action_cost=0.0)
        d = build_diagnostics(synthetic)
        field = 'focal_welfare' if mode == 'empty_focal' else 'target_hhi'
        assert all(cell[field] is None for cell in d['cells'].values())
        rows = [R.rounded_row(R.summarize(es)) for es in split_runs(synthetic).values()]
        text = R.build_report(rows, {}, d)
        assert 'NA' in text
    text = (ARTIFACTS / 'report.md').read_text()
    assert '; only ' not in text
    assert 'All N columns are person-periods' in text
    return 'numeric welfare seed ranges, high-cost survivor null, zero-harm and empty-focal NA rendering'


def persist_supervisor_audit() -> dict:
    from supervisor_audit import audit
    result = audit()
    paths = [
        SCRIPTS / "run_experiment.py",
        SCRIPTS / "check_model.py",
        SCRIPTS / "supervisor_audit.py",
        SCRIPTS / "report_diagnostics.py",
        ARTIFACTS / "events.jsonl",
        ARTIFACTS / "results.csv",
        ARTIFACTS / "figure.svg",
        ARTIFACTS / "report.md",
    ]
    result["hashes"] = {
        R.display_path(path): sha256_file(path)
        for path in paths if path.exists()
    }
    (ARTIFACTS / "supervisor-audit.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return result


def main() -> None:
    print("check_model.py: loading artifacts")
    try:
        events = load_events()
        results = load_results()
        runs = split_runs(events)
        load_error = None
    except Exception as exc:
        runs, results, load_error = {}, [], f"{type(exc).__name__}: {exc}"
        record("load_artifacts", lambda: (_ for _ in ()).throw(
            AssertionError(load_error)))

    if not load_error:
        record("alignment_formula", check_alignment_formula)
        record("permeability_bundle", check_permeability_bundle)
        record("action_alternatives", check_action_alternatives)
        record("home_probes", check_home_probes)
        record("event_structure", lambda: check_event_structure(runs))
        record("timeline_and_targeting",
               lambda: check_timeline_and_targeting(runs))
        record("treatment_isolation",
               lambda: check_treatment_isolation(runs))
        record("fixed_population", lambda: check_fixed_population(runs))
        record("event_to_results",
               lambda: check_event_to_results(runs, results))
        record("focal_denominator",
               lambda: check_focal_denominator(results))
        record("independent_supervisor_audit",
               lambda: persist_supervisor_audit()["checks"])
        record("report_provenance", check_report_provenance)
        record("report_semantics", check_report_semantics)
        record("reporting_edges_and_invariance", lambda: check_reporting_edges(events))

    passed = sum(1 for r in RESULTS if r["passed"])
    failed = len(RESULTS) - passed
    payload = {
        "command": "python3 -B scripts/check_model.py",
        "checks": RESULTS,
        "passed": passed,
        "failed": failed,
        "status": "pass" if failed == 0 else "fail",
        "artifact_hashes": {
            name: sha256_file(ARTIFACTS / name)
            for name in ("results.csv", "events.jsonl", "figure.svg",
                         "parameters.json", "report.md")
            if (ARTIFACTS / name).exists()
        },
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "checks.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(f"CHECKS {'PASSED' if failed == 0 else 'FAILED'}: "
          f"{passed}/{len(RESULTS)}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
