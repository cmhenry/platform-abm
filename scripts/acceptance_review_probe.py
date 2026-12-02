#!/usr/bin/env python3
"""Sole acceptance reviewer probe.

Standard library only.  Reconstructs the report diagnostics directly from the
event ledger, reconciles every displayed table, checks exact claims about the
null high-cost never-mover result, checks provenance, and exercises the
artifact-path handoff with a read-only simulated /input.  Does not import the
model's summarizer.  Writes artifacts/acceptance-review-probe.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUTPATH = ART / "acceptance-review-probe.json"
PROBE_INPUT = ART / "acceptance-probe-input"
PROBE_OUTPUT = ART / "acceptance-probe-output"
REPLAY = ART / "acceptance-probe-replay"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def metrics(snaps):
    snaps = list(snaps)
    return {
        "n": len(snaps),
        "welfare": mean(s["welfare"] for s in snaps),
        "alignment": mean(s["alignment"] for s in snaps),
        "movement_cost": mean(s["movement_cost"] for s in snaps),
        "harm": mean(s["harm_received"] for s in snaps),
    }


def load():
    events = [json.loads(line) for line in
              (ART / "events.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    with (ART / "results.csv").open(newline="", encoding="utf-8") as fh:
        results = list(csv.DictReader(fh))
    report = (ART / "report.md").read_text(encoding="utf-8")
    params = json.loads((ART / "parameters.json").read_text(encoding="utf-8"))
    return events, results, report, params


def group(events):
    runs = defaultdict(list)
    for event in events:
        runs[(event["seed"], event["condition"],
              float(event["cross_cost"]))].append(event)
    return dict(runs)


def run_stats(events):
    meta = events[0]
    acts = [e for e in events if e["type"] == "activation"]
    snaps = [e for e in events if e["type"] == "snapshot"]
    main = [s for s in snaps if s["actor_type"] == "mainstream"]
    focal = [s for s in main if s["focal_resident_at_activation"]]
    initial = [s for s in main if s["initial_home"] == meta["focal_platform"]]
    mainstream = set(meta["mainstream_ids"])
    moved = {a["actor"] for a in acts
             if a["actor_type"] == "mainstream"
             and a["home_before"] != a["home_after"]}
    never_ids = sorted(j for j in mainstream
                       if meta["initial_homes"][j] == meta["focal_platform"]
                       and j not in moved)
    never = [s for s in main if s["actor"] in never_ids]
    ext_acts = [a for a in acts if a["actor_type"] == "extremist"]
    counts = {name: sum(1 for a in ext_acts if a["action"] == name)
              for name in ("inactive", "local", "cross")}
    dose = defaultdict(float)
    for act in ext_acts:
        if act["victims"]:
            dose[act["target"]] += sum(act["doses"])
    total = sum(dose.values())
    target_hhi = (sum((v / total) ** 2 for v in dose.values())
                  if total else None)
    per_period_hhi = []
    for period in range(meta["periods"]):
        homes = [s["home"] for s in snaps if s["period"] == period]
        per_period_hhi.append(
            sum((homes.count(p) / len(homes)) ** 2
                for p in range(meta["platform_count"])))
    added_platform = meta["platform_count"] - 1
    added = [j for j in mainstream
             if meta["initial_homes"][j] == added_platform]
    added_snaps = [s for s in main if s["actor"] in added]
    return {
        "meta": meta,
        "focal": metrics(focal),
        "fixed": metrics(initial),
        "never": metrics(never),
        "never_ids": never_ids,
        "added": metrics(added_snaps),
        "added_fraction": len(added) / len(mainstream),
        "system": metrics(main),
        "welfare_by_actor": {
            actor: [s["welfare"] for s in main if s["actor"] == actor]
            for actor in mainstream},
        "alignment_by_actor": {
            actor: [s["alignment"] for s in main if s["actor"] == actor]
            for actor in mainstream},
        "harm_by_actor": {
            actor: [s["harm_received"] for s in main if s["actor"] == actor]
            for actor in mainstream},
        "counts": counts,
        "shares": {name: (counts[name] / len(ext_acts)
                          if ext_acts else None)
                   for name in counts},
        "ext_moves": sum(1 for a in ext_acts
                         if a["home_before"] != a["home_after"]),
        "mainstream_moves": sum(1 for a in acts
                                if a["actor_type"] == "mainstream"
                                and a["home_before"] != a["home_after"]),
        "target_hhi": target_hhi,
        "mean_res_hhi": mean(per_period_hhi),
        "final_res_hhi": per_period_hhi[-1],
        "target_dose": dict(dose),
    }


def cell_stats(stats, condition, cost):
    keys = [k for k in stats if k[1] == condition and k[2] == cost]
    keys.sort()
    gains = []
    same_vals = []
    for key in keys:
        ids = stats[key]["never_ids"]
        hom = stats[(key[0], "homogeneous", cost)]
        same = mean(v for actor in ids
                    for v in hom["welfare_by_actor"].get(actor, []))
        never = stats[key]["never"]["welfare"]
        same_vals.append(same)
        gains.append(None if never is None or same is None else never - same)
    return {
        "keys": keys,
        "focal_n": mean(stats[k]["focal"]["n"] for k in keys),
        "focal_welfare": mean(stats[k]["focal"]["welfare"] for k in keys),
        "focal_alignment": mean(stats[k]["focal"]["alignment"] for k in keys),
        "focal_move": mean(stats[k]["focal"]["movement_cost"]
                           for k in keys),
        "focal_harm": mean(stats[k]["focal"]["harm"] for k in keys),
        "fixed_n": mean(stats[k]["fixed"]["n"] for k in keys),
        "fixed_welfare": mean(stats[k]["fixed"]["welfare"] for k in keys),
        "never_n": mean(stats[k]["never"]["n"] for k in keys),
        "never_welfare": mean(stats[k]["never"]["welfare"] for k in keys),
        "never_alignment": mean(stats[k]["never"]["alignment"]
                                for k in keys),
        "never_harm": mean(stats[k]["never"]["harm"] for k in keys),
        "same_hom_welfare": mean(same_vals),
        "same_hom_alignment": mean(
            mean(v for actor in stats[k]["never_ids"]
                 for v in stats[(k[0], "homogeneous", cost)]
                 ["alignment_by_actor"].get(actor, []))
            for k in keys),
        "same_hom_harm": mean(
            mean(v for actor in stats[k]["never_ids"]
                 for v in stats[(k[0], "homogeneous", cost)]
                 ["harm_by_actor"].get(actor, []))
            for k in keys),
        "never_gain": mean(gains),
        "inactive_share": mean(stats[k]["shares"]["inactive"]
                               for k in keys),
        "local_share": mean(stats[k]["shares"]["local"] for k in keys),
        "cross_share": mean(stats[k]["shares"]["cross"] for k in keys),
        "ext_moves": sum(stats[k]["ext_moves"] for k in keys),
        "inactive_events": sum(stats[k]["counts"]["inactive"] for k in keys),
        "attack_events": sum(stats[k]["counts"]["local"]
                             + stats[k]["counts"]["cross"] for k in keys),
        "target_hhi": mean(stats[k]["target_hhi"] for k in keys),
        "mean_res_hhi": mean(stats[k]["mean_res_hhi"] for k in keys),
        "final_res_hhi": mean(stats[k]["final_res_hhi"] for k in keys),
        "system_welfare": mean(stats[k]["system"]["welfare"] for k in keys),
        "system_alignment": mean(stats[k]["system"]["alignment"]
                                 for k in keys),
        "system_harm": mean(stats[k]["system"]["harm"] for k in keys),
        "system_move": mean(stats[k]["system"]["movement_cost"]
                            for k in keys),
        "mainstream_moves": mean(stats[k]["mainstream_moves"] for k in keys),
        "target_hhi_values": [stats[k]["target_hhi"] for k in keys],
        "system_harm_values": [stats[k]["system"]["harm"] for k in keys],
        "focal_welfare_values": [stats[k]["focal"]["welfare"] for k in keys],
        "focal_harm_values": [stats[k]["focal"]["harm"] for k in keys],
        "fixed_welfare_values": [stats[k]["fixed"]["welfare"] for k in keys],
        "system_welfare_values": [stats[k]["system"]["welfare"]
                                  for k in keys],
        "never_welfare_values": [stats[k]["never"]["welfare"]
                                 for k in keys],
    }


def table_rows(report, first_header):
    lines = report.splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.startswith(first_header))
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def fnum(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


def compare_table(name, actual_rows, expected_rows, failures,
                  label_columns=1):
    if len(actual_rows) != len(expected_rows):
        failures.append({"table": name, "reason": "row count",
                         "actual": len(actual_rows),
                         "expected": len(expected_rows)})
    for actual, expected in zip(actual_rows, expected_rows):
        if len(actual) != len(expected):
            failures.append({"table": name, "row": actual,
                             "reason": "column count"})
            continue
        for index, (got, want) in enumerate(zip(actual, expected)):
            if index < label_columns:
                if got != want:
                    failures.append({"table": name, "row": actual[0],
                                     "column": index, "got": got,
                                     "want": want})
                continue
            try:
                got_value = float(got)
                want_value = float(want)
            except ValueError:
                if got != want:
                    failures.append({"table": name, "row": actual[0],
                                     "column": index, "got": got,
                                     "want": want})
                continue
            if abs(got_value - want_value) > 5e-4:
                failures.append({"table": name, "row": actual[0],
                                 "column": index, "got": got,
                                 "want": want})


def main():
    events, results, report, params = load()
    runs = group(events)
    stats = {key: run_stats(run) for key, run in runs.items()}
    conditions = sorted({k[1] for k in stats})
    costs = sorted({k[2] for k in stats})
    seeds = sorted({k[0] for k in stats})
    cells = {(c, cost): cell_stats(stats, c, cost)
             for c in conditions for cost in costs}
    failures = []

    # Cell means table.
    cell_expected = []
    for c in conditions:
        for cost in costs:
            x = cells[(c, cost)]
            cell_expected.append([
                f"{c}, cost {cost}",
                fnum(x["focal_welfare"]), fnum(x["focal_alignment"]),
                fnum(x["focal_move"]), fnum(x["focal_harm"]),
                fnum(x["system_welfare"]), fnum(x["system_alignment"]),
                fnum(x["system_move"]), fnum(x["system_harm"]),
                fnum(x["cross_share"]), fnum(x["target_hhi"])])
    compare_table("cell_means", table_rows(report, "| cell |"),
                  cell_expected, failures)

    # Focal cohort table.
    focal_expected = []
    for c in conditions:
        for cost in costs:
            x = cells[(c, cost)]
            focal_expected.append([
                f"{c} @ cost {cost}", fnum(x["focal_n"], 1),
                fnum(x["focal_welfare"]), fnum(x["fixed_n"], 1),
                fnum(x["fixed_welfare"]), fnum(x["never_n"], 1),
                fnum(x["never_welfare"]),
                fnum(x["same_hom_welfare"]), fnum(x["never_gain"])])
    compare_table("focal_cohort", table_rows(report, "| cohort cell |"),
                  focal_expected, failures)

    # Action/concentration table.
    action_expected = []
    for c in conditions:
        for cost in costs:
            x = cells[(c, cost)]
            action_expected.append([
                f"{c} @ cost {cost}", fnum(x["inactive_share"]),
                fnum(x["local_share"]), fnum(x["cross_share"]),
                str(x["ext_moves"]), str(x["inactive_events"]),
                str(x["attack_events"]), fnum(x["target_hhi"]),
                fnum(x["mean_res_hhi"]), fnum(x["final_res_hhi"])])
    compare_table("action_concentration",
                  table_rows(report, "| action cell |"),
                  action_expected, failures)

    # Seed-level deltas.
    delta_rows = table_rows(report, "| cost | seed |")
    delta_expected = []
    for cost in costs:
        for seed in seeds:
            hom = stats[(seed, "homogeneous", cost)]
            mix = stats[(seed, "mixed", cost)]
            def delta(prefix, field):
                return mix[prefix][field] - hom[prefix][field]
            delta_expected.append([
                str(cost), str(seed),
                fnum(mix["focal"]["welfare"] - hom["focal"]["welfare"]),
                fnum(mix["system"]["welfare"] - hom["system"]["welfare"]),
                fnum(mix["system"]["harm"] - hom["system"]["harm"]),
                fnum(mix["focal"]["harm"] - hom["focal"]["harm"]),
                fnum(mix["system"]["alignment"]
                     - hom["system"]["alignment"]),
                fnum(mix["system"]["movement_cost"]
                     - hom["system"]["movement_cost"]),
                fnum(mix["shares"]["cross"] - hom["shares"]["cross"])])
    compare_table("seed_deltas", delta_rows, delta_expected, failures,
                  label_columns=2)

    # Exact never-mover claims.
    low = cells[("mixed", min(costs))]
    high = cells[("mixed", max(costs))]
    claims = {
        "high_never_gain": high["never_gain"],
        "high_never_alignment_diff": high["never_alignment"]
        - high["same_hom_alignment"],
        "high_never_harm_diff": high["never_harm"] - high["same_hom_harm"],
        "low_never_gain": low["never_gain"],
        "low_never_alignment_diff": low["never_alignment"]
        - low["same_hom_alignment"],
        "low_never_harm_diff": low["never_harm"] - low["same_hom_harm"],
        "high_never_is_null": abs(high["never_gain"]) <= 1e-12,
        "high_alignment_unchanged": abs(
            high["never_alignment"] - high["same_hom_alignment"]) <= 1e-12,
        "high_harm_unchanged": abs(
            high["never_harm"] - high["same_hom_harm"]) <= 1e-12,
        "low_alignment_unchanged": abs(
            low["never_alignment"] - low["same_hom_alignment"]) <= 1e-12,
        "low_harm_diverted": low["same_hom_harm"] - low["never_harm"],
        "focal_n": {f"{c}@{cost}": cells[(c, cost)]["focal_n"]
                    for c in conditions for cost in costs},
        "fixed_n": {f"{c}@{cost}": cells[(c, cost)]["fixed_n"]
                    for c in conditions for cost in costs},
        "total_ext_moves": sum(c["ext_moves"] for c in cells.values()),
        "total_inactive_events": sum(c["inactive_events"]
                                     for c in cells.values()),
        "total_attack_events": sum(c["attack_events"]
                                   for c in cells.values()),
    }

    # Direct alignment transfer and mover-associated residual.
    decomposition = {}
    for cost in costs:
        total = mean(stats[(seed, "mixed", cost)]["system"]["alignment"]
                     - stats[(seed, "homogeneous", cost)]
                     ["system"]["alignment"] for seed in seeds)
        direct = mean((stats[(seed, "mixed", cost)]["added"]["alignment"]
                       - stats[(seed, "homogeneous", cost)]
                       ["added"]["alignment"])
                      * stats[(seed, "mixed", cost)]["added_fraction"]
                      for seed in seeds)
        decomposition[str(cost)] = {
            "total": total, "direct": direct, "residual": total - direct}
    claims["decomposition"] = decomposition

    # Seed ranges for every substantive displayed metric.
    ranges = {}
    for c in conditions:
        for cost in costs:
            x = cells[(c, cost)]
            for name in ("target_hhi_values", "system_harm_values",
                         "focal_welfare_values", "focal_harm_values",
                         "fixed_welfare_values", "system_welfare_values",
                         "never_welfare_values"):
                values = [v for v in x[name] if v is not None]
                key = f"{c}@{cost}:{name}"
                ranges[key] = max(values) - min(values) if values else None
    varying_other = {key: value for key, value in ranges.items()
                     if value is not None and value > 1e-9
                     and not key.endswith(("target_hhi_values",
                                           "system_harm_values"))}
    claims["seed_ranges"] = ranges
    claims["varying_beyond_target_hhi_and_system_harm"] = varying_other

    # Synthetic edge claims stated in the report: zero-harm HHI and empty
    # focal denominator should not crash report generation.
    sys.path.insert(0, str(ROOT / "scripts"))
    from report_diagnostics import build_diagnostics
    edge = {}
    no_harm = deepcopy(events)
    for event in no_harm:
        if event["type"] == "activation" and event["actor_type"] == "extremist":
            event["action"] = "inactive"
            event["target"] = None
            event["victims"] = []
            event["doses"] = []
            event["dose"] = 0.0
        if event["type"] == "snapshot":
            event["harm_received"] = 0.0
            if event["actor_type"] == "mainstream":
                event["welfare"] = (event["alignment"]
                                    - event["movement_cost"])
    try:
        build_diagnostics(no_harm)
        edge["zero_harm"] = {"status": "ok"}
    except Exception as exc:
        edge["zero_harm"] = {"status": "crash",
                             "type": type(exc).__name__,
                             "message": str(exc)}
    no_focal = deepcopy(events)
    for event in no_focal:
        if event["type"] == "snapshot":
            event["focal_resident_at_activation"] = False
    try:
        build_diagnostics(no_focal)
        edge["empty_focal"] = {"status": "ok"}
    except Exception as exc:
        edge["empty_focal"] = {"status": "crash",
                               "type": type(exc).__name__,
                               "message": str(exc)}

    # Provenance and report-table presence.
    prov = {}
    for rel, expected in re.findall(
            r"- `([^`]+)`: `([0-9a-f]{64})`", report):
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        actual = sha256(path) if path.exists() else None
        prov[rel] = {"expected": expected, "actual": actual,
                     "match": actual == expected}
    params_prov = {}
    for rel, expected in params.get("provenance", {}).items():
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        actual = sha256(path) if path.exists() else None
        params_prov[rel] = {"expected": expected, "actual": actual,
                            "match": actual == expected}

    # Replay to a separate artifact directory; compare scientific ledgers.
    for path in (REPLAY, PROBE_OUTPUT):
        if path.exists():
            shutil.rmtree(path)
    env = dict(os.environ)
    env["ABM_ARTIFACTS"] = str(REPLAY)
    replay = subprocess.run(
        [sys.executable, "-B", "scripts/run_experiment.py"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    replay_hashes = {}
    for name in ("events.jsonl", "results.csv"):
        replay_hashes[name] = {
            "canonical": sha256(ART / name),
            "replay": sha256(REPLAY / name) if (REPLAY / name).exists()
            else None,
        }
        replay_hashes[name]["match"] = (replay_hashes[name]["canonical"]
                                        == replay_hashes[name]["replay"])
    replay_text = ((REPLAY / "report.md").read_text(encoding="utf-8")
                   if (REPLAY / "report.md").exists() else "")
    replay_hashes["report_provenance_points_to_replay"] = (
        "acceptance-probe-replay" in replay_text)
    normalized = replay_text.replace(
        "artifacts/acceptance-probe-replay", "artifacts")
    canonical_params_hash = sha256(ART / "parameters.json")
    replay_params_hash = sha256(REPLAY / "parameters.json")
    normalized = normalized.replace(replay_params_hash,
                                    canonical_params_hash)
    replay_hashes["report_body_after_path_normalization_match"] = (
        normalized == report)

    # Simulated read-only /input: scripts copied under a root, writes forced
    # to a separate output tree.  Hash the input before and after.
    for path in (PROBE_INPUT, PROBE_OUTPUT):
        if path.exists():
            for child in sorted(path.rglob("*"), reverse=True):
                try:
                    child.chmod(0o755)
                except OSError:
                    pass
            shutil.rmtree(path)
    (PROBE_INPUT / "scripts").mkdir(parents=True)
    for name in ("run_experiment.py", "report_diagnostics.py",
                 "check_model.py", "supervisor_audit.py"):
        shutil.copy2(ROOT / "scripts" / name,
                     PROBE_INPUT / "scripts" / name)
    before = {str(p.relative_to(PROBE_INPUT)): sha256(p)
              for p in PROBE_INPUT.rglob("*") if p.is_file()}
    for p in sorted(PROBE_INPUT.rglob("*"), reverse=True):
        p.chmod(0o555 if p.is_dir() else 0o444)
    env = dict(os.environ)
    env.pop("ABM_ARTIFACTS", None)
    env["ABM_INPUT_ROOT"] = str(PROBE_INPUT)
    env["ABM_OUTPUT"] = str(PROBE_OUTPUT)
    input_run = subprocess.run(
        [sys.executable, "-B", "run_experiment.py"],
        cwd=PROBE_INPUT / "scripts", env=env, capture_output=True,
        text=True, timeout=120)
    after = {str(p.relative_to(PROBE_INPUT)): sha256(p)
             for p in PROBE_INPUT.rglob("*") if p.is_file()}
    sim = {
        "returncode": input_run.returncode,
        "stdout_tail": input_run.stdout.strip().splitlines()[-4:],
        "stderr_tail": input_run.stderr.strip().splitlines()[-4:],
        "input_unchanged": before == after,
        "input_file_count": len(before),
        "output_exists": (PROBE_OUTPUT / "report.md").exists(),
        "output_events_match": (
            (PROBE_OUTPUT / "events.jsonl").exists()
            and sha256(PROBE_OUTPUT / "events.jsonl")
            == sha256(ART / "events.jsonl")),
        "output_report_has_absolute_output_path": (
            (PROBE_OUTPUT / "report.md").exists()
            and str(PROBE_OUTPUT) in
            (PROBE_OUTPUT / "report.md").read_text(encoding="utf-8")),
    }
    # Checker against the simulated read-only input and output tree.
    check_run = subprocess.run(
        [sys.executable, "-B", "check_model.py"],
        cwd=PROBE_INPUT / "scripts", env=env, capture_output=True,
        text=True, timeout=180)
    sim["checker_returncode"] = check_run.returncode
    sim["checker_tail"] = check_run.stdout.strip().splitlines()[-3:]
    sim["checker_stderr_tail"] = check_run.stderr.strip().splitlines()[-3:]
    after_check = {str(p.relative_to(PROBE_INPUT)): sha256(p)
                   for p in PROBE_INPUT.rglob("*") if p.is_file()}
    sim["input_unchanged_after_checker"] = before == after_check

    # Path resolution defaults.
    env = dict(os.environ)
    env.pop("ABM_ARTIFACTS", None)
    env.pop("ABM_OUTPUT", None)
    env["ABM_INPUT_ROOT"] = str(ROOT)
    resolution = subprocess.run(
        [sys.executable, "-c",
         "import run_experiment; print(run_experiment.ARTIFACTS)"],
        cwd=ROOT / "scripts", env=env, capture_output=True, text=True,
        timeout=30)
    path_resolution = {
        "input_root_default_output": resolution.stdout.strip(),
        "returncode": resolution.returncode,
        "stderr": resolution.stderr.strip()[-500:],
    }

    # Cleanup only the probe-owned trees; restore permissions first.
    for path in (PROBE_INPUT, PROBE_OUTPUT, REPLAY):
        if path.exists():
            for child in sorted(path.rglob("*"), reverse=True):
                try:
                    child.chmod(0o755)
                except OSError:
                    pass
            shutil.rmtree(path)

    payload = {
        "events": len(events),
        "runs": len(runs),
        "results_rows": len(results),
        "report_table_failures": failures,
        "claims": claims,
        "provenance": prov,
        "parameter_provenance": params_prov,
        "replay": {"returncode": replay.returncode,
                   "stdout_tail": replay.stdout.strip().splitlines()[-3:],
                   "stderr_tail": replay.stderr.strip().splitlines()[-3:],
                   "hashes": replay_hashes},
        "simulated_read_only_input": sim,
        "path_resolution": path_resolution,
        "edge_cases": edge,
    }
    OUTPATH.write_text(json.dumps(payload, indent=2) + "\n",
                       encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("events", "runs", "report_table_failures",
                       "replay", "simulated_read_only_input",
                       "path_resolution")}, indent=2))
    print("claims:", json.dumps(claims, indent=2))
    print("edge_cases:", json.dumps(edge, indent=2))
    print("provenance_all_match:",
          all(v["match"] for v in prov.values())
          and all(v["match"] for v in params_prov.values()))
    print("wrote", OUTPATH)


if __name__ == "__main__":
    main()
