#!/usr/bin/env python3
"""Independent reviewer probe for the bounded platform-ecology pilot.

Reads artifacts/events.jsonl, artifacts/results.csv, artifacts/report.md and
artifacts/checks.json.  Recomputes aggregation from raw events without calling
run_experiment.summarize, decomposes the focal metric, tests snapshot/period
integrity, exercises the tie fix, and verifies provenance hashes and report
tables.  Writes artifacts/review_probe.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_experiment as R  # noqa: E402

ARTIFACTS = R.ARTIFACTS

OUT = {}


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fnum(value, digits=4):
    return "NA" if value is None else f"{value:.{digits}f}"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def load_events():
    rows = []
    with (ARTIFACTS / "events.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_results():
    with (ARTIFACTS / "results.csv").open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def group_runs(events):
    runs = defaultdict(list)
    for e in events:
        runs[(e["seed"], e["condition"], float(e["cross_cost"]))].append(e)
    return dict(runs)


def metrics(snaps):
    return {
        "n": len(snaps),
        "welfare": mean(s["welfare"] for s in snaps),
        "alignment": mean(s["alignment"] for s in snaps),
        "movement_cost": mean(s["movement_cost"] for s in snaps),
        "harm": mean(s["harm_received"] for s in snaps),
    }


def independent_summary(events):
    meta = events[0]
    acts = [e for e in events if e["type"] == "activation"]
    snaps = [e for e in events if e["type"] == "snapshot"]
    main = [s for s in snaps if s["actor_type"] == "mainstream"]
    focal = [s for s in main if s["focal_resident_at_activation"]]
    initial = [s for s in main if s["initial_home"] == R.FOCAL_PLATFORM]
    ext = [s for s in snaps if s["actor_type"] == "extremist"]
    ext_acts = [a for a in acts if a["actor_type"] == "extremist"]
    attack_acts = [a for a in ext_acts if a["victims"]]
    main_acts = [a for a in acts if a["actor_type"] == "mainstream"]
    moves = sum(1 for a in main_acts if a["home_before"] != a["home_after"])

    dose = defaultdict(float)
    for a in attack_acts:
        dose[a["target"]] += sum(a["doses"])
    total = sum(dose.values())
    hhi = (sum((v / total) ** 2 for v in dose.values())
           if total > 0 else None)

    last = max(s["period"] for s in snaps)
    final_pop = [sum(1 for s in snaps
                     if s["period"] == last and s["home"] == p)
                 for p in range(R.PLATFORM_COUNT)]
    n_ext = len(ext_acts)
    shares = {
        "inactive": sum(1 for a in ext_acts
                        if a["action"] == "inactive") / n_ext,
        "local": sum(1 for a in ext_acts
                     if a["action"] == "local") / n_ext,
        "cross": sum(1 for a in ext_acts
                     if a["action"] == "cross") / n_ext,
    }
    f, i, s, x = (metrics(focal), metrics(initial), metrics(main),
                  metrics(ext))
    return {
        "seed": meta["seed"],
        "condition": meta["condition"],
        "cross_cost": meta["cross_cost"],
        "focal_mainstream_person_periods": f["n"],
        "focal_mainstream_welfare": f["welfare"],
        "focal_alignment": f["alignment"],
        "focal_movement_cost": f["movement_cost"],
        "focal_harm": f["harm"],
        "focal_initial_cohort_person_periods": i["n"],
        "focal_initial_cohort_welfare": i["welfare"],
        "focal_initial_cohort_alignment": i["alignment"],
        "focal_initial_cohort_movement_cost": i["movement_cost"],
        "focal_initial_cohort_harm": i["harm"],
        "system_mainstream_person_periods": s["n"],
        "system_mainstream_welfare": s["welfare"],
        "system_alignment": s["alignment"],
        "system_movement_cost": s["movement_cost"],
        "system_harm": s["harm"],
        "extremist_person_periods": x["n"],
        "extremist_mean_payoff": x["welfare"],
        "extremist_alignment": x["alignment"],
        "extremist_movement_cost": x["movement_cost"],
        "extremist_attack_payoff": mean(sn["attack_payoff"] for sn in ext),
        "extremist_action_share_inactive": shares["inactive"],
        "extremist_action_share_local": shares["local"],
        "extremist_action_share_cross": shares["cross"],
        "total_harm_delivered": total,
        "total_attack_events": len(attack_acts),
        "target_hhi": hhi,
        "mainstream_move_rate": moves / len(main_acts),
        "mainstream_moves": moves,
        "final_pop_p0": final_pop[0],
        "final_pop_p1": final_pop[1],
        "final_pop_p2": final_pop[2],
        "focal_empty_flag": 1 if not focal else 0,
        "target_dose": dict(dose),
        "action_counts": {
            k: sum(1 for a in ext_acts if a["action"] == k)
            for k in ("inactive", "local", "cross")
        },
    }


def check_period_integrity(events, key):
    meta = events[0]
    acts = [e for e in events if e["type"] == "activation"]
    snaps = [e for e in events if e["type"] == "snapshot"]
    errors = []
    per = R.N_AGENTS
    for p in range(R.PERIODS):
        block = events[1 + p * 2 * per:1 + (p + 1) * 2 * per]
        if len(block) != 2 * per:
            errors.append(f"period {p}: block size {len(block)}")
            continue
        if not all(e["type"] == "activation" for e in block[:per]):
            errors.append(f"period {p}: activations not first")
        if not all(e["type"] == "snapshot" for e in block[per:]):
            errors.append(f"period {p}: snapshots not second")
        order = [e["actor"] for e in block[:per]]
        if order != meta["order_schedule"][p]:
            errors.append(f"period {p}: order != schedule")
        if sorted(order) != list(range(R.N_AGENTS)):
            errors.append(f"period {p}: not a permutation")
        snap_actors = [e["actor"] for e in block[per:]]
        if sorted(snap_actors) != list(range(R.N_AGENTS)):
            errors.append(f"period {p}: snapshots not one per actor")
        after = {e["actor"]: e["home_after"] for e in block[:per]}
        act_by_actor = {e["actor"]: e for e in block[:per]}
        for snap in block[per:]:
            if snap["home"] != after[snap["actor"]]:
                errors.append(
                    f"period {p} actor {snap['actor']}: snapshot home "
                    f"{snap['home']} != activation home {after[snap['actor']]}")
            act = act_by_actor[snap["actor"]]
            expected_flag = (snap["actor_type"] == "mainstream"
                             and act["home_before"] == R.FOCAL_PLATFORM)
            if snap["focal_resident_at_activation"] != expected_flag:
                errors.append(f"period {p} actor {snap['actor']}: focal flag")
        harm = defaultdict(float)
        for act in block[:per]:
            for victim, d in zip(act["victims"], act["doses"]):
                harm[victim] += d
        move = {e["actor"]: e["movement_cost"] for e in block[:per]}
        for snap in block[per:]:
            if abs(snap["harm_received"] - harm[snap["actor"]]) > 1e-9:
                errors.append(f"period {p} actor {snap['actor']}: harm ledger")
            if abs(snap["movement_cost"] - move[snap["actor"]]) > 1e-9:
                errors.append(f"period {p} actor {snap['actor']}: move ledger")
    return {
        "run": str(key),
        "periods": R.PERIODS,
        "activations": len(acts),
        "snapshots": len(snaps),
        "errors": errors[:20],
        "error_count": len(errors),
    }


def focal_decomposition(events):
    snaps = [e for e in events if e["type"] == "snapshot"]
    acts = [e for e in events if e["type"] == "activation"]
    main = [s for s in snaps if s["actor_type"] == "mainstream"]
    focal = [s for s in main if s["focal_resident_at_activation"]]
    home0 = [s for s in focal if s["home"] == R.FOCAL_PLATFORM]
    other = [s for s in focal if s["home"] != R.FOCAL_PLATFORM]
    end_focal = [s for s in main if s["home"] == R.FOCAL_PLATFORM]
    stayers = [s for s in main
               if s["initial_home"] == R.FOCAL_PLATFORM
               and s["home"] == R.FOCAL_PLATFORM]
    leavers = sorted({s["actor"] for s in main
                      if s["initial_home"] == R.FOCAL_PLATFORM
                      and s["home"] != R.FOCAL_PLATFORM})
    first_move = {}
    for a in acts:
        if a["actor_type"] != "mainstream":
            continue
        if a["home_before"] != a["home_after"]:
            first_move.setdefault(a["actor"], a["period"])
    return {
        "focal": metrics(focal),
        "focal_end_home0": metrics(home0),
        "focal_end_other": metrics(other),
        "end_period_focal_residents": metrics(end_focal),
        "initial_focal_stayers": metrics(stayers),
        "leavers": leavers,
        "first_move_period": {str(k): v for k, v in first_move.items()},
        "all_mainstream_moves": [
            {"actor": a["actor"], "period": a["period"],
             "from": a["home_before"], "to": a["home_after"]}
            for a in acts
            if a["actor_type"] == "mainstream"
            and a["home_before"] != a["home_after"]
        ],
        "extremist_home_moves": [
            {"actor": a["actor"], "period": a["period"],
             "from": a["home_before"], "to": a["home_after"]}
            for a in acts
            if a["actor_type"] == "extremist"
            and a["home_before"] != a["home_after"]
        ],
    }


def tie_probe():
    raw_home = R.alignment(0.3, -1)
    raw_dest = R.alignment(0.3, 1) - R.MOVE_COST
    dest, score, move, forecast, fpop = R.best_home_mainstream(
        0, [0], [0.3], R.GOVERNANCE["mixed"], [0.0, 0.0, 0.0], [1, 1, 1])
    dest_from_2, *_ = R.best_home_mainstream(
        0, [2], [0.3], R.GOVERNANCE["mixed"], [0.0, 0.0, 0.0], [1, 1, 1])
    return {
        "preference": 0.3,
        "raw_current_score": raw_home,
        "raw_alternative_score": raw_dest,
        "raw_alternative_would_win": raw_dest > raw_home,
        "selected_from_home0": dest,
        "tie_fix_keeps_home0": dest == 0,
        "selected_from_home2": dest_from_2,
        "selected_score": score,
    }


def report_tables(text, results):
    by = {(int(r["seed"]), r["condition"], float(r["cross_cost"])): r
          for r in results}
    fields = ["focal_mainstream_welfare", "focal_alignment",
              "focal_movement_cost", "focal_harm",
              "system_mainstream_welfare", "system_alignment",
              "system_movement_cost", "system_harm",
              "extremist_action_share_cross", "target_hhi"]
    cell_rows = {}
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if parts[0].endswith(", cost 0.1") or parts[0].endswith(
                ", cost 1.0"):
            cell_rows[parts[0]] = parts[1:]
    cell_check = []
    for condition in R.CONDITIONS:
        for cost in R.CROSS_COSTS:
            tag = f"{condition}, cost {cost}"
            vals = []
            for field in fields:
                xs = [float(by[(seed, condition, cost)][field])
                      for seed in R.SEEDS
                      if by[(seed, condition, cost)][field] not in ("", None)]
                vals.append(f"{sum(xs) / len(xs):.3f}" if xs else "NA")
            got = cell_rows.get(tag)
            cell_check.append({
                "cell": tag,
                "report": got,
                "recomputed": vals,
                "match": got == vals if got is not None else False,
            })

    delta_rows = {}
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) == 9 and parts[0] in {"0.1", "1.0"}:
            delta_rows[(float(parts[0]), int(parts[1]))] = parts[2:]
    delta_check = []
    delta_fields = ["focal_mainstream_welfare", "system_mainstream_welfare",
                    "system_harm", "focal_harm", "system_alignment",
                    "system_movement_cost", "extremist_action_share_cross"]
    for cost in R.CROSS_COSTS:
        for seed in R.SEEDS:
            hom = by[(seed, "homogeneous", cost)]
            mix = by[(seed, "mixed", cost)]
            vals = []
            for field in delta_fields:
                if hom[field] in ("", None) or mix[field] in ("", None):
                    vals.append("NA")
                else:
                    vals.append(f"{float(mix[field]) - float(hom[field]):.3f}")
            got = delta_rows.get((cost, seed))
            delta_check.append({
                "cost": cost, "seed": seed, "report": got,
                "recomputed": vals,
                "match": got == vals if got is not None else False,
            })
    return {"cell_means": cell_check, "seed_deltas": delta_check}


def provenance():
    text = (ARTIFACTS / "report.md").read_text(encoding="utf-8")
    entries = re.findall(r"- `([^`]+)`: `([0-9a-f]{64})`", text)
    checks = {}
    for rel, expected in entries:
        path = Path(rel)
        if not path.is_absolute():
            path = ROOT / path
        actual = sha256(path)
        checks[rel] = {"expected": expected, "actual": actual,
                       "match": actual == expected}
    cj = json.loads((ARTIFACTS / "checks.json").read_text(encoding="utf-8"))
    for name, expected in cj.get("artifact_hashes", {}).items():
        actual = sha256(ARTIFACTS / name)
        checks[f"checks.json:{name}"] = {
            "expected": expected, "actual": actual,
            "match": actual == expected,
        }
    return checks


def main():
    events = load_events()
    results = load_results()
    runs = group_runs(events)

    integrity = []
    independent = {}
    decomposition = {}
    for key in sorted(runs):
        events_k = runs[key]
        integrity.append(check_period_integrity(events_k, key))
        independent[key] = independent_summary(events_k)
        decomposition[key] = focal_decomposition(events_k)

    by = {(int(r["seed"]), r["condition"], float(r["cross_cost"])): r
          for r in results}
    reconcile = []
    for key, got in independent.items():
        row = by[key]
        mism = []
        for field, value in got.items():
            if field in {"target_dose", "action_counts"}:
                continue
            have = row.get(field)
            if value is None:
                if have != "":
                    mism.append((field, have, value))
            elif isinstance(value, float):
                if have == "" or abs(float(have) - value) > 1e-8:
                    mism.append((field, have, value))
            elif isinstance(value, int):
                if int(have) != value:
                    mism.append((field, have, value))
            elif str(have) != str(value):
                mism.append((field, have, value))
        reconcile.append({"run": str(key), "mismatches": mism})
    OUT["independent_aggregation"] = {
        "runs": len(independent),
        "mismatch_runs": [r for r in reconcile if r["mismatches"]],
        "mismatch_count": sum(len(r["mismatches"]) for r in reconcile),
    }

    OUT["snapshot_period_integrity"] = {
        "runs": len(integrity),
        "total_error_count": sum(v["error_count"] for v in integrity),
        "first_errors": [v for v in integrity if v["errors"]],
    }

    cell_decomp = {}
    for condition in R.CONDITIONS:
        for cost in R.CROSS_COSTS:
            keys = [k for k in decomposition
                    if k[1] == condition and k[2] == cost]

            def cr(field, sub):
                return mean(decomposition[k][sub][field] for k in keys)

            cell_decomp[f"{condition},{cost}"] = {
                "focal_pp": sum(decomposition[k]["focal"]["n"]
                                for k in keys) / len(keys),
                "focal_welfare": cr("welfare", "focal"),
                "focal_end_home0_welfare": cr("welfare", "focal_end_home0"),
                "focal_end_home0_harm": cr("harm", "focal_end_home0"),
                "focal_end_other_n": cr("n", "focal_end_other"),
                "focal_end_other_welfare": cr("welfare", "focal_end_other"),
                "focal_end_other_harm": cr("harm", "focal_end_other"),
                "end_period_focal_pp": cr("n", "end_period_focal_residents"),
                "end_period_focal_welfare": cr(
                    "welfare", "end_period_focal_residents"),
                "end_period_focal_harm": cr(
                    "harm", "end_period_focal_residents"),
                "stayers_pp": cr("n", "initial_focal_stayers"),
                "stayers_welfare": cr("welfare", "initial_focal_stayers"),
                "leaver_counts": [len(decomposition[k]["leavers"])
                                  for k in keys],
                "first_moves": [decomposition[k]["first_move_period"]
                                for k in keys],
                "extremist_home_moves": sum(
                    len(decomposition[k]["extremist_home_moves"])
                    for k in keys),
            }
    OUT["focal_decomposition_by_cell"] = cell_decomp
    OUT["focal_decomposition_raw"] = {
        str(k): v for k, v in decomposition.items()
    }

    conc = defaultdict(list)
    for key, got in independent.items():
        conc[f"{key[1]},{key[2]}"].append(got)
    conc_out = {}
    for cell, gots in conc.items():
        target = defaultdict(float)
        for g in gots:
            for k, v in g["target_dose"].items():
                target[k] += v
        total = sum(target.values())
        target_share = {str(k): (v / total if total else None)
                        for k, v in target.items()}
        conc_out[cell] = {
            "target_dose_sum": {str(k): v for k, v in target.items()},
            "target_share": target_share,
            "target_hhi": (sum(v ** 2 for v in target_share.values())
                           if total else None),
            "final_pop_all": [gots[0]["final_pop_p0"],
                              gots[0]["final_pop_p1"],
                              gots[0]["final_pop_p2"]],
            "final_pop_hhi": sum(
                (n / 24.0) ** 2 for n in [gots[0]["final_pop_p0"],
                                          gots[0]["final_pop_p1"],
                                          gots[0]["final_pop_p2"]]),
        }
    OUT["concentration"] = conc_out

    OUT["tie_probe"] = tie_probe()

    variation = {}
    watch = ["focal_mainstream_welfare", "system_mainstream_welfare",
             "system_harm", "focal_harm", "system_alignment",
             "total_harm_delivered", "target_hhi", "mainstream_moves"]
    for condition in R.CONDITIONS:
        for cost in R.CROSS_COSTS:
            rows = [by[(seed, condition, cost)] for seed in R.SEEDS]
            variation[f"{condition},{cost}"] = {
                f: [float(r[f]) for r in rows] for f in watch}
    OUT["seed_variation"] = variation

    report_text = (ARTIFACTS / "report.md").read_text(encoding="utf-8")
    OUT["report_tables"] = report_tables(report_text, results)
    OUT["provenance"] = provenance()
    OUT["provenance_match"] = all(v["match"]
                                  for v in OUT["provenance"].values())
    OUT["results_rows"] = len(results)
    OUT["event_count"] = len(events)

    (ARTIFACTS / "review_probe.json").write_text(
        json.dumps(OUT, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8")

    print("independent aggregation mismatches:",
          OUT["independent_aggregation"]["mismatch_count"])
    print("snapshot/period integrity errors:",
          OUT["snapshot_period_integrity"]["total_error_count"])
    print("focal decomposition by cell:")
    for cell, d in cell_decomp.items():
        print(f"  {cell}: focal_pp={d['focal_pp']:.1f} "
              f"focal_w={fnum(d['focal_welfare'])} "
              f"home0_w={fnum(d['focal_end_home0_welfare'])} "
              f"other_n={fnum(d['focal_end_other_n'], 1)} "
              f"other_w={fnum(d['focal_end_other_welfare'])} "
              f"endfocal_pp={fnum(d['end_period_focal_pp'], 1)} "
              f"endfocal_w={fnum(d['end_period_focal_welfare'])} "
              f"leavers={d['leaver_counts']} "
              f"ext_home_moves={d['extremist_home_moves']}")
    print("tie probe:", OUT["tie_probe"])
    print("concentration:")
    for cell, d in conc_out.items():
        shares = {k: round(v, 4) for k, v in d["target_share"].items()}
        print(f"  {cell}: target_share={shares} "
              f"target_hhi={fnum(d['target_hhi'])} "
              f"final_pop={d['final_pop_all']} "
              f"final_pop_hhi={fnum(d['final_pop_hhi'])}")
    bad = [c for c in OUT["report_tables"]["cell_means"] if not c["match"]]
    bad += [c for c in OUT["report_tables"]["seed_deltas"] if not c["match"]]
    print("report table mismatches:", len(bad))
    print("provenance all match:", OUT["provenance_match"])
    print("wrote artifacts/review_probe.json")


if __name__ == "__main__":
    main()
