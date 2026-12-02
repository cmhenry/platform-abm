"""Report diagnostics derived from the recorded event ledger.

Every value here is reconstructed from ``events.jsonl`` plus ``run_meta``;
no scientific constant is copied into the report independently of the model
output.  The helper is used only to generate ``artifacts/report.md`` and does
not change the CSV contract.
"""

from __future__ import annotations

from collections import defaultdict


def _mean(values):
    values = list(values)
    # Do not silently drop undefined seed metrics or change their denominator.
    if any(v is None for v in values):
        return None
    return sum(values) / len(values) if values else None


def _metrics(snaps):
    snaps = list(snaps)
    return {
        "person_periods": len(snaps),
        "welfare": _mean(s["welfare"] for s in snaps),
        "alignment": _mean(s["alignment"] for s in snaps),
        "movement_cost": _mean(s["movement_cost"] for s in snaps),
        "harm": _mean(s["harm_received"] for s in snaps),
    }


def group_runs(events):
    runs = defaultdict(list)
    for event in events:
        runs[(event["seed"], event["condition"],
              float(event["cross_cost"]))].append(event)
    return dict(runs)


def _action_share(counts, name):
    total = sum(counts.values())
    return counts.get(name, 0) / total if total else None


def _run_stats(events):
    meta = events[0]
    acts = [e for e in events if e["type"] == "activation"]
    snaps = [e for e in events if e["type"] == "snapshot"]
    mainstream = set(meta["mainstream_ids"])
    extremists = set(meta["extremist_ids"])
    focal = meta["focal_platform"]
    home = meta["initial_homes"]
    main_snaps = [s for s in snaps if s["actor_type"] == "mainstream"]

    focal_snaps = [s for s in main_snaps
                   if s["focal_resident_at_activation"]]
    initial_focal = [s for s in main_snaps if s["initial_home"] == focal]
    moved_ids = {
        a["actor"] for a in acts
        if a["actor_type"] == "mainstream"
        and a["home_before"] != a["home_after"]
    }
    never_ids = sorted(j for j in mainstream
                       if home[j] == focal and j not in moved_ids)
    never_snaps = [s for s in main_snaps if s["actor"] in never_ids]

    # The mixed portfolio adds governance at the highest platform index.
    added_platform = meta["platform_count"] - 1
    added_ids = sorted(j for j in mainstream
                       if home[j] == added_platform)
    added_snaps = [s for s in main_snaps if s["actor"] in added_ids]

    ext_acts = [a for a in acts if a["actor_type"] == "extremist"]
    action_counts = {
        name: sum(1 for a in ext_acts if a["action"] == name)
        for name in ("inactive", "local", "cross")
    }
    extremist_home_moves = sum(
        1 for a in ext_acts if a["home_before"] != a["home_after"])

    dose = defaultdict(float)
    for act in ext_acts:
        if act["victims"]:
            dose[act["target"]] += sum(act["doses"])
    total_dose = sum(dose.values())
    target_hhi = (sum((v / total_dose) ** 2 for v in dose.values())
                  if total_dose else None)

    residential_hhi = []
    final_pop = []
    for period in range(meta["periods"]):
        period_snaps = [s for s in snaps if s["period"] == period]
        homes = [s["home"] for s in period_snaps]
        if homes:
            residential_hhi.append(
                sum((homes.count(p) / len(homes)) ** 2
                    for p in range(meta["platform_count"])))
            final_pop = [homes.count(p)
                         for p in range(meta["platform_count"])]

    def by_actor(field):
        values = defaultdict(list)
        for snap in main_snaps:
            values[snap["actor"]].append(snap[field])
        return dict(values)

    return {
        "meta": meta,
        "focal": _metrics(focal_snaps),
        "initial_focal": _metrics(initial_focal),
        "never_ids": never_ids,
        "never": _metrics(never_snaps),
        "added": _metrics(added_snaps),
        "added_fraction": (len(added_ids) / len(mainstream)
                           if mainstream else None),
        "system": _metrics(main_snaps),
        "welfare_by_actor": by_actor("welfare"),
        "alignment_by_actor": by_actor("alignment"),
        "harm_by_actor": by_actor("harm_received"),
        "mainstream_moves": sum(
            1 for a in acts
            if a["actor_type"] == "mainstream"
            and a["home_before"] != a["home_after"]),
        "action_counts": action_counts,
        "action_shares": {
            name: _action_share(action_counts, name)
            for name in ("inactive", "local", "cross")
        },
        "extremist_home_moves": extremist_home_moves,
        "target_dose": dict(dose),
        "target_hhi": target_hhi,
        "mean_residential_hhi": _mean(residential_hhi),
        "final_residential_hhi": (residential_hhi[-1]
                                  if residential_hhi else None),
        "final_pop": final_pop,
    }


def _actor_mean(stats, ids, field):
    values = []
    for actor in ids:
        values.extend(stats[field].get(actor, []))
    return _mean(values)


def _cell_mean(stats_by_key, keys, fn):
    return _mean(fn(stats_by_key[key]) for key in keys)


def build_diagnostics(events):
    runs = group_runs(events)
    stats = {key: _run_stats(run) for key, run in runs.items()}
    conditions = sorted({key[1] for key in stats})
    costs = sorted({key[2] for key in stats})
    seeds = sorted({key[0] for key in stats})
    focal = next(iter(stats.values()))["meta"]["focal_platform"]

    cells = {}
    for condition in conditions:
        for cost in costs:
            keys = [k for k in stats
                    if k[1] == condition and k[2] == cost]
            if not keys:
                continue
            same_homogeneous = []
            never_gain = []
            for key in keys:
                hom = stats.get((key[0], "homogeneous", cost))
                if hom is None:
                    continue
                ids = stats[key]["never_ids"]
                same = _actor_mean(hom, ids, "welfare_by_actor")
                same_homogeneous.append(same)
                never = stats[key]["never"]["welfare"]
                never_gain.append(None if never is None or same is None
                                  else never - same)
            cells[(condition, cost)] = {
                "focal_n": _cell_mean(
                    stats, keys, lambda s: s["focal"]["person_periods"]),
                "focal_welfare": _cell_mean(
                    stats, keys, lambda s: s["focal"]["welfare"]),
                "focal_alignment": _cell_mean(
                    stats, keys, lambda s: s["focal"]["alignment"]),
                "focal_harm": _cell_mean(
                    stats, keys, lambda s: s["focal"]["harm"]),
                "fixed_n": _cell_mean(
                    stats, keys,
                    lambda s: s["initial_focal"]["person_periods"]),
                "fixed_welfare": _cell_mean(
                    stats, keys, lambda s: s["initial_focal"]["welfare"]),
                "never_n": _cell_mean(
                    stats, keys, lambda s: s["never"]["person_periods"]),
                "never_welfare": _cell_mean(
                    stats, keys, lambda s: s["never"]["welfare"]),
                "never_alignment": _cell_mean(
                    stats, keys, lambda s: s["never"]["alignment"]),
                "never_harm": _cell_mean(
                    stats, keys, lambda s: s["never"]["harm"]),
                "same_homogeneous_welfare": _mean(same_homogeneous),
                "never_gain": _mean(never_gain),
                "inactive_share": _cell_mean(
                    stats, keys,
                    lambda s: s["action_shares"]["inactive"]),
                "local_share": _cell_mean(
                    stats, keys, lambda s: s["action_shares"]["local"]),
                "cross_share": _cell_mean(
                    stats, keys, lambda s: s["action_shares"]["cross"]),
                "extremist_home_moves": sum(
                    stats[key]["extremist_home_moves"] for key in keys),
                "inactive_events": sum(
                    stats[key]["action_counts"]["inactive"]
                    for key in keys),
                "attack_events": sum(
                    stats[key]["action_counts"]["local"]
                    + stats[key]["action_counts"]["cross"]
                    for key in keys),
                "target_hhi": _cell_mean(
                    stats, keys, lambda s: s["target_hhi"]),
                "residential_hhi": _cell_mean(
                    stats, keys, lambda s: s["mean_residential_hhi"]),
                "final_residential_hhi": _cell_mean(
                    stats, keys, lambda s: s["final_residential_hhi"]),
                "final_pop": next(iter(stats[key]["final_pop"]
                                       for key in keys), None),
                "system_alignment": _cell_mean(
                    stats, keys, lambda s: s["system"]["alignment"]),
                "mainstream_moves": _cell_mean(
                    stats, keys, lambda s: s["mainstream_moves"]),
            }

    # Direct governance-alignment transfer to initial added-platform
    # residents versus the residual associated with movers.  Weight the
    # per-agent transfer by that cohort's mainstream share.
    alignment_decomposition = {}
    for cost in costs:
        total_deltas = []
        direct_deltas = []
        for seed in seeds:
            mix = stats.get((seed, "mixed", cost))
            hom = stats.get((seed, "homogeneous", cost))
            if mix is None or hom is None:
                continue
            total_deltas.append(
                mix["system"]["alignment"] - hom["system"]["alignment"])
            per_agent = (mix["added"]["alignment"]
                         - hom["added"]["alignment"])
            direct_deltas.append(per_agent * mix["added_fraction"])
        total = _mean(total_deltas)
        direct = _mean(direct_deltas)
        alignment_decomposition[cost] = {
            "total": total,
            "direct": direct,
            "sorting": (None if total is None or direct is None
                        else total - direct),
        }

    # Seed structural invariance, computed rather than asserted.
    watched = {
        "system alignment": lambda s: s["system"]["alignment"],
        "mainstream move counts": lambda s: s["mainstream_moves"],
        "action shares": lambda s: tuple(
            s["action_shares"][n] for n in ("inactive", "local", "cross")),
        "target-dose HHI": lambda s: s["target_hhi"],
        "system harm": lambda s: s["system"]["harm"],
        "system welfare": lambda s: s["system"]["welfare"],
        "focal-at-activation welfare": lambda s: s["focal"]["welfare"],
        "focal-at-activation harm": lambda s: s["focal"]["harm"],
        "fixed-initial cohort welfare": lambda s: s["initial_focal"]["welfare"],
    }
    invariance = {}
    for name, getter in watched.items():
        ranges = []
        identical = True
        for condition in conditions:
            for cost in costs:
                keys = [k for k in stats
                        if k[1] == condition and k[2] == cost]
                values = [getter(stats[key]) for key in keys]
                if any(v is None for v in values):
                    # Undefined metrics are not evidence of seed invariance.
                    identical = False
                    continue
                if len(values) > 1:
                    if isinstance(values[0], tuple):
                        span = 0.0 if all(v == values[0]
                                          for v in values) else 1.0
                    else:
                        span = max(values) - min(values)
                    ranges.append(span)
                    if span > 1e-9:
                        identical = False
        invariance[name] = {
            "identical": identical,
            "max_range": max(ranges) if ranges else 0.0,
        }

    return {
        "cells": cells,
        "alignment_decomposition": alignment_decomposition,
        "invariance": invariance,
        "focal_platform": focal,
    }
