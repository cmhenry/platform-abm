#!/usr/bin/env python3
"""Bounded platform-ecology pilot.

Run with: python3 -B scripts/run_experiment.py

Standard library only.  The model is a theoretical diagnostic: 24 fixed-
preference community agents on three platforms, one focal platform (0), two
governance portfolios (homogeneous / mixed), and low/high cross-platform
action costs.  See docs/lab-notebook.md and artifacts/report.md.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def resolve_artifacts() -> Path:
    """Select the writable artifact directory.

    Local development defaults to ``artifacts/``.  The compute handoff mounts
    this worktree read-only at ``/input`` and requires all writes under
    ``/output``; an explicit override is also available for ad-hoc runs.
    """
    override = os.environ.get("ABM_ARTIFACTS")
    if override:
        return Path(override).resolve()
    input_root = Path(os.environ.get("ABM_INPUT_ROOT", "/input"))
    try:
        if SCRIPTS.resolve().is_relative_to(input_root.resolve()):
            return Path(os.environ.get("ABM_OUTPUT", "/output")).resolve()
    except (OSError, ValueError):
        pass
    return ROOT / "artifacts"


ARTIFACTS = resolve_artifacts()


def display_path(path: Path) -> str:
    """Report a path relative to ROOT when possible, else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


from report_diagnostics import build_diagnostics  # noqa: E402

SEEDS = [11, 22, 33]
PERIODS = 20
PLATFORM_COUNT = 3
FOCAL_PLATFORM = 0
MOVE_COST = 0.3
CROSS_COSTS = [0.1, 1.0]
DOSE_SCALE = 0.1
ATTACK_BENEFIT = 1.0
LOCAL_ACTION_COST = 0.0

GOVERNANCE = {
    "homogeneous": [-1, -1, -1],
    "mixed": [-1, -1, 1],
}
# Permeability is bundled with governance, not an independent platform
# quality: -1 is aligned/protective, +1 is permissive/less protective.
PERM_BY_GOVERNANCE = {-1: 0.2, 1: 1.0}

# 4 extremists (preference -1, motivated by attack returns) and 20 mainstream
# agents.  Preferences are fixed and identical in every cell.
EXTREMIST_IDS = [0, 1, 2, 3]
MAINSTREAM_IDS = list(range(4, 24))
PREFERENCES = [
    -1.0, -1.0, -1.0, -1.0,
    -0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5,
    0.7, 0.9, -0.9, -0.7, -0.5, -0.3, -0.1, 0.1,
    0.3, 0.5, 0.7, 0.9,
]
# Initial homes are matched across all four cells.  Focal platform 0 has two
# extremists and eight mainstream agents; platform 1 likewise; platform 2 has
# four mainstream agents and no extremists.
INITIAL_HOMES = [
    0, 0, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2,
]
N_AGENTS = len(PREFERENCES)
EXTREMIST_SET = set(EXTREMIST_IDS)
MAINSTREAM_SET = set(MAINSTREAM_IDS)
CONDITIONS = ["homogeneous", "mixed"]

CSV_FIELDS = [
    "seed", "condition", "cross_cost", "platform_count", "governance",
    "permeability", "focal_platform", "periods",
    "focal_mainstream_person_periods", "focal_mainstream_welfare",
    "focal_alignment", "focal_movement_cost", "focal_harm",
    "focal_initial_cohort_person_periods", "focal_initial_cohort_welfare",
    "focal_initial_cohort_alignment", "focal_initial_cohort_movement_cost",
    "focal_initial_cohort_harm",
    "system_mainstream_person_periods", "system_mainstream_welfare",
    "system_alignment", "system_movement_cost", "system_harm",
    "extremist_person_periods", "extremist_mean_payoff",
    "extremist_alignment", "extremist_movement_cost", "extremist_attack_payoff",
    "extremist_action_share_inactive", "extremist_action_share_local",
    "extremist_action_share_cross", "total_harm_delivered",
    "total_attack_events", "target_hhi", "mainstream_move_rate",
    "mainstream_moves", "final_pop_p0", "final_pop_p1", "final_pop_p2",
    "focal_empty_flag", "notes",
]


def alignment(preference: float, governance: int) -> float:
    """Mainstream alignment; no platform-index or portfolio quality bonus."""
    return 1.0 - abs(preference - governance) / 2.0


def permeability(governance: int) -> float:
    return PERM_BY_GOVERNANCE[governance]


def order_for(seed: int, period: int) -> list[int]:
    """Exogenous activation order keyed only by seed and period."""
    rng = random.Random(seed * 100003 + period * 7919)
    order = list(range(N_AGENTS))
    rng.shuffle(order)
    return order


def forecast_for(prev_harm: list[float], prev_pop: list[int],
                 destination: int) -> tuple[float, int]:
    """Prior-period exposure per mainstream resident at destination.

    A zero prior population is explicit: forecast is 0 and the population is
    returned for logging rather than dividing silently.
    """
    population = prev_pop[destination]
    if population <= 0:
        return 0.0, population
    return prev_harm[destination] / population, population


def best_home_mainstream(actor: int, homes: list[int], prefs: list[float],
                         governance: list[int], prev_harm: list[float],
                         prev_pop: list[int]):
    current = homes[actor]
    best = None
    for destination in range(PLATFORM_COUNT):
        move = MOVE_COST if destination != current else 0.0
        forecast, fpop = forecast_for(prev_harm, prev_pop, destination)
        score = (alignment(prefs[actor], governance[destination])
                 - move - forecast)
        # Round before tie-breaking: an analytic tie such as 0.65 - 0.3 vs
        # 0.35 must favour the current home, not flip on 1e-17 float noise.
        key = (round(score, 12), 1 if destination == current else 0,
               -destination)
        if best is None or key > best[0]:
            best = (key, destination, score, move, forecast, fpop)
    return best[1], best[2], best[3], best[4], best[5]


def best_home_extremist(actor: int, homes: list[int], prefs: list[float],
                        governance: list[int]):
    """Extremists choose home from aligned-home payoff minus movement only.

    Raid returns enter realized period payoff after home choice and action
    choice. Ignoring anticipated action returns is a myopic assumption,
    not a requirement for separating home/target or charging movement once.
    """
    current = homes[actor]
    best = None
    for destination in range(PLATFORM_COUNT):
        move = MOVE_COST if destination != current else 0.0
        score = alignment(prefs[actor], governance[destination]) - move
        key = (round(score, 12), 1 if destination == current else 0,
               -destination)
        if best is None or key > best[0]:
            best = (key, destination, score, move)
    return best[1], best[3]


def choose_extremist_action(actor: int, homes: list[int],
                            governance: list[int], cross_cost: float,
                            mainstream_ids: list[int]):
    """Choose inactive / local / cross, targeting current mainstream residents."""
    current = homes[actor]
    candidates = [{
        "action": "inactive", "target": None, "victims": [], "doses": [],
        "dose": 0.0, "action_cost": 0.0, "payoff": 0.0,
    }]
    targets = [current] + [p for p in range(PLATFORM_COUNT) if p != current]
    for target in targets:
        victims = [j for j in mainstream_ids if homes[j] == target]
        if not victims:
            continue
        dose = permeability(governance[target]) * DOSE_SCALE
        action_cost = LOCAL_ACTION_COST if target == current else cross_cost
        payoff = ATTACK_BENEFIT * dose * len(victims) - action_cost
        candidates.append({
            "action": "local" if target == current else "cross",
            "target": target,
            "victims": victims,
            "doses": [dose] * len(victims),
            "dose": dose,
            "action_cost": action_cost,
            "payoff": payoff,
        })
    best = candidates[0]
    for candidate in candidates[1:]:
        if candidate["payoff"] > best["payoff"] + 1e-12:
            best = candidate
    return best


def run_one(seed: int, condition: str, cross_cost: float) -> list[dict]:
    governance = GOVERNANCE[condition]
    perm = [permeability(g) for g in governance]
    homes = INITIAL_HOMES.copy()
    orders = [order_for(seed, p) for p in range(PERIODS)]
    prev_harm = [0.0] * PLATFORM_COUNT
    prev_pop = [
        sum(1 for j in MAINSTREAM_IDS if INITIAL_HOMES[j] == p)
        for p in range(PLATFORM_COUNT)
    ]
    events: list[dict] = [{
        "type": "run_meta",
        "seed": seed,
        "condition": condition,
        "cross_cost": cross_cost,
        "periods": PERIODS,
        "platform_count": PLATFORM_COUNT,
        "focal_platform": FOCAL_PLATFORM,
        "governance": governance,
        "permeability": perm,
        "move_cost": MOVE_COST,
        "dose_scale": DOSE_SCALE,
        "attack_benefit": ATTACK_BENEFIT,
        "local_action_cost": LOCAL_ACTION_COST,
        "preferences": PREFERENCES,
        "initial_homes": INITIAL_HOMES,
        "extremist_ids": EXTREMIST_IDS,
        "mainstream_ids": MAINSTREAM_IDS,
        "order_schedule": orders,
        "command": "python3 -B scripts/run_experiment.py",
    }]

    for period in range(PERIODS):
        harm_received = [0.0] * N_AGENTS
        move_paid = [0.0] * N_AGENTS
        attack_payoff = [0.0] * N_AGENTS
        focal_flag = [False] * N_AGENTS
        delivered = [0.0] * PLATFORM_COUNT

        for actor in orders[period]:
            home_before = homes[actor]
            if actor in EXTREMIST_SET:
                destination, move = best_home_extremist(
                    actor, homes, PREFERENCES, governance)
                homes[actor] = destination
                move_paid[actor] = move
                choice = choose_extremist_action(
                    actor, homes, governance, cross_cost, MAINSTREAM_IDS)
                target = choice["target"]
                victims = choice["victims"]
                dose = choice["dose"]
                payoff = choice["payoff"]
                if victims:
                    for victim in victims:
                        harm_received[victim] += dose
                    delivered[target] += dose * len(victims)
                attack_payoff[actor] = payoff
                event = {
                    "type": "activation",
                    "seed": seed,
                    "condition": condition,
                    "cross_cost": cross_cost,
                    "period": period,
                    "actor": actor,
                    "actor_type": "extremist",
                    "home_before": home_before,
                    "home_after": destination,
                    "movement_cost": move,
                    "alignment": alignment(PREFERENCES[actor],
                                           governance[destination]),
                    "target": target,
                    "action": choice["action"],
                    "victims": victims,
                    "victim_count": len(victims),
                    "doses": choice["doses"],
                    "dose": dose if victims else 0.0,
                    "attack_payoff": payoff,
                    "action_cost": choice["action_cost"],
                    "received_harm_so_far": harm_received[actor],
                    "forecast_harm": None,
                    "forecast_pop": None,
                    "focal_resident_at_activation": False,
                }
            else:
                focal_flag[actor] = (home_before == FOCAL_PLATFORM)
                destination, score, move, forecast, fpop = best_home_mainstream(
                    actor, homes, PREFERENCES, governance, prev_harm, prev_pop)
                homes[actor] = destination
                move_paid[actor] = move
                event = {
                    "type": "activation",
                    "seed": seed,
                    "condition": condition,
                    "cross_cost": cross_cost,
                    "period": period,
                    "actor": actor,
                    "actor_type": "mainstream",
                    "home_before": home_before,
                    "home_after": destination,
                    "movement_cost": move,
                    "alignment": alignment(PREFERENCES[actor],
                                           governance[destination]),
                    "target": None,
                    "action": "none",
                    "victims": [],
                    "victim_count": 0,
                    "doses": [],
                    "dose": 0.0,
                    "attack_payoff": 0.0,
                    "action_cost": 0.0,
                    "received_harm_so_far": harm_received[actor],
                    "forecast_harm": forecast,
                    "forecast_pop": fpop,
                    "home_score": score,
                    "focal_resident_at_activation": focal_flag[actor],
                }
            events.append(event)

        for actor in range(N_AGENTS):
            home_alignment = alignment(PREFERENCES[actor],
                                       governance[homes[actor]])
            if actor in EXTREMIST_SET:
                welfare = (home_alignment - move_paid[actor]
                           + attack_payoff[actor])
            else:
                welfare = (home_alignment - move_paid[actor]
                           - harm_received[actor])
            events.append({
                "type": "snapshot",
                "seed": seed,
                "condition": condition,
                "cross_cost": cross_cost,
                "period": period,
                "actor": actor,
                "actor_type": "extremist" if actor in EXTREMIST_SET
                else "mainstream",
                "home": homes[actor],
                "initial_home": INITIAL_HOMES[actor],
                "movement_cost": move_paid[actor],
                "alignment": home_alignment,
                "harm_received": harm_received[actor],
                "attack_payoff": (attack_payoff[actor]
                                  if actor in EXTREMIST_SET else 0.0),
                "welfare": welfare,
                "focal_resident_at_activation": (
                    focal_flag[actor] if actor in MAINSTREAM_SET else False),
            })

        prev_harm = delivered
        prev_pop = [
            sum(1 for j in MAINSTREAM_IDS if homes[j] == p)
            for p in range(PLATFORM_COUNT)
        ]

    return events


def _mean(values):
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)


def summarize(events: list[dict]) -> dict:
    meta = next(e for e in events if e["type"] == "run_meta")
    activations = [e for e in events if e["type"] == "activation"]
    snapshots = [e for e in events if e["type"] == "snapshot"]
    mainstream_snaps = [s for s in snapshots
                        if s["actor_type"] == "mainstream"]
    focal_snaps = [s for s in mainstream_snaps
                   if s["focal_resident_at_activation"]]
    initial_focal_snaps = [s for s in mainstream_snaps
                           if s["initial_home"] == FOCAL_PLATFORM]
    extremist_snaps = [s for s in snapshots
                       if s["actor_type"] == "extremist"]
    extremist_acts = [a for a in activations
                      if a["actor_type"] == "extremist"]
    attack_acts = [a for a in extremist_acts if a["victims"]]
    mainstream_acts = [a for a in activations
                       if a["actor_type"] == "mainstream"]
    moves = sum(1 for a in mainstream_acts
                if a["home_before"] != a["home_after"])

    target_dose = {p: 0.0 for p in range(PLATFORM_COUNT)}
    for act in attack_acts:
        target_dose[act["target"]] += sum(act["doses"])
    total_harm = sum(target_dose.values())
    if total_harm > 0:
        hhi = sum((v / total_harm) ** 2 for v in target_dose.values())
    else:
        hhi = None

    last_period = max(s["period"] for s in snapshots)
    final_pop = [
        sum(1 for s in snapshots
            if s["period"] == last_period and s["home"] == p)
        for p in range(PLATFORM_COUNT)
    ]

    def shares():
        n = len(extremist_acts)
        if n == 0:
            return None, None, None
        return (
            sum(1 for a in extremist_acts if a["action"] == "inactive") / n,
            sum(1 for a in extremist_acts if a["action"] == "local") / n,
            sum(1 for a in extremist_acts if a["action"] == "cross") / n,
        )

    inactive_share, local_share, cross_share = shares()
    notes = []
    if not focal_snaps:
        notes.append("focal_empty")
    if not attack_acts:
        notes.append("no_attacks")
    if total_harm == 0:
        notes.append("no_harm")
    if not mainstream_snaps:
        notes.append("no_mainstream")

    def metrics(snaps):
        return {
            "person_periods": len(snaps),
            "welfare": _mean(s["welfare"] for s in snaps),
            "alignment": _mean(s["alignment"] for s in snaps),
            "movement_cost": _mean(s["movement_cost"] for s in snaps),
            "harm": _mean(s["harm_received"] for s in snaps),
        }

    focal = metrics(focal_snaps)
    initial_focal = metrics(initial_focal_snaps)
    system = metrics(mainstream_snaps)
    extremist = {
        "person_periods": len(extremist_snaps),
        "mean_payoff": _mean(s["welfare"] for s in extremist_snaps),
        "alignment": _mean(s["alignment"] for s in extremist_snaps),
        "movement_cost": _mean(s["movement_cost"] for s in extremist_snaps),
        "attack_payoff": _mean(s["attack_payoff"] for s in extremist_snaps),
    }

    return {
        "seed": meta["seed"],
        "condition": meta["condition"],
        "cross_cost": meta["cross_cost"],
        "platform_count": meta["platform_count"],
        "governance": "|".join(str(g) for g in meta["governance"]),
        "permeability": "|".join(str(p) for p in meta["permeability"]),
        "focal_platform": meta["focal_platform"],
        "periods": meta["periods"],
        "focal_mainstream_person_periods": focal["person_periods"],
        "focal_mainstream_welfare": focal["welfare"],
        "focal_alignment": focal["alignment"],
        "focal_movement_cost": focal["movement_cost"],
        "focal_harm": focal["harm"],
        "focal_initial_cohort_person_periods":
            initial_focal["person_periods"],
        "focal_initial_cohort_welfare": initial_focal["welfare"],
        "focal_initial_cohort_alignment": initial_focal["alignment"],
        "focal_initial_cohort_movement_cost":
            initial_focal["movement_cost"],
        "focal_initial_cohort_harm": initial_focal["harm"],
        "system_mainstream_person_periods": system["person_periods"],
        "system_mainstream_welfare": system["welfare"],
        "system_alignment": system["alignment"],
        "system_movement_cost": system["movement_cost"],
        "system_harm": system["harm"],
        "extremist_person_periods": extremist["person_periods"],
        "extremist_mean_payoff": extremist["mean_payoff"],
        "extremist_alignment": extremist["alignment"],
        "extremist_movement_cost": extremist["movement_cost"],
        "extremist_attack_payoff": extremist["attack_payoff"],
        "extremist_action_share_inactive": inactive_share,
        "extremist_action_share_local": local_share,
        "extremist_action_share_cross": cross_share,
        "total_harm_delivered": total_harm,
        "total_attack_events": len(attack_acts),
        "target_hhi": hhi,
        "mainstream_move_rate": moves / len(mainstream_acts)
        if mainstream_acts else None,
        "mainstream_moves": moves,
        "final_pop_p0": final_pop[0],
        "final_pop_p1": final_pop[1],
        "final_pop_p2": final_pop[2],
        "focal_empty_flag": 1 if not focal_snaps else 0,
        "notes": ";".join(notes),
    }


def rounded_row(summary: dict) -> dict:
    row = {}
    for key in CSV_FIELDS:
        value = summary.get(key)
        if isinstance(value, float):
            value = round(value, 10)
        row[key] = value
    return row


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def write_events(path: Path, events: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, sort_keys=True) + "\n")


def write_results(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def fmt(value, digits: int = 3) -> str:
    if value is None or value == "":
        return "NA"
    return f"{float(value):.{digits}f}"


def cell_mean(rows: list[dict], condition: str, cross_cost: float,
              field: str):
    values = [float(r[field]) for r in rows
              if r["condition"] == condition
              and float(r["cross_cost"]) == cross_cost
              and r[field] not in (None, "")]
    return sum(values) / len(values) if values else None


def lookup(rows: list[dict], seed: int, condition: str, cross_cost: float):
    for row in rows:
        if (row["seed"] == seed and row["condition"] == condition
                and float(row["cross_cost"]) == cross_cost):
            return row
    return None


def build_svg(rows: list[dict], path: Path) -> None:
    cells = [(condition, cost) for condition in CONDITIONS
             for cost in CROSS_COSTS]
    labels = []
    values_system = []
    values_focal = []
    for condition, cost in cells:
        labels.append(f"{condition}\n{'low' if cost == 0.1 else 'high'} cost")
        values_system.append(cell_mean(rows, condition, cost,
                                       "system_mainstream_welfare") or 0.0)
        values_focal.append(cell_mean(rows, condition, cost,
                                      "focal_mainstream_welfare") or 0.0)
    all_values = values_system + values_focal
    y_min = min(0.0, min(all_values))
    y_max = max(0.0, max(all_values))
    span = max(1e-9, y_max - y_min)
    y_max_draw = y_max + span * 0.12
    y_min_draw = y_min - span * 0.08

    width, height = 920, 470
    left, right, top, bottom = 90, 30, 82, 108
    plot_w = width - left - right
    plot_h = height - top - bottom

    def y(value):
        return top + plot_h * (y_max_draw - value) / (y_max_draw - y_min_draw)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#222}'
        '.small{font-size:12px}.axis{font-size:12px}'
        '.title{font-size:18px;font-weight:600}'
        '.sub{font-size:12px;fill:#555}</style>',
        f'<text x="{left}" y="32" class="title">Descriptive mainstream '
        'welfare by governance portfolio and cross-action cost</text>',
        f'<text x="{left}" y="54" class="sub">Means of three paired seeds; '
        'descriptive only, no significance inference.</text>',
    ]
    ticks = 5
    for i in range(ticks + 1):
        value = y_min_draw + (y_max_draw - y_min_draw) * i / ticks
        yy = y(value)
        parts.append(f'<line x1="{left}" y1="{yy:.2f}" '
                     f'x2="{left + plot_w}" y2="{yy:.2f}" '
                     'stroke="#e6e6e6" stroke-width="1"/>')
        parts.append(f'<text x="{left - 10}" y="{yy + 4:.2f}" '
                     f'text-anchor="end" class="axis">{value:.2f}</text>')
    if y_min_draw <= 0 <= y_max_draw:
        parts.append(f'<line x1="{left}" y1="{y(0):.2f}" '
                     f'x2="{left + plot_w}" y2="{y(0):.2f}" '
                     'stroke="#888" stroke-width="1"/>')
    group_w = plot_w / len(cells)
    bar_w = 48
    for idx, (condition, cost) in enumerate(cells):
        cx = left + group_w * (idx + 0.5)
        for series, colour, value in [
            (0, "#4C78A8", values_system[idx]),
            (1, "#F58518", values_focal[idx]),
        ]:
            x = cx + (series - 0.5) * (bar_w + 8) - bar_w / 2
            top_y = y(value)
            base_y = y(0)
            rect_y = min(top_y, base_y)
            rect_h = abs(base_y - top_y)
            parts.append(f'<rect x="{x:.2f}" y="{rect_y:.2f}" '
                         f'width="{bar_w}" height="{rect_h:.2f}" '
                         f'fill="{colour}"/>')
            label_y = top_y - 6 if value >= 0 else top_y + 16
            parts.append(f'<text x="{x + bar_w / 2:.2f}" '
                         f'y="{label_y:.2f}" text-anchor="middle" '
                         f'class="small">{value:.3f}</text>')
        first, second = labels[idx].split("\n")
        parts.append(f'<text x="{cx:.2f}" y="{height - 62}" '
                     f'text-anchor="middle" class="axis">{first}</text>')
        parts.append(f'<text x="{cx:.2f}" y="{height - 46}" '
                     f'text-anchor="middle" class="axis">{second}</text>')
    lx, ly = left, height - 22
    parts.append(f'<rect x="{lx}" y="{ly - 11}" width="14" height="14" '
                 'fill="#4C78A8"/>')
    parts.append(f'<text x="{lx + 20}" y="{ly}" class="small">'
                 'system mainstream welfare</text>')
    parts.append(f'<rect x="{lx + 220}" y="{ly - 11}" width="14" '
                 'height="14" fill="#F58518"/>')
    parts.append(f'<text x="{lx + 240}" y="{ly}" class="small">'
                 'focal-at-activation cohort welfare</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def build_report(rows: list[dict], paths: dict, diagnostics: dict) -> str:
    cells = diagnostics["cells"]
    decomp = diagnostics["alignment_decomposition"]
    invariance = diagnostics["invariance"]
    lines = []
    lines.append("# Bounded platform-ecology pilot: report\n")
    lines.append("**Status:** theoretical diagnostic, not an empirical "
                 "estimate. Three paired seeds, no significance claims. "
                 "The model payoff is not calibrated human welfare.\n")
    lines.append("## Question\n")
    lines.append("Holding focal platform 0 unchanged, does adding a "
                 "different governance option elsewhere improve mainstream "
                 "communities' utility, or does cross-platform extremist "
                 "activity offset those gains?\n")

    lines.append("## Design\n")
    lines.append("- Three platforms; focal platform 0 fixed at governance "
                 "`-1`. Homogeneous portfolio `[-1,-1,-1]`; mixed portfolio "
                 "`[-1,-1,+1]`.\n")
    lines.append("- Permeability is bundled with governance: `-1` platforms "
                 "are aligned/protective (`0.2`); the `+1` platform is "
                 "permissive/less protective (`1.0`). There is no universal "
                 "platform-quality bonus; alignment and protection are "
                 "distinct dimensions that this treatment changes together "
                 "only on platform 2.\n")
    lines.append("- 24 fixed-preference agents, including 4 extremists "
                 "with preference `-1`; 20 mainstream agents. Initial homes, "
                 "preferences and number of extremists are matched across "
                 "all four cells. Seeds are `[11,22,33]`, 20 periods each, "
                 "cross-action costs `0.1` and `1.0`, residential movement "
                 "cost `0.3`.\n")
    lines.append("- Mainstream alignment is `1 - |preference - governance|/2`. "
                 "Each period all agents are activated once in an exogenous "
                 "order keyed by `(seed, period)` and independent of "
                 "treatment.\n")
    lines.append("- Home choice and action choice are separate. Mainstream "
                 "agents choose one home per activation, paying `0.3` only "
                 "when the home changes; they have no attack action. "
                 "Extremists choose one home on aligned-home payoff minus "
                 "movement, then choose inactivity, local action or cross "
                 "action. The home rule is **myopic by assumption**: it "
                 "ignores anticipated raid returns. That omission is a chosen "
                 "behavioral restriction, not a requirement of separate "
                 "home/target decisions or of avoiding double counting; a "
                 "joint evaluation could anticipate raid returns while still "
                 "charging movement once and attacking once.\n")
    lines.append("- Harm: an attack on platform `t` delivers dose "
                 "`0.1 * permeability(t)` to each current mainstream "
                 "resident of `t` at that instant. Doses are deterministic "
                 "and applied immediately to identified victims, including "
                 "agents that move later in the period. Extremist attack "
                 "payoff is `1.0 * dose * victim_count - action_cost`, with "
                 "zero local action cost and the cell's cross-action cost "
                 "for cross action. With no mainstream victims, no attack "
                 "candidate exists and the agent is inactive.\n")

    lines.append("## Temporal interpretation and anticipated harm\n")
    lines.append("Within a period, activation order is sequential and "
                 "migrations and attacks change the live state immediately. "
                 "A mainstream agent's home decision maximizes current "
                 "alignment minus the movement cost (if any) minus "
                 "anticipated harm at the destination. The forecast "
                 "denominator is the preceding period's **end-period** "
                 "mainstream population at the destination; its numerator is "
                 "all harm delivered at attack times during that preceding "
                 "period. It is therefore a heuristic signal, not the exact "
                 "mean exposure of a stable resident set when population "
                 "changes within a period. Period 0 uses zero. A zero prior "
                 "population returns forecast zero explicitly and logs the "
                 "population, rather than dividing silently. Realized welfare "
                 "at the end-period snapshot is alignment at the agent's own "
                 "chosen home minus movement cost minus *all* harm the agent "
                 "actually received that period, even if received before "
                 "moving.\n")

    lines.append("## Metrics\n")
    lines.append("- **Focal-at-activation cohort welfare:** mean over "
                 "mainstream person-periods in which the agent's home "
                 "immediately before its own activation was platform 0. This "
                 "is a resident-at-own-activation cohort with a **changing "
                 "denominator**, not current residents at the end of the "
                 "period and not a fixed local population. Agents that leave "
                 "the focal platform drop out of later denominators, while "
                 "their destination outcomes can remain in the numerator for "
                 "the period in which they moved. Report tables therefore "
                 "show the cohort size.\n")
    lines.append("- **Fixed-initial cohort:** mainstream agents whose initial "
                 "home was platform 0, tracked wherever they move. It includes "
                 "emigrants' private outcomes and is not on-platform welfare.\n")
    lines.append("- **Never-moving focal residents:** the same focal "
                 "identities that never change home in a run, compared with "
                 "those identities under homogeneous governance at the same "
                 "cost. This is a post-treatment descriptive survivor "
                 "comparison, not a newly identified causal estimand.\n")
    lines.append("- **System mainstream welfare:** mean over all mainstream "
                 "person-periods. Components are reported separately: "
                 "alignment, movement cost and received harm. Welfare is "
                 "alignment minus movement minus harm.\n")
    lines.append("- **Extremist payoff:** reported separately in `results.csv` "
                 "as `extremist_mean_payoff`, `extremist_alignment`, "
                 "`extremist_movement_cost` and `extremist_attack_payoff`; it is never "
                 "netted against mainstream harm. It includes aligned home, "
                 "movement and attack return.\n")
    lines.append("- **Action shares:** shares of extremist activations that "
                 "are inactive, local or cross; all three are reported. "
                 "**Exposure:** mean harm received per mainstream "
                 "person-period.\n")
    lines.append("- **Target-dose HHI:** sum of squared target-platform "
                 "shares of total delivered dose (`1/3` to `1`), reported only "
                 "when harm is positive. It is **not residential "
                 "concentration**; the separately reconstructed all-community "
                 "end-period residential HHI is reported alongside it.\n")

    lines.append("## Parameters\n")
    lines.append("```text")
    lines.append(f"seeds = {SEEDS}")
    lines.append(f"periods = {PERIODS}")
    lines.append(f"platforms = {PLATFORM_COUNT}; focal = {FOCAL_PLATFORM}")
    lines.append(f"governance = {GOVERNANCE}")
    lines.append(f"permeability_by_governance = {PERM_BY_GOVERNANCE}")
    lines.append(f"movement_cost = {MOVE_COST}")
    lines.append(f"cross_action_costs = {CROSS_COSTS}")
    lines.append(f"dose_scale = {DOSE_SCALE}; attack_benefit = "
                 f"{ATTACK_BENEFIT}; local_action_cost = "
                 f"{LOCAL_ACTION_COST}")
    lines.append(f"preferences = {PREFERENCES}")
    lines.append(f"initial_homes = {INITIAL_HOMES}")
    lines.append("```\n")
    lines.append("Full parameter and formula provenance is in "
                 f"`{display_path(ARTIFACTS / 'parameters.json')}`.\n")

    lines.append("## Commands\n")
    lines.append("```text")
    lines.append("python3 -B scripts/run_experiment.py")
    lines.append("python3 -B scripts/check_model.py")
    lines.append("```\n")

    lines.append("## Cell means (3 seeds)\n")
    lines.append("| cell | focal-at-activation welfare | focal align | focal "
                 "move | focal harm | system welfare | system align | system "
                 "move | system harm | cross share | target-dose HHI |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for condition in CONDITIONS:
        for cost in CROSS_COSTS:
            tag = f"{condition}, cost {cost}"
            lines.append(
                f"| {tag} | "
                f"{fmt(cell_mean(rows, condition, cost, 'focal_mainstream_welfare'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'focal_alignment'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'focal_movement_cost'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'focal_harm'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'system_mainstream_welfare'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'system_alignment'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'system_movement_cost'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'system_harm'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'extremist_action_share_cross'))} | "
                f"{fmt(cell_mean(rows, condition, cost, 'target_hhi'))} |")
    lines.append("")

    lines.append("## Focal cohort and never-mover diagnostics\n")
    lines.append("The focal-at-activation mean is not a measure of benefit to unchanged "
                 "focal residents. Its denominator changes as agents leave "
                 "(focal N below), and the fixed-initial cohort includes "
                 "emigrants. The never-mover columns compare surviving focal "
                 "identities in mixed versus homogeneous governance; they are "
                 "post-treatment descriptive, not causal.\n")
    lines.append("All N columns are person-periods, not numbers of communities.\n")
    lines.append("| cohort cell | focal-at-activation N (person-periods) | focal-at-activation "
                 "welfare | fixed-initial N (person-periods) | fixed-initial welfare | "
                 "never-moving N (person-periods) | never-moving welfare | same IDs in "
                 "homogeneous | never-mover difference |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for condition in CONDITIONS:
        for cost in CROSS_COSTS:
            cell = cells[(condition, cost)]
            tag = f"{condition} @ cost {cost}"
            lines.append(
                f"| {tag} | {fmt(cell['focal_n'], 1)} | "
                f"{fmt(cell['focal_welfare'])} | {fmt(cell['fixed_n'], 1)} | "
                f"{fmt(cell['fixed_welfare'])} | {fmt(cell['never_n'], 1)} | "
                f"{fmt(cell['never_welfare'])} | "
                f"{fmt(cell['same_homogeneous_welfare'])} | "
                f"{fmt(cell['never_gain'])} |")
    lines.append("")
    low_cell = cells[("mixed", min(CROSS_COSTS))]
    high_cell = cells[("mixed", max(CROSS_COSTS))]
    lines.append(
        f"In these runs the high-cost mixed never-movers' welfare changes by "
        f"{fmt(high_cell['never_gain'])} relative to the same identities in "
        f"homogeneous governance, so there is no high-cost gain to surviving "
        f"focal residents; their alignment and harm are unchanged. At low "
        f"cost the never-mover difference is {fmt(low_cell['never_gain'])}, "
        f"consistent with diverted harm rather than a changed alignment. The "
        f"larger focal-at-activation headline also reflects composition: the "
        f"denominator falls from {fmt(cells[('homogeneous', max(CROSS_COSTS))]['focal_n'], 1)} "
        f"to {fmt(high_cell['focal_n'], 1)} at high cost as leavers drop out.\n")

    lines.append("## Action shares and concentration\n")
    lines.append("| action cell | inactive share | local share | cross share | "
                 "extremist home moves | inactive events | attack events | "
                 "target-dose HHI | mean residential HHI | final residential "
                 "HHI |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for condition in CONDITIONS:
        for cost in CROSS_COSTS:
            cell = cells[(condition, cost)]
            tag = f"{condition} @ cost {cost}"
            lines.append(
                f"| {tag} | {fmt(cell['inactive_share'])} | "
                f"{fmt(cell['local_share'])} | {fmt(cell['cross_share'])} | "
                f"{int(cell['extremist_home_moves'])} | "
                f"{int(cell['inactive_events'])} | "
                f"{int(cell['attack_events'])} | {fmt(cell['target_hhi'])} | "
                f"{fmt(cell['residential_hhi'])} | "
                f"{fmt(cell['final_residential_hhi'])} |")
    lines.append("")
    total_ext_moves = sum(int(c["extremist_home_moves"])
                          for c in cells.values())
    total_inactive = sum(int(c["inactive_events"])
                         for c in cells.values())
    total_attacks = sum(int(c["attack_events"])
                        for c in cells.values())
    target_means = ", ".join(
        f"{fmt(cells[(condition, cost)]['target_hhi'])}"
        for condition in CONDITIONS for cost in CROSS_COSTS)
    residential_means = ", ".join(
        f"{fmt(cells[(condition, cost)]['residential_hhi'])}"
        for condition in CONDITIONS for cost in CROSS_COSTS)
    final_mixed = cells[("mixed", max(CROSS_COSTS))]["final_residential_hhi"]
    lines.append(
        f"Target-dose HHI is distinct from residential concentration: its "
        f"cell means are {target_means}, while mean all-community end-period "
        f"residential HHI is {residential_means} and the final mixed/high "
        f"residential HHI is {fmt(final_mixed, 6)}. Platform count is fixed; "
        f"residential concentration is endogenous and descriptive, and no "
        f"causal effect of count or concentration is identified.\n")
    lines.append(
        f"Actual events contain {total_ext_moves} extremist home moves and "
        f"{total_inactive} inactive extremist activations "
        f"({total_attacks} attacks). The migration and inactivity margins are "
        f"therefore not exercised in these cells; synthetic probes test the "
        f"alternatives only. Every actual extremist activation attacks, and "
        f"the myopic home rule is a chosen assumption, not double-counting "
        f"necessity.\n")

    lines.append("## Seed-level mixed-minus-homogeneous comparisons\n")
    lines.append("Each row differs by treatment only within the same seed; "
                 "activation order, preferences and initial states are "
                 "matched, but endogenous decisions are not paired. These "
                 "seeds are not independent replication (see structural "
                 "invariance below).\n")
    lines.append("| cost | seed | d focal-at-activation welfare | d system "
                 "welfare | d system harm | d focal harm | d system alignment "
                 "| d system movement | d cross share |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cost in CROSS_COSTS:
        for seed in SEEDS:
            hom = lookup(rows, seed, "homogeneous", cost)
            mix = lookup(rows, seed, "mixed", cost)
            if hom is None or mix is None:
                continue

            def delta(field):
                a, b = hom.get(field), mix.get(field)
                if a in (None, "") or b in (None, ""):
                    return None
                return float(b) - float(a)

            lines.append(
                f"| {cost} | {seed} | {fmt(delta('focal_mainstream_welfare'))} | "
                f"{fmt(delta('system_mainstream_welfare'))} | "
                f"{fmt(delta('system_harm'))} | {fmt(delta('focal_harm'))} | "
                f"{fmt(delta('system_alignment'))} | "
                f"{fmt(delta('system_movement_cost'))} | "
                f"{fmt(delta('extremist_action_share_cross'))} |")
    lines.append("")

    lines.append("## Mechanism observed in these runs\n")
    for cost in CROSS_COSTS:
        values = decomp[cost]
        lines.append(
            f"- At cross cost `{cost}`, the system alignment difference is "
            f"{fmt(values['total'])}. Of that, {fmt(values['direct'], 4)} is "
            f"a direct governance-alignment transfer to the initial "
            f"platform-2 residents and {fmt(values['sorting'], 4)} is the "
            f"residual associated with movers. The gain is therefore direct "
            f"alignment transfer **plus** sorting, not sorting alone.\n")
    lines.append("The mixed portfolio creates a high-permeability platform 2. "
                 "Under low cross-action cost, extremists find platform 2 a "
                 "higher-return target than local action, diverting most harm "
                 "from focal platform 0 while concentrating it on platform 2. "
                 "Under high cross-action cost, cross raids are suppressed in "
                 "these runs, so the mixed cell retains the alignment gain "
                 "with lower system harm while local raids still expose the "
                 "focal platform. The tables show the actual direction; no "
                 "causal or significance claim is made.\n")

    lines.append("## Tie convention and seed structure\n")
    lines.append("Home scores are rounded to 12 decimals before tie-breaking; "
                 "the current home then wins, and the platform index breaks "
                 "any remaining tie. Without rounding, the preference-`0.3` "
                 "agent's mixed alternative beats home by roughly `5.6e-17` "
                 "and the tie flips. The audit keeps an explicit analytic tie "
                 "regression.\n")
    identical = [name for name, value in invariance.items()
                 if value["identical"]]
    varying = [name for name, value in invariance.items()
               if not value["identical"]]
    def joined(names):
        if len(names) <= 1:
            return "".join(names)
        return ", ".join(names[:-1]) + " and " + names[-1]

    if identical:
        text = (f"Across the three seeds, {joined(identical)} are "
                f"identical within `1e-9` in every cell")
        if varying:
            details = "; ".join(
                f"{name} max range `{invariance[name]['max_range']:.6f}`"
                for name in varying)
            text += (f"; among the monitored metrics, {joined(varying)} vary "
                     f"({details})")
        lines.append(text + ". The three paired seeds are structural "
                     "duplicates whose differences arise from activation order "
                     "changing mover exposure, not independent replication of "
                     "preferences or initial populations. Welfare and cohort "
                     "means inherit exposure variation; these ranges can change "
                     "the displayed third decimal.\n")

    lines.append("## Integrity checks\n")
    lines.append("`scripts/check_model.py` exercises pure alignment and "
                 "action-choice probes, one home decision and movement "
                 "charge, victim targeting and dose consistency, treatment "
                 "isolation (focal governance/permeability, movement cost, "
                 "preferences, initial states, order schedules), fixed "
                 "population and extremist prevalence, event/snapshot "
                 "welfare identities, and reconciliation of `results.csv` "
                 "from `events.jsonl`. It also invokes `scripts/"
                 "supervisor_audit.py` for exact deterministic replay, "
                 "per-period snapshot completeness, independent home/action "
                 "and forecast replay, independent aggregation, analytic tie "
                 "and alternative probes, and SVG XML/numeric-label checks. "
                 "The checker persists the audit's diagnostics, including "
                 "residential concentration and paired contrasts, to "
                 f"`{display_path(ARTIFACTS / 'supervisor-audit.json')}`. "
                 "It exits nonzero on failure and writes "
                 f"`{display_path(ARTIFACTS / 'checks.json')}`.\n")

    lines.append("## Provenance\n")
    lines.append("Files and SHA-256 at report generation:\n")
    for label, path in paths.items():
        path = Path(path)
        if path.exists():
            lines.append(f"- `{display_path(path)}`: "
                         f"`{sha256_file(path)}`")
    lines.append("")

    lines.append("## Limitations\n")
    lines.append("- Three paired seeds; deterministic choice rules. Seeds "
                 "are structural duplicates that vary only through exogenous "
                 "activation order. No significance, confidence interval or "
                 "population inference.\n")
    lines.append("- Governance and permeability are bundled on platform 2, "
                 "so the comparison cannot separate alignment from "
                 "protection. Platform count is fixed; residential "
                 "concentration is endogenous and reported descriptively, "
                 "and no causal effect of count or concentration is "
                 "identified.\n")
    lines.append("- Mainstream migration is myopic with a one-period "
                 "prior-exposure forecast. Extremist home choice is likewise "
                 "myopic and ignores anticipated raid returns even though "
                 "realized payoff includes them; the observed migration and "
                 "inactivity margins are untested because every actual "
                 "extremist activation attacked without moving home.\n")
    lines.append("- Harm dose, attack benefit, movement cost and preferences "
                 "are model scales, not calibrated data. Attacks target all "
                 "current mainstream residents equally and radicalization, "
                 "recruitment, networks and within-platform heterogeneity are "
                 "absent.\n")
    lines.append("- Results are sensitive to the dose/benefit scale and to "
                 "whether high-cost raids become worthwhile after endogenous "
                 "sorting; this pilot does not map that boundary.\n")
    lines.append("- The focal-at-activation denominator changes as agents "
                 "leave; the never-mover comparison is post-treatment and "
                 "descriptive, and the fixed-initial cohort includes "
                 "emigrants. None is a fixed-local-population welfare "
                 "measure. An empty denominator would be reported as NA, not "
                 "silently divided.\n")

    lines.append("## What would be worth testing next\n")
    lines.append("- Vary permeability independently of governance to "
                 "separate sorting gains from protection.\n")
    lines.append("- Sweep cross-action cost around the raid-indifference "
                 "boundary and report when high-cost cross action becomes "
                 "worthwhile after sorting.\n")
    lines.append("- Add more seeds/periods or alternative forecast rules, "
                 "and compare focal resident-at-activation with fixed-cohort "
                 "and end-period denominators.\n")
    return "\n".join(lines) + "\n"


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    all_events: list[dict] = []
    for seed in SEEDS:
        for condition in CONDITIONS:
            for cross_cost in CROSS_COSTS:
                events = run_one(seed, condition, cross_cost)
                all_events.extend(events)
                rows.append(rounded_row(summarize(events)))

    diagnostics = build_diagnostics(all_events)
    source_paths = [
        SCRIPTS / "run_experiment.py",
        SCRIPTS / "check_model.py",
        SCRIPTS / "supervisor_audit.py",
        SCRIPTS / "report_diagnostics.py",
    ]
    parameters = {
        "purpose": "bounded platform-ecology pilot",
        "status": "theoretical diagnostic; not an empirical estimate",
        "artifact_directory": display_path(ARTIFACTS),
        "seeds": SEEDS,
        "periods": PERIODS,
        "platform_count": PLATFORM_COUNT,
        "focal_platform": FOCAL_PLATFORM,
        "conditions": GOVERNANCE,
        "permeability_by_governance": PERM_BY_GOVERNANCE,
        "cross_action_costs": CROSS_COSTS,
        "movement_cost": MOVE_COST,
        "dose_scale": DOSE_SCALE,
        "attack_benefit": ATTACK_BENEFIT,
        "local_action_cost": LOCAL_ACTION_COST,
        "preferences": PREFERENCES,
        "initial_homes": INITIAL_HOMES,
        "extremist_ids": EXTREMIST_IDS,
        "mainstream_ids": MAINSTREAM_IDS,
        "formulas": {
            "alignment": "1 - abs(preference - governance)/2",
            "permeability": "bundled with governance: -1 -> 0.2, +1 -> 1.0",
            "mainstream_home_score":
                "alignment - movement_cost - prior_harm/prior_population",
            "extremist_home_score": "alignment - movement_cost",
            "dose": "permeability(target) * dose_scale",
            "attack_payoff":
                "attack_benefit * dose * victim_count - action_cost",
            "mainstream_realized_welfare":
                "alignment_at_chosen_home - movement_cost - all_received_harm",
            "extremist_realized_welfare":
                "alignment_at_chosen_home - movement_cost + attack_payoff",
        },
        "activation_order":
            "random.Random(seed*100003 + period*7919), shuffle all agent ids",
        "cells": [
            {"condition": condition, "cross_cost": cost}
            for condition in CONDITIONS for cost in CROSS_COSTS
        ],
        "commands": ["python3 -B scripts/run_experiment.py",
                     "python3 -B scripts/check_model.py"],
        "provenance": {
            display_path(path): sha256_file(path)
            for path in source_paths if path.exists()
        },
    }
    write_json(ARTIFACTS / "parameters.json", parameters)
    write_events(ARTIFACTS / "events.jsonl", all_events)
    write_results(ARTIFACTS / "results.csv", rows)
    build_svg(rows, ARTIFACTS / "figure.svg")

    report_paths = {
        "parameters": ARTIFACTS / "parameters.json",
        "events": ARTIFACTS / "events.jsonl",
        "results": ARTIFACTS / "results.csv",
        "figure": ARTIFACTS / "figure.svg",
    }
    for path in source_paths:
        report_paths[display_path(path)] = path
    (ARTIFACTS / "report.md").write_text(
        build_report(rows, report_paths, diagnostics), encoding="utf-8")

    print(f"wrote {len(rows)} result rows")
    print(f"wrote {len(all_events)} event lines")
    for condition in CONDITIONS:
        for cost in CROSS_COSTS:
            print(
                f"{condition:11s} cost={cost:.1f} "
                f"focal_w={fmt(cell_mean(rows, condition, cost, 'focal_mainstream_welfare'))} "
                f"system_w={fmt(cell_mean(rows, condition, cost, 'system_mainstream_welfare'))} "
                f"system_harm={fmt(cell_mean(rows, condition, cost, 'system_harm'))} "
                f"cross_share={fmt(cell_mean(rows, condition, cost, 'extremist_action_share_cross'))} "
                f"hhi={fmt(cell_mean(rows, condition, cost, 'target_hhi'))}")
    print(f"artifacts: {ARTIFACTS}")


if __name__ == "__main__":
    main()
