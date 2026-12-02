"""Independent ledger checks; no model parameter changes or extra experiment cells."""
import csv
import json
import math
import hashlib
import statistics
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
import run_experiment as R

ROOT = Path(__file__).resolve().parent.parent
A = R.ARTIFACTS

def audit():
    events = [json.loads(s) for s in (A/'events.jsonl').read_text().splitlines()]
    rows = list(csv.DictReader((A/'results.csv').open()))
    runs = defaultdict(list)
    for e in events:
        runs[(e['seed'], e['condition'], e['cross_cost'])].append(e)
    assert len(rows) == len(runs) == 12
    assert len({(r['seed'],r['condition'],r['cross_cost']) for r in rows}) == 12
    assert R.best_home_mainstream(0,[0],[0.3],[-1,-1,1],[0,0,0],[1,1,1])[0] == 0
    assert R.best_home_extremist(0,[2],[-1],[-1,-1,1]) == (0,0.3)
    assert R.choose_extremist_action(0,[0,1],[-1,1,-1],0.1,[1])['action'] == 'inactive'
    summaries = []
    for row in rows:
        key = (int(row['seed']),row['condition'],float(row['cross_cost']))
        es = runs[key]
        assert es == R.run_one(*key), ('deterministic replay', key)
        meta = es[0]
        gov = meta['governance']
        homes = list(meta['initial_homes'])
        mainstream = set(meta['mainstream_ids'])
        prev_harm = [0.0]*3
        prev_pop = [sum(homes[j]==p for j in mainstream) for p in range(3)]
        residential_hhi = []
        for period in range(meta['periods']):
            pe = [e for e in es[1:] if e['period']==period]
            assert [e['type'] for e in pe] == ['activation']*24+['snapshot']*24
            acts,snaps = pe[:24],pe[24:]
            assert [e['actor'] for e in acts] == meta['order_schedule'][period] == R.order_for(key[0],period)
            assert Counter(e['actor'] for e in snaps) == Counter(range(24))
            delivered = [0.0]*3
            for e in acts:
                j = e['actor']; before = homes[j]
                assert e['home_before']==before
                if j in mainstream:
                    candidates = []
                    for p in range(3):
                        forecast = prev_harm[p]/prev_pop[p] if prev_pop[p] else 0.0
                        score = 1-abs(meta['preferences'][j]-gov[p])/2-(0.3 if p!=before else 0)-forecast
                        candidates.append((round(score,12),p==before,-p))
                    expected = -max(candidates)[2]
                    assert e['home_after']==expected
                    forecast = prev_harm[expected]/prev_pop[expected] if prev_pop[expected] else 0
                    assert math.isclose(e['forecast_harm'],forecast,abs_tol=1e-12)
                homes[j]=e['home_after']
                if j not in mainstream:
                    # Independently enumerate local/cross payoffs in documented tie order.
                    best = 0.0; target = None
                    for p in [homes[j]]+[p for p in range(3) if p!=homes[j]]:
                        n = sum(homes[v]==p for v in mainstream)
                        payoff = n*meta['permeability'][p]*0.1-(0 if p==homes[j] else key[2])
                        if n and payoff > best+1e-12:
                            target,best=p,payoff
                    assert e['target']==target
                    if target is not None:
                        delivered[target]+=sum(e['doses'])
            prev_harm=delivered
            prev_pop=[sum(homes[j]==p for j in mainstream) for p in range(3)]
            residential_hhi.append(sum((homes.count(p)/24)**2 for p in range(3)))
        snaps=[e for e in es if e['type']=='snapshot' and e['actor_type']=='mainstream']
        for prefix, subset in [('system',snaps),('focal',[e for e in snaps if e['focal_resident_at_activation']]),('focal_initial_cohort',[e for e in snaps if e['initial_home']==0])]:
            for suffix,eventfield in [('alignment','alignment'),('movement_cost','movement_cost'),('harm','harm_received')]:
                assert math.isclose(float(row[prefix+'_'+suffix]),statistics.mean(e[eventfield] for e in subset),abs_tol=1e-9)
            field = prefix+'_mainstream_welfare' if prefix in ('system','focal') else prefix+'_welfare'
            value=statistics.mean(e['alignment']-e['movement_cost']-e['harm_received'] for e in subset)
            assert math.isclose(float(row[field]),value,abs_tol=1e-9)
        summaries.append({'seed':key[0],'condition':key[1],'cross_cost':key[2], 'mean_residential_hhi':statistics.mean(residential_hhi), 'final_residential_hhi':residential_hhi[-1]})
    svg=ET.parse(A/'figure.svg').getroot()
    assert svg.tag.endswith('svg')
    labels=[t.text for t in svg.iter() if t.tag.endswith('text')]
    for condition in R.CONDITIONS:
        for cost in R.CROSS_COSTS:
            for field in ('system_mainstream_welfare','focal_mainstream_welfare'):
                expected=f"{statistics.mean(float(r[field]) for r in rows if r['condition']==condition and float(r['cross_cost'])==cost):.3f}"
                assert expected in labels, ('SVG value',expected)
    contrasts=[]
    for cost in R.CROSS_COSTS:
        def mean(condition,field):
            return statistics.mean(float(r[field]) for r in rows if r['condition']==condition and float(r['cross_cost'])==cost)
        contrasts.append({'cross_cost':cost, **{field:mean('mixed',field)-mean('homogeneous',field) for field in ('system_mainstream_welfare','system_alignment','system_harm','system_movement_cost','focal_mainstream_welfare','focal_initial_cohort_welfare')}})
    return {'status':'pass','event_count':len(events),'result_rows':len(rows),'checks':['exact replay of all cells','per-period ordering and unique snapshots','analytic tie regression','extremist migration probe','zero-profit inactivity probe','independent home/action optimality and forecast replay','independent mainstream aggregation','SVG XML and plotted numeric labels'], 'residential_concentration':summaries,'mean_paired_contrasts':contrasts}

if __name__=='__main__':
    result=audit()
    paths=[ROOT/'scripts/run_experiment.py',ROOT/'scripts/check_model.py',
           ROOT/'scripts/supervisor_audit.py',ROOT/'scripts/report_diagnostics.py',
           A/'events.jsonl',A/'results.csv',A/'figure.svg',A/'report.md']
    result['hashes']={R.display_path(p):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in paths if p.exists()}
    (A/'supervisor-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
