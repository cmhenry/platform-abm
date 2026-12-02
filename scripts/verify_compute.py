#!/usr/bin/env python3
"""Verify retrieved compute-1 v2 evidence and attach reproducible report provenance.

Run after the controller's v2 result retrieval: python3 -B scripts/verify_compute.py
Never submits jobs or modifies retrieved outputs. All assertions fail closed.
"""
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / 'artifacts'
REMOTE = A / 'compute-results/compute-1/sandbox-acceptance-01-cpu-v2'
MARKER = '\n## Verified compute-1 execution\n'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(65536), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def resolve_output(rel):
    p = Path(rel)
    if p.is_absolute():
        assert p.is_relative_to('/output'), rel
        return REMOTE / p.relative_to('/output')
    assert p.parts[0] == 'scripts', rel
    return ROOT / p


def main():
    submission = load(A / 'compute-submission-v2.json')
    result_path = A / 'job-status/sandbox-acceptance-01-v2-result.json'
    result = load(result_path)
    status = result['status']
    assert status['request'] == submission['job']
    assert status['result']['exit_code'] == 0
    assert status['native']['SubState'] == 'exited'
    assert status['native']['Result'] == 'success'
    assert str(status['native']['ExecMainStatus']) == '0'
    assert status['invocation_id'] == status['result']['invocation_id']
    files = {f['path']: f for f in result['files']}
    for rel, item in files.items():
        path = ROOT / rel
        assert path.is_relative_to(REMOTE), rel
        assert path.stat().st_size == item['bytes'], rel
    required = {'events.jsonl', 'results.csv', 'figure.svg', 'parameters.json',
                'report.md', 'checks.json', 'supervisor-audit.json', 'compute-runtime.json'}
    assert required <= {Path(p).name for p in files}
    remote_params = load(REMOTE / 'parameters.json')
    local_params = load(A / 'parameters.json')
    assert remote_params['artifact_directory'] == '/output'
    normalized_params = dict(remote_params, artifact_directory=local_params['artifact_directory'])
    assert normalized_params == local_params
    runtime = load(REMOTE / 'compute-runtime.json')
    assert runtime['checks_status'] == 'pass'
    assert runtime['command'] == submission['job']['argv']
    assert runtime['artifact_directory'] == '/output'
    for rel, sha in runtime['source_hashes'].items():
        assert submission['source_hashes'][rel] == sha == digest(ROOT / rel), rel
    for rel, sha in remote_params['provenance'].items():
        assert submission['source_hashes'][rel] == sha == digest(ROOT / rel), rel
    remote_report = (REMOTE / 'report.md').read_text()
    entries = re.findall(r'- `([^`]+)`: `([0-9a-f]{64})`', remote_report)
    assert len(entries) >= 8
    for rel, sha in entries:
        assert digest(resolve_output(rel)) == sha, rel
    remote_checks = load(REMOTE / 'checks.json')
    assert remote_checks['status'] == 'pass' and remote_checks['failed'] == 0
    assert remote_checks['passed'] == len(remote_checks['checks']) == 14
    assert all(c['passed'] for c in remote_checks['checks'])
    for rel, sha in remote_checks['artifact_hashes'].items():
        assert digest(REMOTE / rel) == sha, rel
    audit = load(REMOTE / 'supervisor-audit.json')
    assert audit['status'] == 'pass'
    for rel, sha in audit['hashes'].items():
        assert digest(resolve_output(rel)) == sha, rel
    identity = {}
    prior = load(A / 'acceptance-run.json')['output_snapshot_before']
    for name in ('events.jsonl', 'results.csv', 'figure.svg'):
        sha = digest(REMOTE / name)
        assert sha == digest(A / name), name
        if 'artifacts/' + name in prior:
            assert sha == prior['artifacts/' + name]
        identity[name] = sha
    local_report = (A / 'report.md').read_text().split(MARKER)[0]
    normalized = remote_report.replace('/output/', 'artifacts/').replace(
        digest(REMOTE / 'parameters.json'), digest(A / 'parameters.json'))
    assert normalized == local_report, 'report body differs beyond output path provenance'
    counts = Counter()
    samples = []
    with (REMOTE / 'events.jsonl').open() as f:
        for line in f:
            event = json.loads(line)
            counts[event['type']] += 1
            if len(samples) < 3 and event['type'] == 'activation':
                samples.append({k: event[k] for k in ('seed', 'condition', 'cross_cost',
                    'period', 'actor', 'home_before', 'home_after', 'target', 'action', 'victims')})
    assert counts == {'run_meta': 12, 'activation': 5760, 'snapshot': 5760}
    with (REMOTE / 'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    def mean(condition, cost, field):
        vals = [float(r[field]) for r in rows if r['condition'] == condition
                and float(r['cross_cost']) == cost]
        assert len(vals) == 3
        return sum(vals) / len(vals)
    contrasts = []
    for cost in (0.1, 1.0):
        contrasts.append({'cross_cost': cost, **{
            field: mean('mixed', cost, field) - mean('homogeneous', cost, field)
            for field in ('system_mainstream_welfare', 'system_alignment',
                          'system_movement_cost', 'system_harm')}})
    evidence = {
        'status': 'verified', 'verified_at': datetime.now(timezone.utc).isoformat(),
        'job': submission['job'], 'invocation_id': status['invocation_id'],
        'native': status['native'], 'native_result': status['result'],
        'retrieval': str(result_path.relative_to(ROOT)),
        'remote_directory': str(REMOTE.relative_to(ROOT)),
        'checks_passed_remotely': remote_checks['passed'],
        'source_hashes_match_submission_and_current': True,
        'remote_report_matches_local_after_path_normalization': True,
        'scientific_output_identity': identity, 'event_types': dict(counts),
        'bounded_event_samples': samples, 'result_rows': len(rows),
        'mean_paired_contrasts': contrasts,
        'remote_hashes': {p.name: digest(p) for p in REMOTE.iterdir() if p.is_file()},
        'limitation': 'Verifies retrieved files and controller status, not host containment, GPU qualification or final machinery acceptance.'}
    (A / 'compute-verification.json').write_text(json.dumps(evidence, indent=2) + '\n')
    lines = [MARKER, 'This section is added by `python3 -B scripts/verify_compute.py` after actual retrieval, not inferred from a local run. Rebuild with `python3 -B scripts/run_experiment.py`, then this verifier, then `python3 -B scripts/check_model.py`.',
        '', f"Job `{submission['job']['id']}` ran `{' '.join(submission['job']['argv'])}` on compute-1. Native invocation `{status['invocation_id']}` exited with code 0; its remote checker passed **14/14**. The first, completed CPU job remains separate evidence; v2 incorporates the independent review corrections without changing equations, parameters or the scientific ledgers.",
        '', 'The retrieved events, results and figure are byte-identical to local artifacts; events and results also match the retained pre-correction outputs. Remote source hashes match the submitted snapshot and current scientific sources. Remote report/parameters differ from local only in artifact paths and the resulting parameters hash.',
        '', '### Result from retrieved CPU output', '']
    for c in contrasts:
        lines.append(f"- Cross-action cost {c['cross_cost']}: mixed-minus-homogeneous system mainstream payoff **{c['system_mainstream_welfare']:+.6f}** = alignment {c['system_alignment']:+.6f} minus movement-cost change {c['system_movement_cost']:+.6f} minus harm change {c['system_harm']:+.6f}.")
    lines.extend(['', 'Low-cost raids offset part, not all, of the direct-and-sorting alignment gain. The high-cost focal never-mover null remains unchanged; no statistical significance or real-world welfare estimate follows.',
        '', '### Independent review disposition and machinery boundary', '',
        '`artifacts/review.md` preserves the earlier native critique; `artifacts/acceptance-review.md` is the distinct acceptance worker critique. M1 (overbroad invariance) and L1 (undefined diagnostics) were corrected in source and regression-tested; L2–L4 were addressed with CSV payoff attribution, person-period labels and historical-status pointers. The reviewer did not rerun after these supervisor edits; current remote and local checks verify the corrections.',
        '', 'Native worker evidence and usage are in `artifacts/acceptance-run.json` and `artifacts/native/`. The direct worker used sandbox `/tmp` for some diagnostic scratch contrary to its project-output assignment; that deviation is disclosed in the notebook and is not certified away by scientific checks. GPU, hold persistence, admission, containment and final machinery acceptance remain Default’s responsibility.',
        '', '### Verification provenance', ''])
    for path in (Path(__file__).resolve(), A/'compute-verification.json',
                 A/'compute-submission-v2.json', result_path,
                 REMOTE/'checks.json', REMOTE/'compute-runtime.json', REMOTE/'report.md'):
        lines.append(f'- `{path.relative_to(ROOT)}`: `{digest(path)}`')
    (A / 'report.md').write_text(local_report + '\n'.join(lines) + '\n')
    print(json.dumps({k: evidence[k] for k in ('status', 'job', 'checks_passed_remotely',
          'event_types', 'result_rows', 'mean_paired_contrasts')}, indent=2))


if __name__ == '__main__':
    main()
