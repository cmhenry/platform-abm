"""Read retained simulation output in a deliberately delayed CPU job.

The delay is an explicit disconnect-survival control, not scientific runtime.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import time

inputs = Path('/inputs')
outputs = Path('/outputs')
(outputs/'started.json').write_text(json.dumps({'started_at': time.time(), 'disconnect_control_delay_seconds': 20}))
time.sleep(20)
with (inputs/'results.csv').open() as handle:
    rows = list(csv.DictReader(handle))
counts = Counter()
with (inputs/'events.jsonl').open() as handle:
    for line in handle:
        event = json.loads(line)
        counts[event['type']] += 1
result = {'status': 'pass', 'result_rows': len(rows), 'event_lines': sum(counts.values()),
          'event_kinds': dict(counts), 'finished_at': time.time(),
          'source': 'retained platform-abm diagnostic; no simulation rerun',
          'qualification': 'native CPU runtime/disconnect control, not final supervisor handoff'}
assert rows and counts
with (outputs/'result.json').open('x') as handle:
    json.dump(result, handle, indent=2)
print(json.dumps(result), flush=True)
