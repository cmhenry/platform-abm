"""Read only the native tool-result spillover already delivered to this session."""
import json
from pathlib import Path
p = Path('/home/ubuntu/projects/workbench-reference/outputs/platform-ecology-autonomy-01/hermes-home/cache/spillover/call_K4h2TDuGZ7EYLtj12UT6kzLM.txt')
x = json.loads(p.read_text())
print(json.dumps({k:v for k,v in x.items() if k != 'activities'}, indent=2))
for a in x.get('activities', []):
    if a.get('kind') in ('completed', 'message', 'end_turn'):
        print(json.dumps(a))
