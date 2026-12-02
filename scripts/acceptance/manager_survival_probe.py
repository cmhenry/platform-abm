"""Bounded user-manager survival probe for the approved GPU launch route."""
from pathlib import Path
import json
import sys
import time
root = Path(sys.argv[1])
assert root.is_dir() and not root.is_symlink()
with (root/'manager-started.json').open('x') as out:
    json.dump({'started_at': time.time(), 'delay_seconds': 20}, out)
time.sleep(20)
with (root/'manager-survived.json').open('x') as out:
    json.dump({'status': 'pass', 'finished_at': time.time(), 'purpose': 'user-manager disconnect survival; no GPU computation'}, out)
