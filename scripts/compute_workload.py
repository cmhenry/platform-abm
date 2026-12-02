#!/usr/bin/env python3
"""Bounded compute entrypoint: unchanged comparison followed by integrity checks."""
import json
import platform
import sys
from datetime import datetime, timezone
import run_experiment as R
import check_model as C


def main():
    R.main()
    C.main()
    payload = {
        'command': ['/usr/local/bin/python3', '/input/scripts/compute_workload.py'],
        'completed_at': datetime.now(timezone.utc).isoformat(),
        'python': sys.version,
        'platform': platform.platform(),
        'artifact_directory': str(R.ARTIFACTS),
        'checks_status': json.loads((R.ARTIFACTS / 'checks.json').read_text())['status'],
        'source_hashes': {R.display_path(p): R.sha256_file(p) for p in
                          sorted(R.SCRIPTS.glob('*.py'))},
    }
    R.write_json(R.ARTIFACTS / 'compute-runtime.json', payload)
    print('compute workload and semantic checks completed')


if __name__ == '__main__':
    main()
