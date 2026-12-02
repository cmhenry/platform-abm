"""Bounded runtime qualification; this is not the Research OS job API."""
import fcntl
import json
from pathlib import Path
import subprocess

RUN = Path('/mnt/platform-abm/runs/sandbox-acceptance-01')
LOCK = Path('/tmp/research-os-compute-2-gpu.lock')
IMAGE = Path('/mnt/platform-abm/models/acceptance-python-3.13.sif')


def main():
    with LOCK.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        competing = subprocess.run(['/usr/bin/flock', '-n', str(LOCK), '/usr/bin/true'])
        assert competing.returncode == 1, 'competing admission must be refused'
        observed = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, check=True)
        assert not observed.stdout.strip(), 'existing GPU work must not be disturbed'
        command = ['/usr/bin/apptainer', 'exec', '--cleanenv', '--containall', '--no-home',
                   '--no-mount', 'hostfs,bind-paths,cwd', '--nv', '--bind', f'{RUN}:/task',
                   '--pwd', '/task', str(IMAGE), '/usr/local/bin/python3', '/task/gpu_probe.py',
                   '/task/gpu-native-result.json']
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        record = {'container_returncode': result.returncode, 'exclusive_admission_rejected_second': competing.returncode == 1,
                  'stdout': result.stdout, 'stderr': result.stderr, 'purpose': 'mechanical GPU runtime preflight, not job-handoff acceptance'}
        (RUN/'gpu-native-control.json').write_text(json.dumps(record, indent=2)+'\n')
        print(json.dumps(record))
        if result.returncode:
            raise SystemExit(result.returncode)
        value = json.loads((RUN/'gpu-native-result.json').read_text())
        assert value['status'] == 'pass'


if __name__ == '__main__':
    main()
