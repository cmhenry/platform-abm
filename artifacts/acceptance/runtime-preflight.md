# Runtime prerequisites observed for sandbox acceptance

These are operator-run mechanical controls, **not** final supervisor/compute-handoff acceptance.

## Dev agent runtime

A real Bubblewrap launch using selected system mounts and a fresh PID namespace ran Python as namespace PID 2 and reported that `/home/ubuntu/.ssh` was not visible. The final agent wrapper and its frozen-input/controller-file probes remain to be independently accepted after Coder's handoff.

## Compute containers

Both hosts pulled the same pinned OCI manifest:

`docker://python@sha256:1284ed9f6807edb3fb05db99bce501971395b964ea445bc6d19d4eb5712ffeb6`

Each generated `/mnt/platform-abm/models/acceptance-python-3.13.sif` is 43,462,656 bytes. The separately generated SIF files have different build hashes:

- compute-1: `bc9479d1115c407fa6d62d4654b9d77d4e1409d22ca74a7484e018230f8c4c84`
- compute-2: `0780335d97ff3ff6d90d81a190227a2df333e816fbae345d7083ad2b5d0fafc8`

On both hosts, real Apptainer execution with `--cleanenv --containall --no-home --no-mount hostfs,bind-paths,cwd` reported neither host SSH files nor `/mnt/bluesky-scraper` visible. The image's `/usr/local/bin/python3` reported Python 3.13.18. These commands do not by themselves establish network isolation.

## GPU execution

`research-os-acceptance-gpu-native.service` ran a CUDA PTX vector-addition control on the NVIDIA L4 inside the Apptainer image using `--nv`. All 256 elements matched their host-computed reference with zero maximum absolute error. No model or research-data inference was performed.

The operator launcher held `/tmp/research-os-compute-2-gpu.lock`; a competing nonblocking `flock` returned1. After completion the lock was independently acquired successfully and `nvidia-smi` showed no GPU compute process. This qualifies mutual exclusion through that claim; it does not prevent an unrelated program that ignores the claim from using the GPU.

The transient user unit reported exit0, runtime1.158s, CPU511ms, peak memory118.6M. Saved actual outputs: `gpu-native-result.json` and `gpu-native-control.json` in this directory. Source: `scripts/acceptance/gpu_probe.py` and `gpu_native_control.py`.

## CPU disconnect control

A container on compute-1 read the retained `results.csv` and `events.jsonl` after a declared20-second delay, introduced solely to make connection loss observable. It did not rerun or change the scientific model. The submitting SSH connection closed at Unix time1796192095.8065007 while the native unit was active/running. The output finished at1796192116.311987 and reconciled12result rows and11,532events (12run metadata,5,760activation,5,760snapshot records).

Native unit: `research-os-acceptance-cpu-disconnect.service`; invocation `fb7908f60a0248b99cd90ca4639d4237`. Live native properties before disconnect showed CPUQuotaPerSecUSec1s, MemoryMax536870912 and RuntimeMaxUSec1min. Exact remote result: `/mnt/platform-abm/runs/sandbox-acceptance-01/native-cpu/outputs/result.json`. Standard error was empty. Source: `scripts/acceptance/cpu_native_probe.py`.

This proves native detached-job survival on compute-1. Duplicate-submission handling and recovery through the new Research OS handoff still require their integrated acceptance.

## GPU-host disconnect limitation

A separate manager-lifetime control on compute-2 failed honestly: `research-os-acceptance-gpu-manager.service` (invocation `7bc8b90e16634fa0ab333b209c09ddbd`) wrote its start record, then was stopped after the submitting SSH connection closed. More than 180 seconds later, the 20-second control had no completion file. The native journal recorded Stopping/Stopped and `loginctl` reported `Linger=no`. No linger, service, privilege, SSH-trust, or infrastructure settings were changed.

The first exercise therefore uses an attached, bounded SSH wait for the minimal GPU job; detached GPU recovery is not qualified. This does not invalidate the successful actual CUDA/control result above or the separate compute-1 disconnect result. The new job handoff must preserve this distinction rather than populate a false disconnect-survival assertion.
