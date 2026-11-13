#!/usr/bin/env python3
"""Preserve the ETA-completion gate if the live planning manager fails.

This also protects an already-running pre-fix manager without replacing its
loaded code or repeating planner/model work. It never runs model inference.
"""
import json
import os
from pathlib import Path
import signal
import time

root = Path(__file__).resolve().parents[1]
logs = root/'logs'
run = json.loads((logs/'shared_gp_planning/run.json').read_text())
controller, launcher = run['held_parents']
assert 'run_eta_parallel.py' in Path('/proc/%d/cmdline'%controller).read_text()
assert 'run_shared_gp_maptr.sh' in Path('/proc/%d/cmdline'%launcher).read_text()
while True:
    status = json.loads((logs/'shared_gp_planning/status.json').read_text())
    proc = Path('/proc/%d/stat'%run['pid'])
    alive = proc.exists() and proc.read_text().split()[2] != 'Z'
    if status['phase'] == 'CACHES_READY':
        print('Validated planning caches ready; existing controller owns release.', flush=True)
        break
    if status['phase'] == 'FAILED' or not alive:
        eta = json.loads((logs/'eta_parallel_status.json').read_text())
        if eta['phase'] == 'COMPLETE':
            os.kill(launcher, signal.SIGCONT)
            print('ETA complete; serial cached run may proceed.', flush=True)
            break
        os.kill(launcher, signal.SIGSTOP)
        os.kill(controller, signal.SIGCONT)
    time.sleep(1)
