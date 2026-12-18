#!/usr/bin/env python3
"""Auto-restart training loop. Restarts train_nav.py if it exits."""
import subprocess
import sys
import os
import time

PYTHON = sys.executable
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_SCRIPT = os.path.join(SCRIPT_DIR, 'train_nav.py')
LOG_FILE = os.path.join(SCRIPT_DIR, '..', '..', 'train_phase1.log')

CMD = [
    PYTHON, '-u', TRAIN_SCRIPT,
    '--timesteps', '5000000',
    '--num-rays', '180',
    '--initial-difficulty', '0.0',
    '--checkpoint-dir', os.path.join(SCRIPT_DIR, '..', 'checkpoints_isaac'),
    '--log-dir', os.path.join(SCRIPT_DIR, '..', 'logs_isaac'),
]

restart_count = 0
while True:
    restart_count += 1
    print(f'\n=== Starting training (attempt {restart_count}) ===', flush=True)
    try:
        with open(LOG_FILE, 'a' if restart_count > 1 else 'w') as f:
            proc = subprocess.Popen(CMD, stdout=f, stderr=subprocess.STDOUT)
            proc.wait()
            exit_code = proc.returncode
    except KeyboardInterrupt:
        print('Interrupted by user')
        sys.exit(0)
    except Exception as e:
        print(f'Error: {e}')
        exit_code = -1

    print(f'Training exited with code {exit_code}', flush=True)

    if exit_code == 0:
        # Check if training actually completed (look for "Training complete!" in log)
        with open(LOG_FILE, 'r') as f:
            content = f.read()
            if 'Training complete!' in content:
                print('Training completed successfully!')
                sys.exit(0)

    # Wait before restarting
    print('Restarting in 10 seconds...', flush=True)
    time.sleep(10)
