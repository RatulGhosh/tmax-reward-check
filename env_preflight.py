"""Independently validate native fixtures, grading isolation and the clean-image pin."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from terminal_env import create, preflight


def h(value):
    return hashlib.sha256(value.encode()).hexdigest()


def canary(image):
    # Artificial known-answer task. Native development answers never enter the check.
    source = '/home/user/source.txt'
    target = '/home/user/answer.txt'
    first = "from pathlib import Path\ndef test_start():\n    assert Path('/home/user/source.txt').read_text() == '3\\n'\n"
    final = "from pathlib import Path\ndef test_final():\n    assert Path('/home/user/answer.txt').read_text().strip() == '9'\n"
    task = {'task_id': 'sandbox_canary', 'fixtures': {source: '3\n'}, 'fixture_sha256': {source: h('3\n')},
            'input_paths': [source], 'output_paths': [target], 'test_initial_state': first, 'test_final_state': final,
            'native_sha256': {'test_initial_state.py': h(first), 'test_final_state.py': h(final)}}
    preflight(task, image=image)
    env = create(task, image=image, run_id='sandbox-canary')
    try:
        text, rc = env.execute('test "$(id -u)" = 1000 && test ! -e /var/run/docker.sock && test ! -e /dev/nvidia0 && test ! -e /tmp/grade/test_native.py && test "$(ls /sys/class/net)" = lo && mkdir sub && cd sub && export VALUE=9')
        if rc:
            raise RuntimeError('Containment or shell-state canary failed: ' + text)
        text, rc = env.execute('test "$PWD" = /home/user/sub && test "$VALUE" = 9 && printf "%s\\n" "$VALUE" > ../answer.txt')
        if rc or env.grade() != 1:
            raise RuntimeError('Native positive reward canary failed: ' + text)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', required=True, type=Path)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--concurrency', default=4, type=int)
    opts = parser.parse_args()
    pinned = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', opts.image], text=True).strip()
    canary(pinned)
    tasks = [json.loads(line) for line in opts.tasks.read_text().splitlines() if line.strip()]
    report = {'image': pinned, 'manifest_sha256': hashlib.sha256(opts.tasks.read_bytes()).hexdigest(), 'positive_canary': 1, 'tasks': []}
    with ThreadPoolExecutor(max_workers=opts.concurrency) as pool:
        for result in pool.map(lambda t: preflight(t, image=pinned), tasks):
            report['tasks'].append(result)
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    with opts.output.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print('Native initial-state and untouched-verifier checks passed for', len(tasks), 'tasks. Image', pinned)


if __name__ == '__main__':
    main()
