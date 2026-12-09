"""Run a trusted TMax fixture and its native verifier in separate offline containers.

The coordinator calls preflight(task, image=...) for each task before model access.
Use create(task, image=..., run_id=...) for a fresh workspace for every attempt.
Both operations require a local Linux Docker daemon enforcing cgroups v2. The
student never receives host paths, control files, native tests, or container APIs.
"""
import base64
import hashlib
import json
import os
from pathlib import PurePosixPath
import re
import selectors
import subprocess
import tempfile
import time
import uuid


class TerminalInfraError(RuntimeError):
    """An environment or verifier error. This is not a model failure."""


class InvalidTask(TerminalInfraError):
    pass


WORKSPACE = '/home/user'
OUTPUT_BYTES = 2 * 1024 * 1024
ACTION_SECONDS = 30


def checked_path(path):
    p = PurePosixPath(path)
    if str(p) != path or '..' in p.parts or p.parts[:3] != ('/', 'home', 'user') or len(p.parts) < 4:
        raise InvalidTask('Path outside the designated workspace: ' + repr(path))
    return path


def validate_task(task):
    fixtures = task['fixtures']
    files = {checked_path(p) for p in fixtures}
    outputs = {checked_path(p) for p in task['output_paths']}
    if not outputs or outputs & files or set(task['input_paths']) != files:
        raise InvalidTask('Expected disjoint input fixtures and declared output files')
    for path in task.get('directories', []):
        if path != WORKSPACE:
            checked_path(path)
    for stem in ('test_initial_state', 'test_final_state'):
        digest = hashlib.sha256(task[stem].encode()).hexdigest()
        if digest != task['native_sha256'][stem + '.py']:
            raise InvalidTask('Native verifier digest mismatch: ' + stem)
    for path, content in fixtures.items():
        if hashlib.sha256(content.encode()).hexdigest() != task['fixture_sha256'][path]:
            raise InvalidTask('Fixture digest mismatch: ' + path)


def _docker(args, *, input_data=b'', timeout=60, limit=256 * 1024):
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile() as payload:
        payload.write(input_data)
        payload.seek(0)
        proc = subprocess.Popen(['docker', *args], stdin=payload, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            output = bytearray()
            with selectors.DefaultSelector() as ready:
                ready.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0 or not ready.select(left):
                        raise TerminalInfraError('Docker operation timed out: ' + args[0])
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    if len(output) + len(chunk) > limit:
                        raise TerminalInfraError('Docker control output exceeded its bound')
                    output.extend(chunk)
            status = proc.wait(timeout=max(1, deadline - time.monotonic()))
            if status:
                details = output.decode('utf-8', 'replace')[:2500]
                raise TerminalInfraError('Docker ' + args[0] + ' failed (' + str(status) + '): ' + details)
            return bytes(output)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()


_RUNTIME_VALIDATED = False


def check_runtime():
    global _RUNTIME_VALIDATED
    if _RUNTIME_VALIDATED:
        return
    if _docker(['info', '--format', '{{.CgroupVersion}}']).strip() != b'2':
        raise TerminalInfraError('This runner requires a Linux Docker daemon with cgroups v2')
    _RUNTIME_VALIDATED = True


def _flags(name):
    return ['--name', name, '--pull=never', '--read-only', '--network=none', '--ipc=none',
            '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=1000:1000',
            '--pids-limit=48', '--cpus=1', '--memory=512m', '--memory-swap=512m',
            '--ulimit=nofile=256:256', '--ulimit=core=0:0', '--ulimit=fsize=16777216:16777216',
            '--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=32m,nr_inodes=1024,mode=1777',
            '--tmpfs=/home/user:rw,nosuid,nodev,noexec,size=32m,nr_inodes=1024,uid=1000,gid=1000,mode=0700',
            '--log-driver=none', '--workdir=/home/user', '-e', 'HOME=/home/user',
            '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'OMP_NUM_THREADS=1', '-e', 'PYTEST_DISABLE_PLUGIN_AUTOLOAD=1']


# All Python snippets run inside the corresponding container, never on the host.
_FIXTURES = '''
import base64, json, os, pathlib, sys
payload = json.load(sys.stdin)
for path in payload['directories']:
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)
for path, value in payload['fixtures'].items():
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(value.encode('utf-8'))
'''
_NATIVE = _FIXTURES + '''
import contextlib, io, pytest
for path, value in payload['outputs'].items():
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(base64.b64decode(value, validate=True))
path = pathlib.Path('/tmp/grade/test_native.py')
path.parent.mkdir()
path.write_bytes(payload['source'].encode('utf-8'))
with contextlib.redirect_stdout(io.StringIO()) as buf, contextlib.redirect_stderr(buf):
    result = int(pytest.main([str(path), '-q', '-p', 'no:cacheprovider', '--noconftest', '--disable-warnings']))
print(json.dumps({'code': result,'log': buf.getvalue()[-6000:]}))
'''
_ACTION = '''
import json, os, signal, subprocess, sys, tempfile
args = json.load(sys.stdin)
# Independent commands retain filesystem, cwd and exported environment. State is
# agent-owned and never sourced by the verifier or the outside coordinator.
script = r"""
if [ -f /tmp/.tmax_session ]; then source /tmp/.tmax_session; fi
trap 'rc=$?; { printf "cd -- %q\\n" "$PWD"; export -p; declare -f; } > /tmp/.tmax_session; exit $rc' EXIT
eval -- "$1"
"""
with tempfile.TemporaryFile() as buf:
    proc = subprocess.Popen(['/bin/bash', '--noprofile', '--norc', '-c', script, 'tmax', args['action']],
                            stdin=subprocess.DEVNULL, stdout=buf, stderr=buf, start_new_session=True)
    try:
        status = proc.wait(timeout=args['seconds'])
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        status = 124
    size = buf.seek(0, 2)
    buf.seek(0)
    msg = buf.read(12000).decode('utf-8','replace')
    if size > 12000: msg += '\\n[tool output truncated]'
    if status == 124: msg += '\\n[command timeout]'
    print(json.dumps({'status': status, 'output': msg}, ensure_ascii=True))
'''
_EXPORT = '''
import base64, json, os, pathlib, stat, sys
paths = json.load(sys.stdin)
out = {}
root = pathlib.Path('/home/user')
for path in paths:
    p = pathlib.Path(path)
    # Treat a symlink, device, absent file, or excessive artifact as a missing
    # submitted answer. Never copy a path, link, executable bit, or raw archive.
    try:
        if p.resolve(strict=True) != p or root not in p.parents: continue
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (OSError, RuntimeError):
        continue
    with os.fdopen(fd, 'rb') as fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > 2097152: continue
        data = fh.read(2097153)
        if len(data) <= 2097152: out[path] = base64.b64encode(data).decode('ascii')
print(json.dumps(out))
'''


def _payload(task):
    return {'directories': task.get('directories', []), 'fixtures': task['fixtures']}


def _native(task, image, which, outputs):
    payload = _payload(task)
    payload.update(source=task[which], outputs=outputs)
    name = 'tmaxcheck-v-' + uuid.uuid4().hex[:18]
    try:
        data = _docker(['run', '--rm', '-i', *_flags(name), '--entrypoint=python3', image, '-I', '-c', _NATIVE],
                       input_data=json.dumps(payload).encode(), timeout=60)
    except BaseException:
        try:
            _docker(['rm', '-f', name], timeout=10)
        except TerminalInfraError:
            pass
        raise
    report = json.loads(data)
    if report['code'] not in (0, 1):
        raise TerminalInfraError('Invalid verifier execution: ' + report['log'])
    return report


def preflight(task, *, image):
    validate_task(task)
    check_runtime()
    initial = _native(task, image, 'test_initial_state', {})
    if initial['code'] != 0:
        raise TerminalInfraError('Native initial-state tests failed: ' + initial['log'])
    untouched = _native(task, image, 'test_final_state', {})
    if untouched['code'] != 1:
        raise TerminalInfraError('Native verifier accepts untouched workspace')
    return {'task_id': task['task_id'], 'initial_passed': True, 'untouched_reward': 0}


class TaskEnvironment:
    def __init__(self, task, image, run_id, timeout_s):
        self.task = task
        self.image = image
        label = re.sub(r'[^a-z0-9-]', '-', run_id.lower())[:20] or 'run'
        self.name = 'tmaxcheck-' + label + '-' + uuid.uuid4().hex[:16]
        self.deadline = time.monotonic() + timeout_s
        self.closed = False
        try:
            _docker(['run', '-d', '--rm', *_flags(self.name), '--entrypoint=/bin/sleep', image, str(timeout_s)])
            # Fail closed if the daemon reports support but suppresses controller limits.
            probe = "import os,pathlib; p=pathlib.Path('/sys/fs/cgroup'); assert os.geteuid()==1000; assert (p/'pids.max').read_text().strip()=='48'; assert int((p/'memory.max').read_text())==536870912; q,t=(p/'cpu.max').read_text().split(); assert int(q)==int(t); assert os.statvfs('/home/user').f_files<=1024"
            _docker(['exec', self.name, 'python3', '-I', '-c', probe])
            _docker(['exec', '-i', self.name, 'python3', '-I', '-c', _FIXTURES], input_data=json.dumps(_payload(task)).encode())
        except BaseException:
            self.close()
            raise

    def execute(self, action):
        if not isinstance(action, str) or len(action.encode()) > 65536 or '\x00' in action:
            return 'Invalid bash action', 2
        left = self.deadline - time.monotonic()
        if left <= 1:
            raise TimeoutError('Task episode reached its time limit')
        seconds = min(ACTION_SECONDS, max(1, int(left) - 1))
        data = _docker(['exec', '-i', self.name, 'python3', '-I', '-c', _ACTION],
                       input_data=json.dumps({'action': action, 'seconds': seconds}).encode(), timeout=seconds + 10)
        result = json.loads(data)
        return result['output'], result['status']

    def grade(self):
        outputs = _docker(['exec', '-i', self.name, 'python3', '-I', '-c', _EXPORT],
                          input_data=json.dumps(self.task['output_paths']).encode(), limit=3 * OUTPUT_BYTES)
        by_path = json.loads(outputs)
        if not set(by_path) <= set(self.task['output_paths']):
            raise TerminalInfraError('Returned undeclared output file')
        if any(len(base64.b64decode(v, validate=True)) > OUTPUT_BYTES for v in by_path.values()):
            raise TerminalInfraError('Output file too large')
        self.close()
        report = _native(self.task, self.image, 'test_final_state', by_path)
        return int(report['code'] == 0)

    def close(self):
        if self.closed:
            return
        try:
            _docker(['rm', '-f', self.name], timeout=15)
        except TerminalInfraError as error:
            if 'No such container' not in str(error):
                raise
        self.closed = True


def create(task, *, image, run_id, timeout_s=900):
    validate_task(task)
    check_runtime()
    return TaskEnvironment(task, image, run_id, timeout_s)
