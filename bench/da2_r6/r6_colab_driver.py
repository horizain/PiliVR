"""Run R6 data preparation and training on Colab with bounded stage supervision."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def prepare(work, prep_dir, multiview, timeout, poll_interval=2):
    required = ['fetch_r6_models.py', 'r5_acquire.py', 'r5_manifest.json', 'nyu.py',
                'groundtruth.py', 'motion_truth.py', 'r6_teachers.py']
    missing = [name for name in required if not (work / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing preparation inputs in {work}: {', '.join(missing)}")
    if timeout <= 0:
        raise ValueError('Preparation timeout must be positive')
    started = time.monotonic()
    procs = {}
    markers = dict(models='versions.json', acquire='r5_raw/raw.done', nyu='nyu/done',
                   groundtruth='gt.done', teachers=f'{prep_dir}/done', tracks='tracks/done')
    def marker_version(name):
        path = work / markers[name]
        if path.is_file():
            stat = path.stat()
            return stat.st_ino, stat.st_mtime_ns
        return None

    # Only accept markers written by this run. If an earlier raw.done exists,
    # wait for acquisition before letting the streaming teacher see it.
    previous = {name: marker_version(name) for name in markers}

    def start(name, *args):
        log = work / ('r6_tum.log' if name == 'groundtruth' else f'r6_{name}.log')
        with log.open('w') as fp:
            proc = subprocess.Popen([sys.executable, '-u', *args], cwd=work, stdin=subprocess.DEVNULL,
                                    stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)
        procs[name] = (proc, log)

    def send(sig):
        for proc, _ in procs.values():
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass

    try:
        start('models', 'fetch_r6_models.py')
        start('acquire', 'r5_acquire.py', '--manifest', 'r5_manifest.json', '--out', 'r5_raw',
              '--workers', '16', '--splits', 'train,dev')
        start('nyu', 'nyu.py')
        start('groundtruth', 'groundtruth.py')
        next_report = started
        while True:
            done = set()
            for name, (proc, log) in procs.items():
                rc = proc.poll()
                if rc is None:
                    continue
                if rc:
                    with log.open('rb') as f:
                        f.seek(max(0, log.stat().st_size - 1024))
                        tail = f.read().decode(errors='replace').strip()
                    raise RuntimeError(f"{name} failed ({rc}) in {log}: {tail}")
                current = marker_version(name)
                if current is None or current == previous[name]:
                    raise RuntimeError(f"{name} exited without updating {markers[name]} (see {log})")
                done.add(name)
            if len(done) == len(markers):
                return
            now = time.monotonic()
            remaining = timeout - (now - started)
            if remaining <= 0:
                raise TimeoutError(f"Preparation exceeded {timeout}s. Pending: {sorted(markers.keys() - done)}")
            if ('models' in done and 'teachers' not in procs and
                    (previous['acquire'] is None or 'acquire' in done)):
                start('teachers', 'r6_teachers.py', '--raw_dir', 'r5_raw', '--out_dir', prep_dir,
                      '--multiview', str(multiview))
            if 'groundtruth' in done and 'tracks' not in procs:
                start('tracks', '-c', "import motion_truth\nfrom pathlib import Path\n"
                      "for f in sorted(Path('depth_gt').glob('*.npz')): motion_truth.make(f)\n"
                      "Path('tracks/done').touch()")
            if now >= next_report:
                counts = {d: len(list((work / d).glob('*.npz'))) for d in
                          ('r5_raw', prep_dir, 'nyu', 'depth_gt', 'tracks')}
                print(f"[{now-started:5.0f}s] {counts} running={sorted(procs.keys() - done)}", flush=True)
                next_report = now + 20
            time.sleep(min(remaining, poll_interval))
    except BaseException:
        # Cancel the entire process group, including downloaders started by the driver.
        send(signal.SIGTERM)
        deadline = time.monotonic() + 3
        for proc, _ in procs.values():
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                break
        send(signal.SIGKILL)
        for proc, _ in procs.values():
            proc.wait()
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['r6a', 'r6b'], required=True)
    ap.add_argument('--init_dir', required=True)
    ap.add_argument('--multiview', type=int, default=1)
    ap.add_argument('--warmup_steps', type=int, default=150)
    ap.add_argument('--joint_steps', type=int, default=1600)
    ap.add_argument('--qat_steps', type=int, default=500)
    ap.add_argument('--prepare-timeout', type=int, default=7200, help='Maximum preparation time in seconds')
    args = ap.parse_args()

    os.chdir('/content')
    t0 = time.time()
    prep_dir = 'r6_prepared' if args.multiview == 1 else f'r6_mv{args.multiview}_prepared'
    out_dir = f'/content/r6_runs/{"R6_A" if args.mode == "r6a" else "R6_B"}'

    print(f"=== {args.mode.upper()} Stage 1: Models + Train/Dev Clips + NYU + TUM + R6 Teachers (mv={args.multiview}) ===", flush=True)
    for name in ('r6_train.py', 'r6_model.py', 'r5_model.py', 'r5_train.py', 'r6_probe.py', 'r5_teachers.py',
                 Path(args.init_dir) / 'backbone.safetensors', Path(args.init_dir) / 'head.safetensors'):
        if not Path(name).is_file():
            raise FileNotFoundError(name)
    prepare(Path('/content'), prep_dir, args.multiview, args.prepare_timeout)

    print(f"\n>>> STARTING {args.mode.upper()} TRAINING at {time.time()-t0:.0f}s <<<", flush=True)
    cmd = [
        sys.executable, '-u', '/content/r6_train.py',
        '--mode', args.mode, '--init_dir', args.init_dir,
        '--prep_dir', f'/content/{prep_dir}', '--out_dir', out_dir,
        '--warmup_steps', str(args.warmup_steps),
        '--joint_steps', str(args.joint_steps),
        '--qat_steps', str(args.qat_steps),
    ]
    with open(f'/content/{args.mode}_train.log', 'w') as lf:
        p = subprocess.Popen(cmd, cwd='/content', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            lf.write(line); lf.flush()
        rc = p.wait()
        if rc:
            raise RuntimeError(f"r6_train failed with {rc}")
    print(f"\n=== {args.mode.upper()} ALL DONE in {(time.time()-t0)/60:.1f} min ===", flush=True)

if __name__ == '__main__':
    main()
