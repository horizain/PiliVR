"""Single-session Colab driver for R6-A & R6-B (active streaming heartbeats -> 0 idle timeout!)."""
import os, sys, time, glob, tarfile, argparse, subprocess
from pathlib import Path

def spawn(name, cmd):
    fp = open(f'/content/{name}.log', 'w')
    p = subprocess.Popen(cmd, shell=True, cwd='/content', stdin=subprocess.DEVNULL, stdout=fp, stderr=subprocess.STDOUT)
    return p, fp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['r6a', 'r6b'], required=True)
    ap.add_argument('--init_dir', required=True)
    ap.add_argument('--multiview', type=int, default=1)
    ap.add_argument('--warmup_steps', type=int, default=150)
    ap.add_argument('--joint_steps', type=int, default=1600)
    ap.add_argument('--qat_steps', type=int, default=500)
    args = ap.parse_args()

    os.chdir('/content')
    t0 = time.time()
    prep_dir = 'r6_prepared' if args.multiview == 1 else f'r6_mv{args.multiview}_prepared'
    out_dir = f'/content/r6_runs/{"R6_A" if args.mode == "r6a" else "R6_B"}'

    print(f"=== {args.mode.upper()} Stage 1: Models + Train/Dev Clips + NYU + TUM + R6 Teachers (mv={args.multiview}) ===", flush=True)
    procs = {
        'models':      spawn('r6_models',  'python3 -u /content/fetch_r6_models.py'),
        'acquire':     spawn('r6_acquire', 'python3 -u /content/r5_acquire.py --manifest /content/r5_manifest.json --out /content/r5_raw --workers 16 --splits train,dev'),
        'nyu':         spawn('r6_nyu',     'python3 -u /content/nyu.py'),
        'groundtruth': spawn('r6_tum',     'python3 -u /content/groundtruth.py'),
    }
    teachers_started = False
    tracks_started = False

    while True:
        if not teachers_started and Path('/content/versions.json').exists():
            procs['teachers'] = spawn('r6_teachers', f'python3 -u /content/r6_teachers.py --raw_dir /content/r5_raw --out_dir /content/{prep_dir} --multiview {args.multiview}')
            teachers_started = True
            print(f"[{time.time()-t0:5.0f}s] models ready -> started streaming r6_teachers (mv={args.multiview})!", flush=True)
        if not tracks_started and Path('/content/gt.done').exists():
            Path('/content/build_tracks.py').write_text(
                "import motion_truth\nfrom pathlib import Path\n"
                "for f in sorted(Path('depth_gt').glob('*.npz')): motion_truth.make(f)\n"
                "Path('tracks/done').touch()\n"
            )
            procs['tracks'] = spawn('r6_tracks', 'python3 -u /content/build_tracks.py')
            tracks_started = True
            print(f"[{time.time()-t0:5.0f}s] TUM ready -> started build_tracks!", flush=True)

        st = {k: ('RUN' if p.poll() is None else f'EXIT({p.returncode})') for k, (p, _) in procs.items()}
        gpu = subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader').strip()
        print(f"[{time.time()-t0:5.0f}s] raw={len(glob.glob('/content/r5_raw/*.npz'))} prep={len(glob.glob(f'/content/{prep_dir}/*.npz'))} nyu={len(glob.glob('/content/nyu/*.npz'))} tum={len(glob.glob('/content/depth_gt/*.npz'))} tr={len(glob.glob('/content/tracks/*.npz'))} | GPU={gpu} | {st}", flush=True)
        if teachers_started and tracks_started and all(p.poll() is not None for p, _ in procs.values()):
            break
        time.sleep(20)

    for k, (p, fp) in procs.items():
        fp.close()
        assert p.returncode == 0, f"{k} failed ({p.returncode}): " + Path(f'/content/r6_{k}.log' if k in ('models','acquire','nyu','teachers','tracks') else f'/content/r6_tum.log').read_text()[-800:]

    print(f"\n>>> STARTING {args.mode.upper()} TRAINING at {time.time()-t0:.0f}s <<<", flush=True)
    cmd = [
        'python3', '-u', '/content/r6_train.py',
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
        assert rc == 0, f"r6_train failed with {rc}"
    print(f"\n=== {args.mode.upper()} ALL DONE in {(time.time()-t0)/60:.1f} min ===", flush=True)

if __name__ == '__main__':
    main()
