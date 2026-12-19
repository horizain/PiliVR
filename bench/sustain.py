"""Concatenate the three clips 10 times, decode continuously with a 30 Hz pacing clock."""
import json
import subprocess
import imageio_ffmpeg
import numpy as np
from run_bench import CACHE, RAW, REMOTE, state, push, deploy_runtime, device_model, shell
from run_video import CLIPS, describe, latency

def main():
    manifest=CACHE/"mix.txt"
    manifest.write_text("".join(f"file '{clip}.mp4'\n" for clip in CLIPS)*10)
    path=CACHE/"mix.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-y","-v","error","-f","concat",
                    "-i",str(manifest),"-c","copy","-movflags","+faststart",str(path)],check=True)
    deploy_runtime()
    push(CACHE/"videobench")
    device_model("zip_320","vk")
    push(path)
    shell(f"chmod 755 {REMOTE}/videobench")
    if state()["wake"]!="Awake": shell("input keyevent KEYCODE_WAKEUP")
    before=state()
    print(before,flush=True)
    if before["thermal"]>=3 or before["battery"]<14:
        raise RuntimeError("battery low or device too warm")
    r=shell(f"cd {REMOTE} && LD_LIBRARY_PATH=. ./videobench zip_320 320 192 mix.mp4 1 0 1 30 0.015 0",
            limit=240,check=False)
    after=state()
    print(after,flush=True)
    if r.returncode: raise RuntimeError(r.stderr[-1200:])
    csv=RAW/"sustain.csv"
    csv.write_text(r.stdout)
    t=np.genfromtxt(csv,delimiter=",",names=True)
    assert len(t)==3000 and np.array_equal(t["i"],np.arange(3000))
    assert np.max(np.abs(t["pts_us"]-t["i"]*40000))<1000
    s=t[30:]
    deadline=(s["i"]+1)*1000/30
    lag=s["finish_ms"]-deadline
    info=dict(before=before,after=after,source_fps=25,pace_hz=30,frames=len(t),excluded=30,
              runtime=list(dict.fromkeys(r.stderr.splitlines())),elapsed_ms=float(t["finish_ms"][-1]),
              all_frames=describe(t),steady=describe(s),first_500=describe(s[:500]),last_500=describe(s[-500:]),
              deadline_misses=int((lag>0).sum()),max_lateness_ms=float(max(0,lag.max())),
              over_one_buffer=int((lag>1000/30).sum()))
    (RAW/"sustain.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    print(info["steady"],"deadline misses",info["deadline_misses"],"max lateness",info["max_lateness_ms"])

if __name__=="__main__":
    main()
