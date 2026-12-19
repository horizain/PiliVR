"""Remove this benchmark's known temporary files only, on the selected USB PICO."""
from run_bench import adb,shell,REMOTE,MODELS

def cleanup():
    if shell("getprop ro.product.model").stdout.strip()!="A9210":
        raise RuntimeError("Expected one USB Pico A9210")
    if shell(f"test -d {REMOTE}",check=False).returncode:
        print("No benchmark directory")
        return
    if shell(f"cd {REMOTE} && pwd -P").stdout.strip()!="/data/local/tmp/pilivr_depth_bench_1":
        raise RuntimeError("Unexpected scratch directory")
    if not shell("pidof depthbench videobench record decodecheck",check=False).returncode:
        raise RuntimeError("A benchmark may still be running")
    names={"libncnn.so","libonnxruntime.so","one.rgb","middle.rgb","tum.rgb","depth.f32","video.f32",
           "midd.f32","first.nv12","stereo.rgba","da2.onnx","da3.onnx","model.onnx_data","record",
           "depthbench","decodecheck","videobench","mix.mp4","pedestrian_area.mp4","sunflower.mp4",
           "rush_hour.mp4","sample.mp4"}
    names.update(key+ext for key in MODELS for ext in (".ncnn.bin",".ncnn.param"))
    adb("shell","rm","-f",*[REMOTE+"/"+f for f in sorted(names)])
    if adb("shell","rmdir",REMOTE,check=False).returncode:
        print("Retained directory with other files")
    else:
        print("Temporary files removed")

if __name__=="__main__":
    cleanup()
