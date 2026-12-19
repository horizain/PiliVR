"""Fixed temporal windows, no network or device access. Work in bench/.cache."""
from pathlib import Path
import json
import numpy as np
import cv2 as cv

CACHE = Path(__file__).resolve().parent / ".cache"
WINDOWS = [
    ("desk1", "freiburg1_desk", 66),
    ("walk1", "freiburg3_walking_xyz", 105),
    ("desk2", "freiburg1_desk", 390),
    ("walk2", "freiburg3_walking_xyz", 498),
]
N = 60

def read_times(folder, name):
    return [(float(t), rel) for t, rel in (line.split() for line in
            (folder / f"{name}.txt").read_text().splitlines() if line and not line.startswith("#"))]

def prepare():
    manifest, references = [], []
    with (CACHE / "tum.rgb").open("wb") as dest:
        for scene, dataset, start in WINDOWS:
            folder = CACHE / ("rgbd_dataset_" + dataset)
            colors = read_times(folder, "rgb")[start:start+N]
            depths = read_times(folder, "depth")
            assert len(colors) == N
            for k, (t, rel) in enumerate(colors):
                td, drel = min(depths, key=lambda x: abs(t-x[0]))
                im = cv.imread(str(folder / rel), cv.IMREAD_COLOR)
                dep = cv.imread(str(folder / drel), cv.IMREAD_UNCHANGED)
                assert im.shape == (480, 640, 3) and dep.shape == (480, 640) and dep.dtype == np.uint16
                # Center crop the registered pair, no stretching. Keep every video frame.
                rgb = cv.cvtColor(im[60:420], cv.COLOR_BGR2RGB)
                rgb.tofile(dest)
                if not manifest:
                    rgb.tofile(CACHE / "one.rgb")
                valid = abs(td-t) <= .020
                references.append(dep[60:420] if valid else np.zeros((360,640),np.uint16))
                manifest.append(dict(scene=scene, dataset=dataset, index=k, color=rel, depth=drel,
                                     time=t, delta_ms=round((td-t)*1000,4), use_gt=valid))
    np.save(CACHE / "tum_gt.npy", np.stack(references))
    (CACHE / "frames.json").write_text(json.dumps(manifest, indent=1))
    print(len(manifest), "RGB frames,", sum(v["use_gt"] for v in manifest), "depth pairs within 20 ms")

if __name__ == "__main__":
    prepare()
