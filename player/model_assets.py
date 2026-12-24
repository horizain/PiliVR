"""Pinned DA2 E4 (448) and R3 Response 1234 (518) V69 contexts and legacy ncnn bundles."""
import hashlib
from pathlib import Path

BENCH=Path(__file__).resolve().parent.parent/"bench"
E4_DIR=Path(__file__).resolve().parent/"assets"/"qnn"/"e4"
E4_HASHES={
    448:"b59f8c128a546f12ad5e969ed8207997bd7d53e83a3d2493a3b3a276dae9d0f0",
    518:"50d014ce955cea411638988b611cc746cc3b567012ccee42852a257a804d84c3",
}
# Experimental 518 graphs retain the original graph name. Never substitute
# them via e4_context() or relax validation of the default APK.
E4_TILE_HASHES={
    "heads2":"60d000ef9b4de60c38b5d5573100af690ee04e57e08ccee0cdb509a1d7bfd1c8",
    "query128":"63a0efb0fa095787de6d883942e739fe5b2aaf2e0b6a5ada25a441238037ac7a",
}

def e4_trial_context(plan):
    path=BENCH/".cache"/"da2"/"e4_trials"/plan/"da2_518_a16_htp_v69.bin"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=E4_TILE_HASHES[plan]:
        raise ValueError(f"Unverified 518 trial context for {plan}")
    return path


def e4_context(width):
    path=E4_DIR/f"da2_{width}_a16_htp_v69.bin"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=E4_HASHES[width]:
        raise ValueError(f"Unexpected DA2 context for {width}: {path}")
    return path


def validate_e4(z):
    expected={f"assets/qnn/da2_{w}_a16_htp_v69.bin":sha for w,sha in E4_HASHES.items()}
    if sorted(n for n in z.namelist() if n.startswith("assets/qnn/"))!=sorted(expected):
        raise ValueError("Expected only the 448 E4 and 518 R3 contexts")
    for name,sha in expected.items():
        if z.getinfo(name).compress_type!=0 or hashlib.sha256(z.read(name)).hexdigest()!=sha:
            raise ValueError(f"Compressed or incorrect context: {name}")
    return "da2-r3-response-1234-518+e4-448"

SIZES={320:192,384:224,512:288}
ROOTS={"edge01":BENCH/"experiments/edge01/assets","stock":BENCH/".cache",
       "dance160": BENCH / ".cache",
       "final_temporal":BENCH/"experiments/pilivr_final_temporal_v1/assets"}
WEIGHTS={
    "edge01":"2987bc2943f08e6c786eebbcf4c2ae675ffcbb25bba9474bf894e8f18abfa393",
    "stock":"1a1c48efa6a4f19523fa7ac395ef2c2b6c40483fe1f069ea812af77bdc6d3237",
    "dance160":"fcfca803d6b3eaad1501e81a7d2555523fdefed2acd55c94c80163b1d8cf3f86",
    "final_temporal":"42a572651b6a3c3f3466c36760471728fcf7223999796b0a5222b6e4a87942d9",
}
GRAPHS={
    320:"1bb14b338cdb17784bbf0db0013a877993ae96ba1059cf6eb8cfd6b26aa02eb5",
    384:"4a9bcabd306ad5a5bb6e931220467d508e747cccf232a8bbcf6572daaaa3572d",
    512:"19b57047b77d98069de2af113c7a295312a3da709254c8120e886cfd091239cd",
}

def check(path,expected):
    with path.open("rb") as f:
        actual=hashlib.file_digest(f,"sha256").hexdigest()
    if actual!=expected:raise ValueError(f"Unexpected model file {path.name} ({actual})")
    return path

def bundle(name):
    root=ROOTS[name]
    graphs={}
    for w in SIZES:
        weights=check(root/f"zip_{w}.ncnn.bin",WEIGHTS[name])
        graphs[w]=check(root/f"zip_{w}.ncnn.param",GRAPHS[w])
    return weights,graphs

def validate_zip(z,expected=None):
    files=[p for p in z.namelist() if p.startswith("assets/zip_") or p=="assets/zip.bin"]
    if sorted(files)!=sorted(["assets/zip.bin","assets/zip_model.txt",*[f"assets/zip_{w}.param" for w in SIZES]]):
        raise ValueError("Expected one shared ZipDepth weight file and three unique graphs")
    digest=hashlib.sha256(z.read("assets/zip.bin")).hexdigest()
    model=next((name for name,sha in WEIGHTS.items() if digest==sha),None)
    if not model or expected and expected!=model:raise ValueError(f"Wrong ZipDepth weights ({digest})")
    for w in SIZES:
        if hashlib.sha256(z.read(f"assets/zip_{w}.param")).hexdigest()!=GRAPHS[w]:
            raise ValueError(f"Wrong input graph {w}")
    return model
