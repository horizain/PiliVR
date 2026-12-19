"""Optional host LibVLC test runtime. Never part of a headset build."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import zipfile

tools=Path(__file__).resolve().parents[1]/".tools"
root=tools/"vlc-3.0.24"
url="https://mirror.twds.com.tw/videolan/vlc/3.0.24/win64/vlc-3.0.24-win64.zip"
sha="fcf30850371ad10c9373cc4f0f4501e7dee49e3e9ae9f20c72fb2661a1ca6323"  # download.videolan.org .sha256
n=82765861
chunk=1048576
cache=tools/"vlc-parts"
def get(i):
    start=i*chunk
    end=min(start+chunk,n)-1
    p=cache/str(i)
    if not p.is_file() or p.stat().st_size!=end-start+1:
        subprocess.run(["curl.exe","-fsSL","--retry","3","--connect-timeout","10","--max-time","80",
                        "--range",f"{start}-{end}",url,"-o",p],check=True)
    assert p.stat().st_size==end-start+1
    return p
def prepare():
    if (root/"libvlc.dll").exists(): return
    cache.mkdir(parents=True,exist_ok=True)
    dest=tools/"desktop-libvlc.zip"
    if not dest.exists():
        with ThreadPoolExecutor(5) as pool:
            files=list(pool.map(get,range((n+chunk-1)//chunk)))
        with dest.open("wb") as out:
            for item in files: out.write(item.read_bytes())
    with dest.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=sha: raise RuntimeError("VLC official distribution SHA-256 mismatch")
    with zipfile.ZipFile(dest) as z:
        for name in z.namelist():
            if name.endswith((".dll","plugins.dat","COPYING.txt")):z.extract(name,tools)
    assert (root/"libvlc.dll").exists()
    print("LibVLC 3.0.24 Win64 ready")
if __name__=="__main__":prepare()
