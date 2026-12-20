from pathlib import Path
import sys,shutil,tempfile,zipfile
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'player'))
import build as b
dest=root/'experiments/edge01'
src=b.ROOT
b.ROOT=dest/'player'
b.BUILD=b.ROOT/'build'
b.BUILD.mkdir(parents=True,exist_ok=True)
b.CACHE=dest/'assets'
b.CACHE.mkdir(exist_ok=True)
for d in ('res','native','java','kotlin','notices','assets'):
    shutil.copytree(src/d,b.ROOT/d,dirs_exist_ok=True)
m=(src/'AndroidManifest.xml').read_text(encoding='utf8')
m=m.replace('package="dev.pilivr.zipplayer"','package="dev.pilivr.edge01"').replace('android:name=".MainActivity"','android:name="dev.pilivr.zipplayer.MainActivity"').replace('android:label="PiliVR 3D"','android:label="PiliVR Edge 01"')
assert 'dev.pilivr.edge01' in m
(b.ROOT/'AndroidManifest.xml').write_text(m,encoding='utf8')
p=b.ROOT/'native/video.h'
s=p.read_text(encoding='utf8')
assert 'changed<=n/48' in s and 'keep=.66f' in s
p.write_text(s.replace('changed<=n/48','changed<=n/6').replace('keep=.66f','keep=.75f'),encoding='utf8')
for w in b.WIDTHS:
    for ext in ['bin','param']:
        shutil.copyfile(dest/f'edge01_1.0_{w}.ncnn.{ext}',b.CACHE/f'zip_{w}.ncnn.{ext}')
shutil.copyfile(src/'build/demo-clock.mp4',b.BUILD/'demo-clock.mp4')
b.APK=dest/'PiliVR-Edge01.apk'
with tempfile.TemporaryDirectory(dir=b.BUILD) as t:b.build(Path(t))
with zipfile.ZipFile(b.APK) as z:
    assert z.read('assets/zip.bin')==(b.CACHE/'zip_384.ncnn.bin').read_bytes()
    assert z.testzip() is None
