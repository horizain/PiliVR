"""Bundle the local design demo with the original project thumbnails."""
from pathlib import Path
from base64 import b64encode
root = Path(__file__).resolve().parent
def read(name):
    return (root / name).read_text(encoding="utf-8-sig")
def image(name):
    return "data:image/png;base64," + b64encode((root / name).read_bytes()).decode("ascii")
base = "../../../player/checks/v050/guest/"
names = ["home", "featured", "popular", "results", "demo"]
css = read("style.css")
for path in ["../../../player/assets/dusk-lake.png", base + "featured.png"]:
    css = css.replace(path, image(path))
js = read("app.js")
import json
sources = {name: image(("../../../player/build/demo-thumbnail.png" if name == "demo" else base + name + ".png")) for name in names}
ref = base + "'+file+'.png"
assert ref in js
decode = """for (const name of Object.keys(sources)) {
 const bytes=Uint8Array.from(atob(sources[name].split(',')[1]),c=>c.charCodeAt(0))
 sources[name]=URL.createObjectURL(new Blob([bytes],{type:'image/png'}))
}
"""
js = "const sources=" + json.dumps(sources) + ";\n" + decode + js.replace(ref, "'+sources[file]+'")
html = read("index.html").replace('<link rel="stylesheet" href="style.css">', "<style>"+css+"</style>")
html = html.replace('<script src="app.js"></script>', "<script>"+js+"</script>")
(root / "PiliVR-B.html").write_text(html, encoding="utf-8")


