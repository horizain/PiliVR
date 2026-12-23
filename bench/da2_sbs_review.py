"""Generate a local, network-free review page alongside da2_sbs.py outputs."""
import argparse
import json
from pathlib import Path

PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PiliVR · 双眼逐帧检查</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1500px;padding:3vw;background:#10161e;color:#ecf2f8;font:16px/1.6 system-ui,sans-serif}
h1{font-size:clamp(24px,3vw,40px);letter-spacing:.03em;line-height:1.25;margin:8px 0 20px}
small,output{color:#75e3c8;font-weight:600}p{color:#afbfce;margin:8px 0 16px}button,select{font:inherit;padding:6px 14px;border:1px solid #455361;border-radius:7px;background:#1c2531;color:#e0ebf5;cursor:pointer}
button[aria-pressed=true],button:hover{background:#86e6ce;color:#081921}button:disabled{opacity:.45}
nav,.control{display:flex;flex-wrap:wrap;gap:9px;align-items:center;margin:14px 0}
video,img{background:#080b10;width:100%;display:block;border-radius:6px}video{aspect-ratio:32/9}input{width:100%;accent-color:#75e3c8}
.labels{display:grid;grid-auto-flow:column;grid-auto-columns:1fr;text-align:center;color:#adbdce;font-size:14px;padding:6px 0}
hr{border:0;border-top:1px solid #354253;margin:28px 0}a{color:#88dfd4}
</style>
<small>PiliVR　/　DA2 SMALL　 /　E4 W8A16</small>
<h1>双眼逐帧检查</h1>
<nav id="tabs"></nav>
<div class="labels"><span>左眼</span><span>右眼</span></div>
<video id="film" muted loop playsinline preload="auto"></video>
<div class="control">
<button id="play">播放</button><button id="prev">前一帧</button><button id="next">后一帧</button>
<select aria-label="播放速度" id="rate"><option value=".25">0.25 倍速</option><option value=".5">0.5 倍速</option><option value="1">原速</option></select>
<output id="status"></output><a id="raw">打开 MP4</a>
</div>
<input type="range" id="pos" min="0" max="1" value="0" step="1" aria-label="帧位置">
<p id="info"></p>
<section id="audit">
<div class="control"><button id="fill">补洞密集区</button><button id="edge">最小映射步长</button><button id="peak">跳到反转最多的一帧</button></div>
<div class="labels"><span>原图</span><span>左眼</span><span>右眼</span><span id="metric">水平变形</span></div>
<img id="crop" alt="当前帧局部对照">
<p>热图显示两眼中较高的局部数值。采样反转表示相邻可见像素的横向映射顺序反转，不能直接推断可见重影。中央区域排除左右各 5%。</p>
</section>
<p id="err"></p>
<footer id="foot"></footer>
<script>
const sources=__CLIPS__;
const $=id=>document.getElementById(id), v=$("film");
let clip,idx=0,edge=false;
function show(k){
 idx=Math.min(clip.frames.length-1,Math.max(0,k));$("pos").value=idx;
 const r=clip.frames[idx];
 $("status").textContent=(idx+1)+" / "+clip.frames.length+"　源帧 "+r.index+"　"+clip.fps+" fps";
 $("audit").hidden=!clip.audit;
 if(clip.audit){
   const strain="peak_strain" in r;
   $("metric").textContent=strain?"水平变形":"补洞权重";
   $("fill").textContent=strain?"变形密集区":"补洞密集区";
   $("info").textContent="采样反转 "+r.fold_pairs+" 对　中央区域 "+r.inner_fold_pairs+" 对　最小步长 "+r.min_dx.toFixed(3)+" px　最大步长 "+r.max_dx.toFixed(3)+" px";
   $("crop").src=encodeURIComponent(clip.name)+".crops/"+String(idx).padStart(5,"0")+(edge?".edge.png":".png");
 }else{
   $("info").textContent=r.soft?"独立字幕层已显示":r.box&&r.box[2]?"硬字幕区域已保护　左右眼区域平均差 "+r.patch_lr_mae.toFixed(4):"当前帧没有额外的字幕合成层";
 }
 $("fill").setAttribute("aria-pressed",String(!edge));$("edge").setAttribute("aria-pressed",String(edge));
}
function seek(k){v.pause();show(k);v.currentTime=(idx+.25)/clip.fps}
function load(c){
 v.pause();clip=c;$("err").textContent="";v.src=encodeURIComponent(c.name)+".mp4";$("raw").href=v.src;
 $("pos").max=c.frames.length-1;show(0);
 [...$("tabs").children].forEach((b,i)=>b.setAttribute("aria-pressed",String(sources[i]===c)));
}
sources.forEach(c=>{const b=document.createElement("button");b.textContent=c.title;b.onclick=()=>load(c);$("tabs").appendChild(b)});
$("play").onclick=()=>v.paused?v.play():v.pause();$("prev").onclick=()=>seek(idx-1);$("next").onclick=()=>seek(idx+1);
$("pos").oninput=e=>seek(+e.target.value);$("rate").onchange=v.onloadedmetadata=()=>v.playbackRate=+$("rate").value;
$("fill").onclick=()=>{edge=false;show(idx)};$("edge").onclick=()=>{edge=true;show(idx)};
$("peak").onclick=()=>{edge=true;seek(clip.frames.reduce((a,r,k)=>r.fold_pairs>clip.frames[a].fold_pairs?k:a,0))};
v.onplay=()=>$("play").textContent="暂停";v.onpause=()=>$("play").textContent="播放";
v.onerror=()=>$("err").textContent="浏览器无法解码此视频，请用本地播放器打开 MP4。";
function tick(){if(!v.paused&&clip){let k=Math.floor(v.currentTime*clip.fps);if(k!==idx)show(k)}requestAnimationFrame(tick)}
load(sources[0]);tick();
</script></html>"""


def create(paths):
    folder = paths[0].parent
    clips = []
    for path in paths:
        if path.parent != folder or path.suffix != ".mp4" or not path.is_file():
            raise ValueError("Choose MP4s from one directory")
        info = json.loads(path.with_suffix(".json").read_text())
        frames = info["frames"]
        audit = "fold_pairs" in frames[0]
        if audit:
            for i in range(len(frames)):
                for suffix in [".png",".edge.png"]:
                    if not (path.with_suffix(".crops")/f"{i:05}{suffix}").is_file():
                        raise ValueError(f"Missing audit crop for {path}, frame {i}")
        titles = {"walk":"行人 · 518","road":"车流 · 448","clean":"无字幕基准",
                  "burned":"硬字幕原样","protected":"硬字幕保护","screen":"独立软字幕"}
        clips.append(dict(name=path.stem,title=titles.get(path.stem,path.stem),
                          fps=info["fps"],frames=frames,audit=audit))
    html = PAGE.replace("__CLIPS__",json.dumps(clips,ensure_ascii=False).replace("<",r"\u003c"))
    if (folder/"subtitle-compare.png").is_file():
        html = html.replace('<footer id="foot"></footer>',
            '<hr><h2>字幕对照</h2><img src="subtitle-compare.png" alt="字幕区域原始像素对照">')
    (folder/"review.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos",nargs="+",type=Path)
    create(parser.parse_args().videos)
