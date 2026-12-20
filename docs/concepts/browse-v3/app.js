let entries=[
['剑网3 × 道诡异仙 × 火旺','剑网3','91.0','03:51'],
['拯救尤里乌斯打戏！','唔诶','21.8','02:06'],
['【音尝投稿】何にもできない！！','花生p_official','34.3','02:27'],
['真的，白银之城，我和解了','果蝇轰','78.0','08:29'],
['要我来当侦探吗？','中国BOY超级大猩猩','81.5','11:35'],
['【独家】凡人修仙传之慕兰之战','哔哩哔哩国创','404.3','20:19'],
['《叙世沙》首曝概念PV｜沙中世界','叙世沙','238.4','13:59'],
['终于从中国走到欧洲了！拉在路上','拉宏桑','59.8','16:36'],
['“雨爱，但是冻雨”','十五的月亮廿九圆','451.0','01:33']]
entries[9]=['大太平洋 · 四集纪录片','Fitou','190.3','3:19:59'];entries[10]=['海洋：我们的蓝色星球','马一赛二','0.1','41:53'];entries[13]=['深海大世界','粉红炸弹','96.6','4:33:01']

entries[11]=['儿童科普纪录片 · 海洋探秘篇','小精灵成长学伴','44.5','1:44:54']
entries[12]=['BBC 纪录片《海洋》','sky电影厅','','1:16:05']
entries[14]=['海洋篇 · 儿童科普纪录片','幼稚园二队长','','2:17:35']
entries[15]=['完美的时间线','爱维Q','151.3','02:16']
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)]
const paths={
brand:'M3 5Q3 1 7 3L21 11Q23 12 21 14L7 22Q3 24 3 20Z',
play:'M5 4L20 12 5 20Z',search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6',
split:'M4 4H20Q22 4 22 6V18Q22 20 20 20H4Q2 20 2 18V6Q2 4 4 4 M9 4V20',
photo:'M5 3H19Q22 3 22 6V18Q22 21 19 21H5Q2 21 2 18V6Q2 3 5 3 M3 17L9 11 14 16 17 13 22 18 M17 8a1.4 1.4 0 1 1-2.8 0 1.4 1.4 0 1 1 2.8 0',
refresh:'M20 10A8 8 0 1 0 19 16 M20 4v6h-6',back:'M15 5l-7 7 7 7',next:'M9 5l7 7-7 7',
save:'M5 21V5Q5 3 7 3H17Q19 3 19 5V21L12 16Z',close:'M5 5l14 14M19 5L5 19',
folder:'M2 19V5Q2 3 4 3H9L12 6H20Q22 6 22 8V19Q22 21 20 21H4Q2 21 2 19Z',
expand:'M3 9V3H9 M15 3H21V9 M3 15V21H9 M15 21H21V15',plus:'M4 12H20M12 4V20',minus:'M4 12H20'}
function icon(k){return '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="'+(['play','brand'].includes(k)?'currentColor':'none')+'" d="'+paths[k]+'"/></svg>'}
$$('[data-i]').forEach(b=>b.insertAdjacentHTML('afterbegin',icon(b.dataset.i)))
const order=[0,4,6,8,5,1,7,2,3,10,13,9,12,11,14,15],saved=new Set([6,9])
let current=15,tab=0,shift=0,visible=order.slice(),queue=[],local=[],lastFocus
const text=s=>{const n=document.createElement('span');n.textContent=s;return n.innerHTML}
function art(i,badge=true){
 if(i>15)return '<span class="art"></span>'
 const big=i===15,x=big?51:50+489*(i%3),y=big?146:i<3?551:i<6||i>=9&&i<12?217:535
 const width=big?650:458,height=big?363:i<3?201:210
 const file=big?'demo':i<3?'home':i>8?'results':'popular'
 return '<span class="art" style="--ar:'+width/height+'"><img draggable="false" alt="" src="../../../player/checks/v050/guest/'+file+'.png" style="width:'+153600/width+'%;left:'+(-100*x/width)+'%;top:calc(50% - '+(100*(y+height/2)/width)+'cqw)">'+(badge?'<em>'+entries[i][3]+'</em>':'')+'</span>'
}
function render(){
 const input=$('input[type=search]'),q=input.value.trim().toLowerCase()
 let ids=[order,order.slice().sort((a,b)=>+entries[b][2]-entries[a][2]),[4,7,1,5,10,12],[...saved]][tab]
 visible=ids.slice(shift).concat(ids.slice(0,shift)).filter(i=>entries[i].slice(0,2).join(' ').toLowerCase().includes(q))
 $('#hero').hidden=tab!==0||!input.hidden
 $('#filters h2').textContent=!input.hidden?'搜索结果':['为你推荐','全站热门','关注动态','稍后看'][tab]
 $('#refresh').hidden=tab!==0||!input.hidden
 $('#grid').innerHTML=visible.map(i=>{
 const [title,up,count]=entries[i]
 return '<div class="card"><button class="pick" data-play="'+i+'">'+art(i)+'<span class="title">'+title+'</span><span class="meta">'+up+(count?' · '+(i===10?'1067 播放':count+' 万播放'):'')+'</span></button><button title="全屏看封面" aria-label="查看封面 '+title+'" class="photo" data-image="'+i+'">'+icon('photo')+'</button><button class="save '+(saved.has(i)?'saved':'')+'" data-save="'+i+'" title="稍后看" aria-label="稍后看" aria-pressed="'+saved.has(i)+'">'+icon('save')+'</button></div>'
 }).join('')||'<p>暂无内容</p>'
}
$('#grid').onclick=e=>{
 const b=e.target.closest('button');if(!b)return
 if(b.dataset.play)watch(+b.dataset.play)
 if(b.dataset.image)picture(+b.dataset.image)
 if(b.dataset.save){let i=+b.dataset.save;saved.has(i)?saved.delete(i):saved.add(i);if(tab===3)render();else{b.classList.toggle('saved',saved.has(i));b.setAttribute('aria-pressed',saved.has(i))}}
}
const input=$('input[type=search]')
$$('nav button').slice(0,4).forEach((b,j)=>b.onclick=()=>{
 tab=j;shift=0;input.hidden=true;input.value=''
 $$('nav button').forEach(n=>n.classList.toggle('on',n===b));render();$('#scroll').scrollTop=0
})
$('#find').onclick=()=>{input.hidden=!input.hidden;input.value='';render();$('#scroll').scrollTop=0;if(!input.hidden)input.focus()}
input.oninput=render
$('#refresh').onclick=()=>{shift=(shift+8)%order.length;render();$('#scroll').scrollTop=0}
$('#resume').onclick=()=>watch(15)
$('#dual').onclick=()=>watch(current)
$('#cover').onclick=()=>picture(15)
const film=$('video'),theatre=$('#theatre')
function fit(){
 const stage=$('#stage'),s=Math.min(innerWidth/stage.offsetWidth,innerHeight/stage.offsetHeight)
 stage.style.transform='translate('+(innerWidth-s*stage.offsetWidth)/2+'px,'+(innerHeight-s*stage.offsetHeight)/2+'px) scale('+s+')'
}
onresize=fit
function watch(i){
 if(theatre.hidden){lastFocus=document.activeElement;queue=[...new Set([i,...local,...visible,...order])]}
 current=i;document.body.classList.add('cinema');$('main').hidden=true;theatre.hidden=false;fit()
 $('#list').innerHTML=queue.map(j=>'<button class="row '+(i===j?'on':'')+'" data-id="'+j+'">'+art(j,false)+'<span><span class="title">'+text(entries[j][0])+'</span><span class="meta">'+(i===j?(j>15?'正在播放':'画面预览'):text(entries[j][1]))+'</span></span></button>').join('')
 const list=$('#list'),active=$('.row.on'),top=queue.indexOf(i)*116
 if(top<list.scrollTop||top+112>list.scrollTop+list.clientHeight)list.scrollTop=Math.max(top-116,0)
 film.pause();film.hidden=i<=15;$('#still').hidden=i>15
 if(i>15){film.src=entries[i][4];film.play().catch(()=>{})}
 else $('#still').innerHTML=art(i,false)
}
$('#list').onclick=e=>{const b=e.target.closest('button');if(b)watch(+b.dataset.id)}
function home(){film.pause();document.body.classList.remove('cinema');theatre.hidden=true;theatre.classList.remove('focus');$('main').hidden=false;fit();lastFocus?.focus({preventScroll:true})}
$('#return').onclick=$('#back').onclick=home
$('#toggleList').onclick=$('#hideList').onclick=()=>{theatre.classList.toggle('single');$('aside').hidden=theatre.classList.contains('single')}
function edge(soft){theatre.classList.toggle('soft',soft);$('#rim').classList.toggle('on',!soft);$('#fade').classList.toggle('on',soft)}
$('#rim').onclick=()=>edge(false);$('#fade').onclick=()=>edge(true)
$('#full').onclick=()=>theatre.classList.add('focus')
$('.screen').onclick=()=>theatre.classList.remove('focus')
$('#open').onclick=$('#local').onclick=()=>$('#files').click()
$('#files').onchange=e=>{
 const ids=Array.from(e.target.files,f=>entries.push([f.name,'本地视频','','',URL.createObjectURL(f)])-1)
 if(!ids.length)return
 local=ids.concat(local);queue=ids.concat(queue);watch(ids[0]);e.target.value=''
}
const light=$('#light'),zoom=$('#zoom')
let imgId,scale=1,dx=0,dy=0,drag
function transform(v){
 scale=Math.max(1,Math.min(4,v))
 const art=zoom.firstElementChild,bx=Math.max(0,(art.offsetWidth*scale-innerWidth)/2),by=Math.max(0,(art.offsetHeight*scale-innerHeight)/2)
 dx=Math.min(bx,Math.max(-bx,dx));dy=Math.min(by,Math.max(-by,dy))
 art.style.transform='translate('+dx+'px,'+dy+'px) scale('+scale+')';$('#reset').textContent=Math.round(scale*100)+'%'
}
function picture(i){imgId=i;zoom.innerHTML=art(i,false);$('#tools span').textContent=entries[i][0];if(!light.open)light.showModal();transform(1)}
function step(n){const ids=visible.includes(imgId)?visible:order;picture(ids[(ids.indexOf(imgId)+n+ids.length)%ids.length])}
$('#prev').onclick=()=>step(-1);$('#next').onclick=()=>step(1)
$('#minus').onclick=()=>transform(scale-.25);$('#plus').onclick=()=>transform(scale+.25);$('#reset').onclick=()=>transform(1)
$('#exit').onclick=()=>light.close()
$('#fullscreen').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()
light.onclose=()=>{if(document.fullscreenElement)document.exitFullscreen()}
zoom.onwheel=e=>{e.preventDefault();transform(scale-Math.sign(e.deltaY)*.15)}
zoom.onpointerdown=e=>{drag=[e.clientX-dx,e.clientY-dy];zoom.setPointerCapture(e.pointerId)}
zoom.onpointermove=e=>{if(drag){dx=e.clientX-drag[0];dy=e.clientY-drag[1];transform(scale)}}
zoom.onlostpointercapture=()=>drag=null
onkeydown=e=>{
 if(light.open){if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1);return}
 if(e.key==='Escape'&&!theatre.hidden){if(theatre.classList.contains('focus'))theatre.classList.remove('focus');else home()}
}
render();fit()

// Native wheel/touch scrolling remains on the browser compositor. Mouse drag
// stands in for a held controller trigger in this desktop prototype.
for(const el of [$('#scroll'),$('#list')]){
 let motion=0,hold=null,block=false
 const stop=()=>{cancelAnimationFrame(motion);motion=0}
 el.addEventListener('wheel',stop,{passive:true})
 el.addEventListener('pointerdown',e=>{
  stop();block=false
  if(e.pointerType!=='mouse'||e.button!==0||e.target.closest('input')||e.clientX>=el.getBoundingClientRect().right-12)return
  hold={id:e.pointerId,start:e.clientY,last:e.clientY,time:performance.now(),v:0,ratio:el.offsetHeight/el.getBoundingClientRect().height}
 })
 window.addEventListener('pointermove',e=>{
  if(!hold||hold.id!==e.pointerId)return
  if(!block&&Math.abs(e.clientY-hold.start)<6)return
  if(!block){block=true;el.setPointerCapture(e.pointerId);el.classList.add('dragging')}
  let now=performance.now(),delta=(hold.last-e.clientY)*hold.ratio
  el.scrollTop+=delta
  hold.v=hold.v*.48+.52*delta/Math.max(now-hold.time,8)
  hold.last=e.clientY;hold.time=now
 })
 window.addEventListener('pointerup',e=>{
  if(!hold||hold.id!==e.pointerId)return
  let t=performance.now(),v=Math.max(-2.8,Math.min(2.8,hold.v))
  if(block&&t-hold.time<85&&!matchMedia('(prefers-reduced-motion: reduce)').matches){
   function tick(now){
    const dt=Math.max(0,Math.min(36,now-t));t=now
    v*=Math.exp(-dt/180);el.scrollTop+=v*dt
    if(Math.abs(v)>.045&&el.scrollTop>0&&el.scrollTop+el.clientHeight<el.scrollHeight)motion=requestAnimationFrame(tick)
   }
   motion=requestAnimationFrame(tick)
  }
  hold=null;el.classList.remove('dragging')
 })
 window.addEventListener('pointercancel',()=>{hold=null;el.classList.remove('dragging')})
 el.addEventListener('click',e=>{if(block&&e.detail){e.stopImmediatePropagation();e.preventDefault();block=false}},true)
}
const savedMode=localStorage.getItem('pilivr-edge')||'rim'
function edge(soft){
 const mode=soft?'soft':'rim'
 theatre.classList.toggle('soft',soft);document.body.classList.toggle('edge-soft',soft)
 localStorage.setItem('pilivr-edge',mode)
 $('#rim').classList.toggle('on',!soft);$('#fade').classList.toggle('on',soft)
}
edge(savedMode==='soft')
function hideDock(){theatre.classList.add('dock-hidden')}
function showDock(){theatre.classList.remove('dock-hidden')}
$('.screen').onclick=e=>{e.stopPropagation();theatre.classList.toggle('dock-hidden')}
$('#theatre').addEventListener('click',e=>{if(e.target===theatre||e.target===$('#viewer'))hideDock()})
const prefs=$('#preferences'), edgeChoice=$('#edgeChoice'), fadeStrength=$('#fadeStrength'), fadeValue=$('#fadeValue')
const savedFade=localStorage.getItem('pilivr-fade-strength')||'0.16'
document.documentElement.style.setProperty('--fade-strength',savedFade);fadeStrength.value=savedFade;fadeValue.textContent=Math.round(+savedFade*100)+'%'
$('#settings').onclick=()=>{edgeChoice.value=localStorage.getItem('pilivr-edge')||'rim';prefs.showModal()}
edgeChoice.onchange=()=>edge(edgeChoice.value==='soft')
fadeStrength.oninput=()=>{document.documentElement.style.setProperty('--fade-strength',fadeStrength.value);fadeValue.textContent=Math.round(+fadeStrength.value*100)+'%';localStorage.setItem('pilivr-fade-strength',fadeStrength.value)}

