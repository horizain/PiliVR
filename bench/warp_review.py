from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
root=Path(__file__).parent/'results'
out=Image.new('RGB',(1200,741))
draw=ImageDraw.Draw(out)
for i,title in enumerate(['Source','ZipDepth 384','Horizontal scale change']):
    draw.text((i*400+10,9),title)
for i,name in enumerate(['pedestrian_area','sunflower','rush_hour']):
    base=str(root/'frames'/name)
    src=Image.open(base+'-source.png')
    dep=Image.open(base+'-384-depth.png').convert('L')
    y=32+i*236
    out.paste(src.resize((400,225)),(0,y))
    out.paste(dep.resize((400,225)),(400,y))
    z=np.asarray(dep,dtype=float)/255-.5
    d=.5+z*(1.22-.88*z*z)
    u=(np.arange(1920)+.5)/1920
    t=np.clip(np.minimum(u,1-u)/.024,0,1)
    for s in [.005,.010,.014]:
        lim=.54/(s*d.shape[1])
        def envelope(a):
            a=a.copy()
            for view in [a,a[:,::-1]]:
                for j in range(1,a.shape[1]):
                    view[:,j]=np.maximum(view[:,j],view[:,j-1]-lim)
            return a
        a=(envelope(d)-envelope(-d))/2
        disp=2*1920*s*t*t*(3-2*t)*(np.asarray(Image.fromarray(a.astype('f')).resize(src.size,Image.Resampling.BILINEAR))-.5)
        g=np.abs(np.gradient(disp,axis=1))/2
        print(name,s,'p05/p95 px',np.percentile(disp,[5,95]).round(2),'|slope|>0.2 %',round(100*np.mean(g>.2),2))
        if s==.010:
            heat=Image.fromarray(np.uint8(np.minimum(g/.5,1)*255))
            out.paste(heat.resize((400,225)),(800,y))
out.save(root/'warp-review.png')

# Re-evaluate cached, normalized device depth at 1080p, neutral calibration.
import cv2
for name in ['pedestrian_area','sunflower','rush_hour']:
    frames=np.memmap(root.parent/'.cache'/f'zip_384_{name}_hd.f32',np.float32,'r',shape=(100,224,384))
    np.testing.assert_allclose(frames[-1],np.asarray(Image.open(root/'frames'/f'{name}-384-depth.png'))/255,atol=.002)
    for s in [.005,.010,.014]:
        lim=.54/(s*384)
        stats=[]
        for batch in np.split(frames,10):
            z=batch.reshape(-1,384)-.5
            d=.5+z*(1.22-.88*z*z)
            a=(envelope(d)-envelope(-d))/2
            for depth in a.reshape(-1,224,384):
                shift=cv2.resize(depth,(1920,1080))-.5
                shift*=1920*s*t*t*(3-2*t)
                risk=np.abs(np.diff(shift,axis=1))>.2
                stats.append([risk.mean(),risk[:,46:-46].mean()])
        print(name,s,'all / interior %',np.round(np.mean(stats,axis=0)*100,3))
