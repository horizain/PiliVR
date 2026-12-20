from edge01 import *
refs=q.references()
flow=q.motion(*refs[:3])
n=len(refs[0])
rgb=np.memmap(CACHE/'tum.rgb',dtype='uint8',mode='r',shape=(n,360,640,3))
green=np.stack([cv2.resize(im,(384,224),interpolation=cv2.INTER_AREA)[:,:,1] for im in rgb]).astype('f')/255
rows=[]
for a,keep,threshold in [(0.,.66,48),(1.,.66,48),(1.,.72,12),(1.,.75,6),(1.,.8,4)]:
    raw=np.memmap(CACHE/f'edge01_{a}.f32',dtype='f',mode='r',shape=(n,224,384))
    key=f'smooth_{a}_{threshold}'
    count=0
    with open(CACHE/(key+'.f32'),'wb') as f:
        for k,r in enumerate(raw):
            y=green[k]
            z=(r-r.min())*(511/(r.max()-r.min()))
            hist=np.bincount(z.astype(int).ravel(),minlength=512)
            lo=np.searchsorted(hist.cumsum(),r.size//100)
            hi=511-np.searchsorted(hist[::-1].cumsum(),r.size//100)
            d=np.clip((z-lo)/max(1,hi-lo),0,1).astype('f')
            if refs[0][k]['index']>0:
                delta=np.abs(y-green[k-1])
                if (delta>.16).sum()<=r.size//threshold:
                    count+=1
                    d+=keep*np.maximum(0,1-8*delta)*np.maximum(0,1-5*np.abs(d-prev))*(prev-d)
            d.tofile(f);prev=d
    result=q.evaluate(dict(key=key,model='zip',frames=n,h=224,w=384),refs,flow)
    rows.append(dict(blended=count,keep=keep,threshold=threshold,result=result))
(out/'smooth.json').write_text(json.dumps(rows,indent=2))
