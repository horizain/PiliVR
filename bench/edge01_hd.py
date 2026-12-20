from edge01 import *
import hd_quality as hd
@torch.no_grad()
def check():
    rows=[]
    for tag,state in [('base',base),('edge',tuned),('temporal',load(out/'temporal.pth'))]:
        net.load_state_dict(state)
        for w,h in [(320,192),(384,224),(512,288)]:
            values=[]
            for n in hd.SCENES:
                x=cv2.resize(hd.frame(n),(w,h),interpolation=cv2.INTER_AREA)
                y=net(torch.tensor(x).permute(2,0,1)[None].float()/255)[0,0].numpy()
                d=cv2.resize(q.normalized(y),(1920,1080))
                gt=hd.disparity(n);ok=np.isfinite(gt)
                lo,hi=np.percentile(gt[ok],[1,99]);gt=np.clip((gt-lo)/(hi-lo),0,1)
                kern=np.ones((9,9),'uint8')
                spread=cv2.dilate(np.where(ok,gt,-1.),kern)-cv2.erode(np.where(ok,gt,2.),kern)
                e=ok&(spread>=.15)
                err=np.abs(gt-d)*14.4
                values.append([float(err[e].mean()),float(np.percentile(err[e],95)),float(err[ok].mean())])
            print(tag,w,np.mean(values,axis=0),flush=True)
            rows.append(dict(tag=tag,width=w,values=values))
    (out/'hd.json').write_text(json.dumps(rows,indent=2))
check()
