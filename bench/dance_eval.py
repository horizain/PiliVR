from edge01 import *
import edge01
dest=out.parent/'dance01'
dest.mkdir(exist_ok=True)
@torch.no_grad()
def bench(states):
    refs=q.references();flow=q.motion(*refs[:3]);n=len(refs[0])
    rgb=np.memmap(CACHE/'tum.rgb',dtype='uint8',mode='r',shape=(n,360,640,3))
    rows=[]
    for w,h in [(320,192),(384,224),(512,288)]:
        for name,state in states.items():
            net.load_state_dict(state)
            key=f'dance_eval_{name}_{w}'
            with open(CACHE/(key+'.f32'),'wb') as f:
                for i in range(0,n,4):
                    x=np.stack([cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA) for im in rgb[i:i+4]])
                    net(torch.from_numpy(x).permute(0,3,1,2).float()/255).numpy().tofile(f)
            rows.append(q.evaluate(dict(key=key,model='zip',frames=n,h=h,w=w),refs,flow))
            (dest/(name+'_tum.json')).write_text(json.dumps([r for r in rows if name in r['key']],indent=2))
if __name__=='__main__':
    if len(sys.argv)==1:bench({'original':base,'edge':tuned})
    else:
        state=load(dest/sys.argv[1]);edge01.tuned=state;edge01.out=dest
        edge01.export(1.)
        bench({'dance':state})
