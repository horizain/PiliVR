from edge01 import *
import torch.nn.functional as F
import edge01
torch.manual_seed(43)
cv2.setNumThreads(2)
net.load_state_dict(tuned)
net.requires_grad_(False)
net.decoder.requires_grad_(True)
opt=torch.optim.AdamW(net.decoder.parameters(),lr=3e-6)
xy=np.stack(np.meshgrid(np.arange(384),np.arange(224)),axis=-1).astype('f')
def pair(a,b):
    x=torch.tensor(np.stack([a,b])[:,:,:,::-1].copy()).permute(0,3,1,2).float()/255
    a,b=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in [a,b]]
    def flow(a,b):return cv2.calcOpticalFlowFarneback(a,b,None,.5,4,17,4,5,1.2,0)
    u=flow(b,a);grid=xy+u
    valid=(np.linalg.norm(u+q.warp(flow(a,b),grid),axis=-1)<.6)&(cv2.absdiff(q.warp(a,grid),b)<10)
    with torch.no_grad():ref=norm(net(x))
    return x,torch.tensor(grid/[191.5,111.5]-1,dtype=torch.float32)[None],torch.tensor(valid),ref
def norm(x):
    lo,hi=torch.quantile(x.flatten(1),torch.tensor([.01,.99]),dim=1).detach()[:,:,None,None,None]
    return ((x-lo)/(hi-lo).clamp_min(1e-6)).clamp(0,1)
pairs=[]
for scene in ['pedestrian_area','rush_hour','sunflower']:
    cap=cv2.VideoCapture(str(CACHE/(scene+'.mp4')))
    for j in range(100):
        ok,im=cap.read();assert ok
        if j%5 in [0,1]:
            im=cv2.resize(im,(384,224),interpolation=cv2.INTER_AREA)
            if j%5==1:pairs.append(pair(prev,im))
            prev=im
    cap.release()
for i in torch.randperm(len(pairs)):
    x,grid,valid,ref=pairs[i]
    opt.zero_grad()
    y=norm(net(x))
    delta=(F.grid_sample(y[:1],grid,align_corners=True)-y[1:])[0,0]
    loss=delta[valid].abs().mean()+.6*(y-ref).abs().mean()+.8*sum((torch.diff(y-ref,dim=d)).abs().mean() for d in [2,3])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.decoder.parameters(),.5,error_if_nonfinite=True)
    opt.step()
torch.save(net.state_dict(),out/'temporal.pth')
print('trained',len(pairs),flush=True)
edge01.tuned=load(out/'temporal.pth')
edge01.evaluate('temporal',(1.,))

