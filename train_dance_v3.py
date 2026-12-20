import torch,requests,zipfile,io,sys,cv2,numpy as np
from pathlib import Path
assert torch.cuda.is_available()
print("REMOTE_GPU",torch.cuda.get_device_name(0),flush=True)
# verified ZipDepth source
rev="91f3fd21e131641f51e8d35736d1958350180e3a"
r=requests.get("https://codeload.github.com/fabiotosi92/ZipDepth/zip/"+rev);r.raise_for_status()
zipfile.ZipFile(io.BytesIO(r.content)).extractall("/tmp")
root=Path("/tmp/ZipDepth-"+rev);sys.path.insert(0,str(root))
from zipdepth.model.architecture import create_model
from zipdepth.utils.model_utils import strip_state_dict_prefixes
ck=torch.load(root/"checkpoints/zipdepth_base_npu.pth",map_location="cpu",weights_only=True)
net=create_model(variant="base",global_mode="balanced",upsample_unfold=False).cuda()
net.load_state_dict(strip_state_dict_prefixes(ck.get("model_state_dict",ck)),strict=False)
net.train();net.encoder.requires_grad_(False)
opt=torch.optim.AdamW(net.decoder.parameters(),lr=5e-6)
url="https://huggingface.co/datasets/emirkisa/DAVIS-2017-480p-mp4/resolve/872ccd3c5d4d9c98016798e7af0342b33ec6ab4d/dance-twirl_raw_24fps.mp4"
vid=requests.get(url).content;open("/tmp/dance.mp4","wb").write(vid)
cap=cv2.VideoCapture("/tmp/dance.mp4");frames=[]
while len(frames)<48:
 ok,a=cap.read()
 if not ok:break
 frames.append(cv2.resize(a[:,:,::-1],(384,224)))
x=torch.tensor(np.stack(frames),device="cuda").permute(0,3,1,2).float()/255
with torch.no_grad(): teacher=net(x).detach()
for i in range(40):
 j=torch.randint(0,len(x)-3,(1,)).item();p=net(x[j:j+3])
 loss=(p-teacher[j:j+3]).abs().mean()+0.5*torch.diff(p,dim=0).abs().mean()
 opt.zero_grad();loss.backward();opt.step()
 if (i+1)%10==0: print("STEP",i+1,"LOSS",float(loss),flush=True)
torch.save(net.state_dict(),"/tmp/dance-v3.pth")
print("TRAIN_COMPLETE",Path("/tmp/dance-v3.pth").stat().st_size,flush=True)
