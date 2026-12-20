import torch, requests, zipfile, io, sys, cv2, numpy as np, time, json
from pathlib import Path
rev='91f3fd21e131641f51e8d35736d1958350180e3a'
root=Path('/tmp/ZipDepth-'+rev)
if not root.exists():
 r=requests.get('https://codeload.github.com/fabiotosi92/ZipDepth/zip/'+rev); r.raise_for_status(); zipfile.ZipFile(io.BytesIO(r.content)).extractall('/tmp')
sys.path.insert(0,str(root))
from zipdepth.model.architecture import create_model
from zipdepth.utils.model_utils import strip_state_dict_prefixes
ck=torch.load(root/'checkpoints/zipdepth_base_npu.pth',map_location='cpu',weights_only=True)
base=create_model(variant='base',global_mode='balanced',upsample_unfold=False).cuda().eval()
base.load_state_dict(strip_state_dict_prefixes(ck.get('model_state_dict',ck)),strict=False)
fin=create_model(variant='base',global_mode='balanced',upsample_unfold=False).cuda().eval()
fin.load_state_dict(torch.load('/tmp/dance-v3.pth',map_location='cpu',weights_only=True),strict=False)
if not Path('/tmp/dance.mp4').exists():
 u='https://huggingface.co/datasets/emirkisa/DAVIS-2017-480p-mp4/resolve/872ccd3c5d4d9c98016798e7af0342b33ec6ab4d/dance-twirl_raw_24fps.mp4'; open('/tmp/dance.mp4','wb').write(requests.get(u).content)
cap=cv2.VideoCapture('/tmp/dance.mp4'); frames=[]
while len(frames)<48:
 ok,a=cap.read()
 if not ok: break
 frames.append(cv2.resize(a[:,:,::-1],(384,224)))
x=torch.tensor(np.stack(frames),device='cuda').permute(0,3,1,2).float()/255
with torch.no_grad():
 for _ in range(3): base(x[:1]); fin(x[:1])
 t=time.perf_counter(); pb=base(x); tb=time.perf_counter()-t
 t=time.perf_counter(); pf=fin(x); tf=time.perf_counter()-t
 def metrics(p):
  temporal=torch.diff(p,dim=0).abs().mean().item()
  gx=torch.diff(p,dim=-1).abs().mean().item(); gy=torch.diff(p,dim=-2).abs().mean().item()
  return {'mean':p.mean().item(),'std':p.std().item(),'temporal_absdiff':temporal,'grad_x':gx,'grad_y':gy}
 out={'gpu':torch.cuda.get_device_name(0),'frames':len(frames),'base':metrics(pb),'finetuned':metrics(pf),'mean_abs_delta':(pf-pb).abs().mean().item(),'base_ms_per_frame':tb*1000/len(frames),'finetuned_ms_per_frame':tf*1000/len(frames)}
print('VALIDATION_JSON '+json.dumps(out,sort_keys=True),flush=True)
