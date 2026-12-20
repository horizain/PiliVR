from export_models import ZIP,CACHE,PNNX
import sys,torch,json,cv2,numpy as np,subprocess,os
from pathlib import Path
import quality as q
sys.path.insert(0,str(ZIP))
from zipdepth.model.architecture import create_model
from zipdepth.utils.model_utils import strip_state_dict_prefixes
out=Path(__file__).parent.resolve()/'experiments/edge01'
torch.set_num_threads(4)
net=create_model(variant="base",global_mode="balanced",upsample_unfold=False).eval()
def load(p):
    ck=torch.load(p,weights_only=True,map_location='cpu')
    return strip_state_dict_prefixes(ck.get('model_state_dict',ck))
base=load(ZIP/'checkpoints/zipdepth_base_npu.pth')
tuned=load(out/'pilivr-60.pth')
def weights(alpha):
    return {k:torch.lerp(v,tuned[k],alpha) if v.is_floating_point() else v for k,v in base.items()}
@torch.no_grad()
def evaluate(prefix='edge01',alphas=(0.,1.,.5)):
    refs=q.references();flow=q.motion(*refs[:3]);n=len(refs[0])
    rgb=np.memmap(CACHE/'tum.rgb',dtype='uint8',mode='r',shape=(n,360,640,3))
    rows=[]
    for a in alphas:
        net.load_state_dict(weights(a))
        key=f'{prefix}_{a}'
        with open(CACHE/(key+'.f32'),'wb') as f:
            for i in range(0,n,4):
                x=np.stack([cv2.resize(im,(384,224),interpolation=cv2.INTER_AREA) for im in rgb[i:i+4]])
                net(torch.from_numpy(x).permute(0,3,1,2).float()/255).numpy().tofile(f)
        rows.append(q.evaluate(dict(key=key,model='zip',frames=n,h=224,w=384),refs,flow))
        (out/(prefix+'_tum.json')).write_text(json.dumps(rows,indent=2))
def export(a):
    name=f'edge01_{a}';p=out/(name+'.pth');torch.save(weights(a),p)
    for w,h in [(384,224),(512,288),(320,192)]:
        stem=f'{name}_{w}'
        with open(out/(stem+'.log'),'w') as log:
            def call(args):
                subprocess.run(args,cwd=out,env=dict(os.environ,PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='3'),stdout=log,stderr=subprocess.STDOUT,check=True)
            call([sys.executable,ZIP/'scripts/export.py','--ckpt',p,'--npu','--format','torchscript','--height',str(h),'--width',str(w),'--output',stem+'.pt'])
            call([PNNX,stem+'.pt',f'inputshape=[1,3,{h},{w}]','fp16=1'])
        assert 'out0' in (out/(stem+'.ncnn.param')).read_text()
        print(stem,'ok')
if __name__=='__main__':
    if len(sys.argv)>1:export(float(sys.argv[1]))
    else:evaluate()

