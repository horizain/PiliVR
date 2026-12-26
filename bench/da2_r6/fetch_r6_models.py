pins={"DA3-SMALL":"e08cab65ca0ec38e7826075418411ab90cab4da3","da3":"3d835ec1a5802d64a8b8b15f817a1ab54809bfe4","vda":"4f5ae23172ba60fd7bc11ef671cca678842c7072","DA3-BASE":"f4a6c9b3c95e41c82048423d3493a81ec3fa810e","Video-Depth-Anything-Small":"256875362cff76724b920335dfb4b29dd611f66e","Depth-Anything-V2-Small-hf":"5426e4f0f36572d16453bbda7a8389317b1bef99"}
import sys,os,subprocess,json,requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def run(*cmd):
    subprocess.run(cmd,check=True)
def repo(url,name):
    if not Path(name).exists():
        run("git","clone","--quiet","--depth=1",url,name)
    if subprocess.check_output(['git','-C',name,'rev-parse','HEAD'],text=True).strip()!=pins[name]:
        run('git','-C',name,'fetch','--depth=1','origin',pins[name])
        run('git','-C',name,'checkout','--detach',pins[name])
    return subprocess.check_output(['git','-C',name,'rev-parse','HEAD'],text=True).strip()
def weights(name):
    model="depth-anything/"+name
    resp=requests.get("https://huggingface.co/api/models/"+model+("/revision/"+pins[name] if name in pins else ""),timeout=25)
    resp.raise_for_status()
    info=resp.json()
    files=[x["rfilename"] for x in info["siblings"] if x["rfilename"].endswith((".json",".safetensors",".pth"))]
    print(model,info["sha"],files,flush=True)
    Path(name).mkdir(exist_ok=True)
    for file in files:
        dest=Path(name)/file
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():continue
        with requests.get('https://huggingface.co/'+model+'/resolve/'+info['sha']+'/'+file,stream=True,timeout=100) as r:
            r.raise_for_status()
            with open(str(dest)+'.tmp','wb') as f:
                for c in r.iter_content(1024*1024):f.write(c)
            os.replace(str(dest)+'.tmp',dest)
    return info['sha']
with ThreadPoolExecutor(6) as tp:
    jobs={'da3':tp.submit(repo,'https://github.com/ByteDance-Seed/Depth-Anything-3.git','da3'),
          'vda':tp.submit(repo,'https://github.com/DepthAnything/Video-Depth-Anything.git','vda')}
    for model in ['DA3-BASE','Video-Depth-Anything-Small','Depth-Anything-V2-Small-hf']:
        jobs[model]=tp.submit(weights,model)
    jobs['deps']=tp.submit(run,sys.executable,'-m','pip','install','-q','omegaconf','evo','e3nn','plyfile','pillow_heif','trimesh','pycolmap','easydict','addict','jaxtyping','beartype')
    rev={}
    for k,v in jobs.items():
        try:rev[k]=v.result();print('ok',k,rev[k])
        except Exception as ex:print('FAILED',k,type(ex).__name__,str(ex).split('?')[0][:140])
    Path('versions.json').write_text(json.dumps(rev,indent=2))
assert len(rev)==len(jobs)
print('done')


