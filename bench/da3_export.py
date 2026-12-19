"""Lower a *single* view of the local DA3 graph to ops pnnx can import."""
import sys
import subprocess
import numpy as np
import onnx as ox
from onnx import helper as oh, numpy_helper as nh
import onnxruntime as ort
import onnxsim
from export_models import POC, CACHE, PNNX, dims

def lower(name):
    w,h = dims(name)
    assert w%14==h%14==0
    tokens=1+(w//14)*(h//14)
    original=POC/"da3/model.onnx"
    src=ox.load(original)
    del src.graph.output[1:]
    src, ok=onnxsim.simplify(src,overwrite_input_shapes={"pixel_values":[1,1,3,h,w]},check_n=0)
    assert ok
    graph=src.graph
    del graph.input[0].type.tensor_type.shape.dim[0]
    del graph.output[0].type.tensor_type.shape.dim[0]
    ins={i.name:nh.to_array(i) for i in graph.initializer}
    new=[]
    def const(label, values):
        graph.initializer.append(nh.from_array(np.asarray(values,dtype=np.int64),label))
        return label
    def node(op,inputs,output,**attrs):
        new.append(oh.make_node(op,inputs,[output],name=output+"-op",**attrs))
    shape=const("attnshape",[1,tokens,6,64])
    qkv=const("widths",[384,384,384])
    original_nodes=list(graph.node)
    index=0
    changes=0
    while index<len(original_nodes):
        n=original_nodes[index]
        if n.name.endswith("/attn/Reshape") and n.op_type=="Reshape":
            # Split Q,K,V before their per-head reshape. No 5-D physical tensor needed.
            assert list(ins[n.input[1]]) == [1,tokens,3,6,64]
            parts=[n.name+str(j)+"_split" for j in range(3)]
            new.append(oh.make_node("Split",[n.input[0],qkv],parts,axis=2,name=n.name+"-split"))
            trans=original_nodes[index+1]
            assert trans.op_type=="Transpose" and list(trans.attribute[0].ints)==[2,0,3,1,4]
            for g in original_nodes[index+2:index+5]:
                assert g.op_type=="Gather" and g.input[0]==trans.output[0]
                part=parts[int(ins[g.input[1]].item())]
                node("Reshape",[part,shape],part+"_heads")
                node("Transpose",[part+"_heads"],g.output[0],perm=[0,2,1,3])
            changes+=1
            index+=5
            continue
        if n.op_type=="ScatterND":
            # The singleton camera token replaces position 0 of the single view.
            assert np.array_equal(ins[n.input[1]], np.zeros((1,1,1,3),np.int64))
            node("Slice",[n.input[0],const("start1",[1]),const("end1",[tokens]),const("axis1",[2])],"patches")
            node("Concat",[n.input[2],"patches"],n.output[0],axis=2)
        elif n.output[0]=="predicted_depth":
            node("Identity",[n.input[0]],n.output[0])
        else:
            new.append(n)
        index+=1
    assert changes==12
    del graph.node[:]
    graph.node.extend(new)
    del graph.value_info[:]
    used={v for n in new for v in n.input}
    keep=[v for v in graph.initializer if v.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    ox.checker.check_model(src)
    dst=CACHE/(name+".onnx")
    ox.save(src,dst)
    x=np.random.default_rng(1024).normal(size=(1,3,h,w)).astype("float32")
    def run(file,x):
        return ort.InferenceSession(str(file), providers=["CPUExecutionProvider"]).run(
            ["predicted_depth"],{"pixel_values":x})[0].squeeze()
    a,b=run(original,x[None]),run(dst,x)
    print("ONNX max abs difference",np.abs(a-b).max(),flush=True)
    np.testing.assert_allclose(a,b,rtol=0.0002,atol=0.0001)
    with (CACHE/(name+"_pnnx.log")).open("wb") as log:
        subprocess.run([PNNX,dst.name,f"inputshape=[1,3,{h},{w}]","fp16=1"],cwd=CACHE,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    types=set(line.split()[0] for line in (CACHE/(name+".ncnn.param")).read_text().splitlines()[2:])
    print(name, types)
    assert not any("." in t or t=="ScatterND" for t in types)

if __name__=="__main__":
    for key in sys.argv[1:] or ["da3_322"]:
        lower(key)
