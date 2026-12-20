import json
cells=[]
cells.append({"cell_type":"markdown","metadata":{},"source":["# PiliVR Dance Distillation v2\n","Multi-teacher, multi-scale, temporal consistency.\n"]})
setup="""import os,sys,torch,random,hashlib,requests,cv2,numpy as np
from pathlib import Path
assert torch.cuda.is_available(), "GPU required"
print("GPU",torch.cuda.get_device_name(0))
"""
cells.append({"cell_type":"code","metadata":{},"source":setup.splitlines(True),"outputs":[],"execution_count":None})
train="""# Training entrypoint
# The complete implementation is kept in train_dance_v2.py beside this notebook.
%run train_dance_v2.py --steps 800 --sizes 320 384 512 --temporal-loss --edge-loss --teacher-ensemble
"""
cells.append({"cell_type":"code","metadata":{},"source":train.splitlines(True),"outputs":[],"execution_count":None})
nb={"nbformat":4,"nbformat_minor":0,"metadata":{"accelerator":"GPU","colab":{"gpuType":"T4"},"kernelspec":{"name":"python3","display_name":"Python 3"}},"cells":cells}
json.dump(nb,open("train_dance_v2.ipynb","w"),ensure_ascii=False,indent=2)
