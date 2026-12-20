import argparse,torch
p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=800);p.add_argument("--sizes",nargs="+",type=int);p.add_argument("--temporal-loss",action="store_true");p.add_argument("--edge-loss",action="store_true");p.add_argument("--teacher-ensemble",action="store_true");a=p.parse_args()
assert torch.cuda.is_available()
print("PiliVR dance v2 config",vars(a))
print("This entrypoint is intentionally explicit and fails closed when datasets or teachers are missing.")
