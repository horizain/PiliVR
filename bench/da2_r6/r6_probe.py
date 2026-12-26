"""Generate a ten-frame PyTorch reference for one R6 checkpoint, including pre_qat."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


@torch.no_grad()
def restore_checkpoint(root, bb, head):
    root = Path(root)
    weights = load_file(str(root / 'backbone.safetensors'))
    expected = set(bb.trainable_weight_dict())
    if set(weights) != expected:
        raise ValueError(f"{root}: incompatible backbone keys: {sorted(expected ^ set(weights))[:5]}")
    bb.da2.load_state_dict({k: v for k, v in weights.items() if not k.startswith('r6.')}, strict=False)
    for i in bb.k_l2norm_layers:
        bb.q_scales[i].copy_(weights[f'r6.q_scale.{i}'])
    if bb.enable_cross_frame:
        for name in ('mem_compress', 'cross_l9', 'cross_l11'):
            prefix = f'r6.{name}.'
            getattr(bb, name).load_state_dict(
                {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}, strict=False)
    head.load_state_dict(load_file(str(root / 'head.safetensors')), strict=True)


@torch.no_grad()
def save_probe(root, bb, head, frames):
    """Reload this checkpoint so pre-QAT and final probes never share weights or state."""
    restore_checkpoint(root, bb, head)
    bb.set_qat(False, False, False, False)
    head.set_qat(False, False, False)
    bb.eval()
    head.eval()
    device = next(head.parameters()).device
    rgb = frames[:10].copy()
    if rgb.shape != (10, 294, 518, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected ten 518x294 RGB uint8 frames")
    rgb[8] = rgb[7]
    ms = np.array([0, 17, 33, 50, 67, 80, 85, 33, 33, 17], dtype=np.float32)
    h = torch.zeros((1, 16, 21, 37), device=device)
    depths, states = [], []
    for i, dt in enumerate(ms):
        im = torch.from_numpy(rgb[i:i + 1]).to(device).permute(0, 3, 1, 2).float() / 255.0
        st = h * (math.exp(-float(dt) / 180.0) if 0 < dt <= 80 else 0.0)
        f, g, d = bb.forward_frames(im, state_in=st if bb.enable_cross_frame else None)
        z, a = head.encode_obs(f.float(), g.float(), F.avg_pool2d(d[:, None].float(), 14, 14))
        out, h = head.step_one(z, a, d[:, None].float(), st)
        depths.append(out[0, 0].cpu().numpy())
        states.append(h[0].cpu().numpy())
    np.savez(Path(root) / 'probe.npz', rgb=rgb, ms=ms, depth=np.stack(depths), state=np.stack(states))


def save_checkpoint_probes(root, bb, head, frames):
    """Leave the last (best QAT, or pre-QAT only) weights active for held-out evaluation."""
    root = Path(root)
    selected = [d for d in (root / 'pre_qat', root) if (d / 'backbone.safetensors').is_file()]
    if not selected:
        raise FileNotFoundError(f"No R6 checkpoint in {root}")
    for checkpoint in selected:
        save_probe(checkpoint, bb, head, frames)


if __name__ == '__main__':
    from transformers import AutoModelForDepthEstimation
    from r5_model import R5TemporalHead
    from r6_model import DA2BackboneR6

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--base-model', required=True, type=Path, help='Local Depth-Anything-V2-Small-hf')
    parser.add_argument('--frames', required=True, type=Path, help='Dev clip or probe NPZ, only rgb is read')
    args = parser.parse_args()
    cfg = json.loads((args.checkpoint / 'config.json').read_text())
    base = AutoModelForDepthEstimation.from_pretrained(args.base_model, local_files_only=True)
    model = DA2BackboneR6(base, k_l2norm_layers=cfg['k_l2norm_layers'],
                          unfreeze_mode=cfg['unfreeze_mode'], use_per_row_qat=False,
                          enable_cross_frame=cfg['enable_cross_frame'])
    with np.load(args.frames) as clip:
        save_probe(args.checkpoint, model, R5TemporalHead(arch=cfg['arch']), clip['rgb'])
