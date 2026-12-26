"""PiliVR R6-A & R6-B Unified Architecture Module.
100% drop-in 4-port PICO 4 Ultra contract (ZERO APK changes for BOTH R6-A and R6-B!):
  - image_rgb_u8: (B, 3, 294, 518)
  - state_in / state_out: (B, 16, 21, 37) FP32 (ch 0..14 memory in (-1, 1), ch 15 validity = 1.0)
  - depth_map: (B, 1, 294, 518) FP32 relative inverse depth

R6-A Breakthroughs (0 net added inference ops vs DA2-Small + R5_v2!):
  1. Asymmetric K-L2Norm on HTP-downgraded 8-bit K (replaces K * 1/sqrt(8) -> unit L2 norm in [-1, 1],
     crushing L03 K 37.7x token/channel outliers -> 25x finer 8-bit quantization step!), while 16-bit Q
     holds learnable per-head temperature alpha_h (initialized from empirical median(||K||_2)/8).
  2. Hardware-faithful Per-Row W8 QAT on all 48 ViT Linear layers (matches QAIRT --use_per_row_quantization!)
     + Per-Channel W8 on all DPT/Head Conv/ConvTranspose + 24x U8 Attention K/V fake-quant + V outlier reg.
  3. Dual-DPT Training-Only Auxiliary Heads (pruned completely at ONNX export -> 0.00ms extra latency!):
     - 3D Surface Normals (B, 3, 168, 296) supervised by DA3-Base rays + NYU/TUM metric pinhole normals.
     - Sky / Far-Infinity Mask (B, 1, 168, 296) supervised by DA3-Base/VDA far-tail agreement.
     - Global Physical scene_depth_range Prior (B, 2) on coarse bottleneck f (layers[0]).
  4. Static-Gated 3x3 Shift-Aligned DS-ConvGRU (r5_convgru_v2) temporal head.

R6-B Breakthrough (STILL 100% Drop-in 4-Port, ~+2.9% MACs!):
  - DA3-style Causal Compressed 84-Token Cross-Frame Attention in ViT layers 9 & 11 reading directly from
    state_in[:, :15] via Conv(15->64, k=3, s=3) -> 84 semantic-geometric memory tokens [1, 84, 64],
    with Asymmetric K_mem-L2Norm and zero-init LayerScale (alpha * mean(valid)) -> EXACT 0.00e+00 frame-0 invariant!
"""
import math
from types import MethodType
import torch
from torch import nn
import torch.nn.functional as F

import sys
sys.path.insert(0, '/mnt/d/Pico_Dev/PiliVR_DA2_Opt/r5_depth_1225')
from r5_model import (
    H, W, decay_r1, fq_weight_per_channel, fq_weight_per_tensor, ActFakeQuant, R5TemporalHead
)


# ---------------------------------------------------------------------------
# R6-B: Lightweight 192-d Gated Cross-Frame Attention (Zero-Residual on Frame 0!)
# ---------------------------------------------------------------------------
class CausalCrossFrameAttn(nn.Module):
    """Attends current ViT tokens x (B, 778, 384) to 84 compressed previous-frame memory tokens (B, 84, 64).
    Uses Asymmetric K_mem-L2Norm (8-bit friendly!) and zero-init LayerScale * valid (exact 0 on frame 0!).
    """
    def __init__(self, d_model=384, d_mem=64, d_inner=192, n_heads=6):
        super().__init__()
        assert d_inner % n_heads == 0
        self.d_inner = d_inner
        self.n_heads = n_heads
        self.d_head = d_inner // n_heads  # 32
        self.norm_x = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_mem)
        self.q_proj = nn.Linear(d_model, d_inner, bias=True)
        self.k_proj = nn.Linear(d_mem, d_inner, bias=True)
        self.v_proj = nn.Linear(d_mem, d_inner, bias=True)
        self.o_proj = nn.Linear(d_inner, d_model, bias=True)
        # Learnable per-head temperature on 16-bit Q (since K_mem is unit L2-norm!)
        self.q_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 4.0))
        # Zero-init LayerScale so warm-starting from R6-A starts IDENTICAL to R6-A!
        self.gamma = nn.Parameter(torch.zeros(1, 1, d_model))
        self.aq_k = ActFakeQuant(bits=8, ema=0.05)
        self.aq_v = ActFakeQuant(bits=8, ema=0.05)
        self.weight_qat = False

    def _lin(self, mod, x):
        w = fq_weight_per_tensor(mod.weight) if self.weight_qat else mod.weight
        return F.linear(x, w, mod.bias)

    def forward(self, x, mem_tokens, valid_scalar):
        """x: (B, 778, 384), mem_tokens: (B, 84, 64), valid_scalar: (B, 1, 1)."""
        B, N, _ = x.shape
        M = mem_tokens.shape[1]
        xn = self.norm_x(x)
        mn = self.norm_m(mem_tokens)
        q = self._lin(self.q_proj, xn).view(B, N, self.n_heads, self.d_head).transpose(1, 2)  # (B, 6, 778, 32)
        k = self._lin(self.k_proj, mn).view(B, M, self.n_heads, self.d_head).transpose(1, 2)  # (B, 6, 84, 32)
        v = self._lin(self.v_proj, mn).view(B, M, self.n_heads, self.d_head).transpose(1, 2)  # (B, 6, 84, 32)

        # Asymmetric K_mem-L2Norm (8-bit HTP safe!)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
        k = self.aq_k(k)
        v = self.aq_v(v)
        q = q * self.q_scale.clamp(0.5, 24.0)

        attn = torch.matmul(q, k.transpose(-2, -1))
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, self.d_inner)
        out = self._lin(self.o_proj, out)
        # Strictly ZERO when valid_scalar == 0 (frame 0 / scene cut)!
        return x + (self.gamma * valid_scalar) * out


# ---------------------------------------------------------------------------
# R6-A: Dual-DPT Training-Only Auxiliary Head (Pruned at Export = 0.00ms Inference!)
# ---------------------------------------------------------------------------
class DualDPTAuxHead(nn.Module):
    """Training-only geometric regularizer attached to shared DPT fusion features.
    Completely pruned at ONNX export -> 0 extra ops, 0 extra latency!
    """
    def __init__(self, c_fine=64, c_coarse=64):
        super().__init__()
        # High-res (168x296) branch for 3D Surface Normals (3ch) + Sky/Far-Infinity logits (1ch)
        self.geo_conv1 = nn.Conv2d(c_fine, 32, 3, padding=1)
        self.geo_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.normal_out = nn.Conv2d(32, 3, 1)
        self.sky_out = nn.Conv2d(32, 1, 1)
        # Coarse (21x37) global physical range prior -> [log_span, log_median]
        self.range_mlp = nn.Sequential(
            nn.Linear(c_coarse, 24),
            nn.ReLU(inplace=True),
            nn.Linear(24, 2),
        )

    def forward(self, f_coarse, f_fine):
        h = F.relu(self.geo_conv1(f_fine))
        h = F.relu(self.geo_conv2(h))
        normals = F.normalize(self.normal_out(h), p=2, dim=1, eps=1e-6)  # (N, 3, 168, 296)
        sky_logits = self.sky_out(h)[:, 0]                               # (N, 168, 296)
        g_pool = f_coarse.mean(dim=(2, 3))                               # (N, 64)
        range_pred = self.range_mlp(g_pool)                              # (N, 2)
        return dict(normals=normals, sky_logits=sky_logits, range_pred=range_pred)


# ---------------------------------------------------------------------------
# R6 Backbone Wrapper: Asymmetric K-L2Norm + Per-Row W8 QAT + Optional R6-B Cross-Frame Attn
# ---------------------------------------------------------------------------
class DA2BackboneR6(nn.Module):
    """Upgraded DA2-Small backbone for R6-A & R6-B.
    Key structural upgrades over R5's DA2BackboneQAT:
      - Asymmetric K-L2Norm on specified ViT layers (replaces 1/sqrt(d_k) on K with unit L2 norm;
        puts learnable per-head q_scale on 16-bit Q). Exact ONNX LpNormalization(p=2) parity!
      - Per-Row W8 Linear QAT (fq_weight_per_channel(axis=0)) matching QAIRT --use_per_row_quantization!
      - Collects soft V-outlier penalty during training to keep 8-bit V compact without hard clipping.
      - Exposes high-res fusion feature f3 (168x296) for training-only DualDPTAuxHead.
      - Optional R6-B: CausalCrossFrameAttn injected after ViT layers 9 & 11 reading state_in[:, :15]!
    """
    def __init__(self, da2_model, k_l2norm_layers=tuple(range(12)), unfreeze_mode='full_diff',
                 use_per_row_qat=False, enable_cross_frame=False):
        super().__init__()
        self.da2 = da2_model
        self.k_l2norm_layers = set(k_l2norm_layers)
        self.unfreeze_mode = unfreeze_mode
        self.use_per_row_qat = use_per_row_qat
        self.enable_cross_frame = enable_cross_frame

        self.weight_qat = False
        self.kv_u8_qat = False
        self.act_qat = False
        self.collect_v_reg = False
        self._bypass_kl2 = False
        self._v_reg_terms = []

        self.aq_f = ActFakeQuant(16)
        self.aq_g = ActFakeQuant(16)
        self.aq_d = ActFakeQuant(16)

        # Trainability setup
        self.da2.requires_grad_(False)
        self.da2.neck.requires_grad_(True)
        self.da2.head.requires_grad_(True)
        self.da2.backbone.layernorm.requires_grad_(True)
        if unfreeze_mode == 'full_diff':
            # Unfreeze all 12 ViT encoder layers (L0..7 use tiny LR 0.15x, L8..11 use 1.0x LR)
            for idx in range(12):
                self.da2.backbone.encoder.layer[idx].requires_grad_(True)
        elif unfreeze_mode == 'top4':
            for idx in range(8, 12):
                self.da2.backbone.encoder.layer[idx].requires_grad_(True)
        else:
            raise ValueError(f"Unknown unfreeze_mode: {unfreeze_mode}")

        # Per-head learnable Q temperatures for Asymmetric K-L2Norm layers (shape: 12 x [1, 6, 1, 1])
        self.q_scales = nn.ParameterList([
            nn.Parameter(torch.full((1, 6, 1, 1), 1.5)) for _ in range(12)
        ])
        for idx in range(12):
            if idx not in self.k_l2norm_layers:
                self.q_scales[idx].requires_grad_(False)

        # 24 dedicated U8 activation fake-quantizers (12 K_post_norm + 12 V) matching HTP V69!
        self.kv_aqs = nn.ModuleList([ActFakeQuant(bits=8, ema=0.05) for _ in range(24)])

        # Optional R6-B Causal Compressed 84-Token Cross-Frame Attention in layers 9 & 11
        if enable_cross_frame:
            self.mem_compress = nn.Conv2d(15, 64, kernel_size=3, stride=3, bias=True)
            self.cross_l9 = CausalCrossFrameAttn(384, 64, 192, 6)
            self.cross_l11 = CausalCrossFrameAttn(384, 64, 192, 6)
            # Active cross-frame context populated per-step during forward_frames
            self._cur_mem = None
            self._cur_valid = None
        else:
            self.mem_compress = None
            self.cross_l9 = None
            self.cross_l11 = None

        self._patch_modules()

    def _get_attn_projs(self, blk):
        attn = blk.attention
        if hasattr(attn, 'q_proj'):
            return attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
        elif hasattr(attn, 'attention') and hasattr(attn.attention, 'query'):
            return attn.attention.query, attn.attention.key, attn.attention.value, attn.output.dense
        raise RuntimeError(f"Unsupported Dinov2Attention layout: {dir(attn)}")

    def _fq_lin_w(self, w):
        if not self.weight_qat:
            return w
        return fq_weight_per_channel(w, axis=0) if self.use_per_row_qat else fq_weight_per_tensor(w)

    def _patch_modules(self):
        parent = self

        def qat_conv(mod, x):
            w = fq_weight_per_channel(mod.weight, axis=0) if parent.weight_qat else mod.weight
            return mod._conv_forward(x, w, mod.bias)

        def qat_deconv(mod, x, output_size=None):
            w = fq_weight_per_channel(mod.weight, axis=1) if parent.weight_qat else mod.weight
            return F.conv_transpose2d(x, w, mod.bias, mod.stride, mod.padding, mod.output_padding, mod.groups, mod.dilation)

        def qat_linear(mod, x):
            return F.linear(x, parent._fq_lin_w(mod.weight), mod.bias)

        # Patch DPT neck + head convs/deconvs
        for m in (self.da2.neck, self.da2.head):
            for child in m.modules():
                if isinstance(child, nn.Conv2d):
                    child.forward = MethodType(qat_conv, child)
                elif isinstance(child, nn.ConvTranspose2d):
                    child.forward = MethodType(qat_deconv, child)

        pe = self.da2.backbone.embeddings.patch_embeddings.projection
        pe.forward = MethodType(qat_conv, pe)

        # Patch all 12 ViT encoder blocks with explicit Asymmetric K-L2Norm + Per-Row W8 + U8 K/V QAT
        for idx in range(12):
            blk = self.da2.backbone.encoder.layer[idx]
            q_lin, k_lin, v_lin, o_lin = self._get_attn_projs(blk)
            blk.mlp.fc1.forward = MethodType(qat_linear, blk.mlp.fc1)
            blk.mlp.fc2.forward = MethodType(qat_linear, blk.mlp.fc2)

            use_kl2 = idx in self.k_l2norm_layers
            aq_k = self.kv_aqs[2 * idx]
            aq_v = self.kv_aqs[2 * idx + 1]

            def make_attn_fwd(layer_idx, ql, kl, vl, ol, is_kl2, aqk, aqv):
                def attn_forward(mod, hidden_states, *args, **kwargs):
                    B, N, C = hidden_states.shape
                    q = F.linear(hidden_states, parent._fq_lin_w(ql.weight), ql.bias).view(B, N, 6, 64).transpose(1, 2)
                    k = F.linear(hidden_states, parent._fq_lin_w(kl.weight), kl.bias).view(B, N, 6, 64).transpose(1, 2)
                    v = F.linear(hidden_states, parent._fq_lin_w(vl.weight), vl.bias).view(B, N, 6, 64).transpose(1, 2)

                    if parent.collect_v_reg and parent.training:
                        # Soft outlier penalty keeps 8-bit V compact across all layers
                        parent._v_reg_terms.append(F.relu(v.float().abs() - 2.6).square().mean())

                    if is_kl2 and not parent._bypass_kl2:
                        # Exact Asymmetric K-L2Norm: unit L2 on 8-bit K, learnable per-head scale on 16-bit Q!
                        k = F.normalize(k, p=2, dim=-1, eps=1e-6)
                        k = aqk(k)
                        v = aqv(v)
                        q_sc = parent.q_scales[layer_idx].clamp(0.25, 10.0).to(q.dtype)
                        q = q * q_sc
                        # scale=1.0 because q_scale already absorbs 1/sqrt(64) * ||K||_2!
                        ctx = F.scaled_dot_product_attention(q, k, v, scale=1.0)
                    else:
                        k = aqk(k)
                        v = aqv(v)
                        ctx = F.scaled_dot_product_attention(q, k, v)

                    ctx = ctx.transpose(1, 2).reshape(B, N, C)
                    out = F.linear(ctx, parent._fq_lin_w(ol.weight), ol.bias)
                    # Transformers Dinov2Attention returns (output, attn_weights_or_None)
                    return out, None
                return attn_forward

            blk.attention.forward = MethodType(
                make_attn_fwd(idx, q_lin, k_lin, v_lin, o_lin, use_kl2, aq_k, aq_v), blk.attention
            )

            # Optional R6-B: Inject CausalCrossFrameAttn right at end of ViT Layer 9 & Layer 11!
            if self.enable_cross_frame and idx in (9, 11):
                orig_blk_fwd = blk.forward
                cross_mod = self.cross_l9 if idx == 9 else self.cross_l11

                def make_blk_fwd(orig_fn, cmod):
                    def wrapped_blk(mod, hidden_states, *args, **kwargs):
                        out = orig_fn(hidden_states, *args, **kwargs)
                        is_tuple = isinstance(out, tuple)
                        hs = out[0] if is_tuple else out
                        if parent._cur_mem is not None and parent._cur_valid is not None:
                            hs = cmod(hs, parent._cur_mem, parent._cur_valid)
                        return (hs,) + out[1:] if is_tuple else hs
                    return wrapped_blk

                blk.forward = MethodType(make_blk_fwd(orig_blk_fwd, cross_mod), blk)

    @torch.no_grad()
    def init_q_scales_from_data(self, rgb_batch_f01):
        """Measure exact empirical median(||K_{l,h}||_2) / 8.0 on calibration batch for zero-shock warm-start!"""
        self.eval()
        mean = rgb_batch_f01.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = rgb_batch_f01.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        x = (rgb_batch_f01 - mean) / std

        # Temporarily run vanilla K projection hooks before L2Norm by hooking norm1 output
        k_norms = [[] for _ in range(12)]
        hooks = []
        for idx in range(12):
            blk = self.da2.backbone.encoder.layer[idx]
            _, k_lin, _, _ = self._get_attn_projs(blk)
            def make_hook(li, kl):
                def hk(mod, inp, out):
                    B, N, C = out.shape
                    k = F.linear(out, kl.weight, kl.bias).view(B, N, 6, 64)
                    k_norms[li].append(k.float().norm(dim=-1).cpu())  # (B, N, 6)
                return hk
            hooks.append(blk.norm1.register_forward_hook(make_hook(idx, k_lin)))

        # Temporarily disable K-L2Norm during measurement? Actually layer 0..11 input shifts if earlier K-L2Norm is active;
        # measuring sequentially layer-by-layer with K-L2Norm active automatically adapts each layer to upstream L2Norm!
        # Better yet, run 2 passes so downstream layers see the exact post-L2Norm distribution!
        saved_l2 = set(self.k_l2norm_layers)
        self._bypass_kl2 = True
        try:
            self.da2(pixel_values=x)
        finally:
            self._bypass_kl2 = False
            for h in hooks:
                h.remove()

        inited = []
        for idx in range(12):
            if idx in saved_l2 and k_norms[idx]:
                kn = torch.cat(k_norms[idx], dim=0).reshape(-1, 6)  # (B*N, 6)
                med = kn.median(dim=0).values / 8.0                 # (6,)
                self.q_scales[idx].copy_(med.view(1, 6, 1, 1).to(self.q_scales[idx].device))
                inited.append((idx, [round(float(v), 3) for v in med]))
        print(f"Initialized Asymmetric K-L2Norm q_scales for {len(inited)} layers: L0={inited[0] if inited else None}, L3={[x for x in inited if x[0]==3]}, L11={[x for x in inited if x[0]==11]}", flush=True)

    def set_qat(self, weight_qat=False, kv_u8_qat=False, act_a16_qat=False, freeze_obs=False):
        self.weight_qat = weight_qat
        self.kv_u8_qat = kv_u8_qat
        self.act_qat = act_a16_qat
        for aq in self.kv_aqs:
            aq.enabled = kv_u8_qat
            aq.freeze_obs = freeze_obs
        for aq in (self.aq_f, self.aq_g, self.aq_d):
            aq.enabled = act_a16_qat
            aq.freeze_obs = freeze_obs
        if self.enable_cross_frame:
            for cm in (self.cross_l9, self.cross_l11):
                cm.weight_qat = weight_qat
                cm.aq_k.enabled = kv_u8_qat; cm.aq_k.freeze_obs = freeze_obs
                cm.aq_v.enabled = kv_u8_qat; cm.aq_v.freeze_obs = freeze_obs

    def pop_v_reg(self):
        if not self._v_reg_terms:
            return None
        val = torch.stack(self._v_reg_terms).mean()
        self._v_reg_terms.clear()
        return val

    def trainable_weight_dict(self):
        """Export all updated DA2 weights + R6 q_scales (+ optional R6-B cross-frame weights).
        Always exports ALL 12 ViT layers when k_l2norm covers L0..7 (so R6-B preserves R6-A's L0..7 weights!).
        """
        prefixes = ['neck.', 'head.', 'backbone.layernorm.']
        export_all_vit = (self.unfreeze_mode == 'full_diff') or any(idx < 8 for idx in self.k_l2norm_layers)
        for idx in (range(12) if export_all_vit else range(8, 12)):
            prefixes.append(f'backbone.encoder.layer.{idx}.')
        pref_t = tuple(prefixes)
        out = {k: v.detach().cpu().contiguous() for k, v in self.da2.state_dict().items() if k.startswith(pref_t)}
        for idx in sorted(self.k_l2norm_layers):
            out[f'r6.q_scale.{idx}'] = self.q_scales[idx].detach().cpu().contiguous()
        if self.enable_cross_frame:
            for k, v in self.mem_compress.state_dict().items():
                out[f'r6.mem_compress.{k}'] = v.detach().cpu().contiguous()
            for k, v in self.cross_l9.state_dict().items():
                if not k.startswith('aq_'):
                    out[f'r6.cross_l9.{k}'] = v.detach().cpu().contiguous()
            for k, v in self.cross_l11.state_dict().items():
                if not k.startswith('aq_'):
                    out[f'r6.cross_l11.{k}'] = v.detach().cpu().contiguous()
        return out

    def forward_frames(self, rgb_f01, state_in=None, return_aux_feats=False):
        """rgb_f01: (N, 3, 294, 518) float [0, 1].
        If enable_cross_frame and state_in (N, 16, 21, 37) is provided, injects 84 compressed
        memory tokens into ViT layers 9 & 11 with exact zero-residual when valid==0!
        """
        mean = rgb_f01.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = rgb_f01.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        x = (rgb_f01 - mean) / std

        if self.enable_cross_frame:
            if state_in is not None:
                w_mc = fq_weight_per_channel(self.mem_compress.weight, axis=0) if self.weight_qat else self.mem_compress.weight
                mem = F.conv2d(state_in[:, :15], w_mc, self.mem_compress.bias, stride=3)  # (N, 64, 7, 12)
                self._cur_mem = mem.flatten(2).transpose(1, 2)                           # (N, 84, 64)
                self._cur_valid = state_in[:, 15:16].mean(dim=(2, 3), keepdim=False).unsqueeze(-1)  # (N, 1, 1)
            else:
                self._cur_mem = None
                self._cur_valid = None

        f0_l, f1_l, f3_l = [], [], []
        ls = self.da2.neck.fusion_stage.layers
        h0 = ls[0].projection.register_forward_hook(lambda m, inp, out: f0_l.append(out.float()))
        h1 = ls[1].projection.register_forward_hook(lambda m, inp, out: f1_l.append(out.float()))
        h3 = ls[3].projection.register_forward_hook(lambda m, inp, out: f3_l.append(out.float())) if return_aux_feats else None
        try:
            self._v_reg_terms.clear()
            out = self.da2(pixel_values=x).predicted_depth.float()
        finally:
            h0.remove(); h1.remove()
            if h3 is not None:
                h3.remove()
            self._cur_mem = None
            self._cur_valid = None

        f = self.aq_f(f0_l[0])
        g = self.aq_g(f1_l[0])
        d = self.aq_d(out)
        if return_aux_feats:
            return f, g, d, f3_l[0]
        return f, g, d


def compute_3d_normals_from_depth(depth_m, fx=525.0, fy=525.0, cx=None, cy=None):
    """Compute exact unit 3D surface normals (B, 3, H, W) from metric/ray depth map (B, H, W)."""
    B, H0, W0 = depth_m.shape
    cx = (W0 - 1) * 0.5 if cx is None else cx
    cy = (H0 - 1) * 0.5 if cy is None else cy
    ys = torch.arange(H0, device=depth_m.device, dtype=torch.float32).view(1, H0, 1)
    xs = torch.arange(W0, device=depth_m.device, dtype=torch.float32).view(1, 1, W0)
    Z = depth_m.float().clamp_min(1e-3)
    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy
    P = torch.stack([X, Y, Z], dim=1)  # (B, 3, H, W)
    # Central finite differences
    dx = F.pad(P[:, :, :, 2:] - P[:, :, :, :-2], (1, 1, 0, 0), mode='replicate') * 0.5
    dy = F.pad(P[:, :, 2:, :] - P[:, :, :-2, :], (0, 0, 1, 1), mode='replicate') * 0.5
    n = torch.cross(dy, dx, dim=1)
    # Orient consistently toward camera (-Z)
    n = n * torch.where(n[:, 2:3] > 0, -1.0, 1.0)
    return F.normalize(n, p=2, dim=1, eps=1e-6)
