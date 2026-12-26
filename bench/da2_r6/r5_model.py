"""PiliVR R5: Motion-Aligned Depthwise-Separable ConvGRU + Edge-Gated 42x74 Coupling + Hardware-Faithful QAT.
Preserves exact PiliVR player contract:
  - image_rgb_u8: (B, 3, 294, 518) uint8/float 0..255
  - state_in / state_out: (B, 16, 21, 37) FP32 (ch 0..14 memory in (-1,1), ch 15 validity=1)
  - depth_map: (B, 1, 294, 518) FP32 relative inverse depth (larger = closer)
  - Zero-state invariant: when state_in == 0 (frame 0 / scene cut), temporal residual is IDENTICALLY 0.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

H, W = 21, 37

def decay_r1(ms):
    """Exact player r1_state.h contract (hard cutoff at 80ms) for 100% drop-in APK compatibility."""
    return torch.where((ms > 0) & (ms <= 80), torch.exp(-ms.clamp_min(0) / 180.0), torch.zeros_like(ms))

def decay_smooth(ms):
    """Optional smooth decay (no 80ms cliff) for R5 player upgrade ablation."""
    t = ((160.0 - ms) / 60.0).clamp(0.0, 1.0)
    ramp = t * t * (3.0 - 2.0 * t)
    return torch.where((ms > 0) & (ms < 160.0), torch.exp(-ms.clamp_min(0) / 150.0) * ramp, torch.zeros_like(ms))

# ---------------------------------------------------------------------------
# Hardware-Faithful QAT Primitives (exact match to QAIRT 2.53 HTP V69)
# ---------------------------------------------------------------------------
def fq_weight_per_channel(w, axis=0):
    """Symmetric 8-bit per-channel weight fake-quant (matches QAIRT --use_per_channel_quantization)."""
    with torch.no_grad():
        dims = tuple(i for i in range(w.ndim) if i != axis)
        scale = (w.abs().amax(dim=dims, keepdim=True) / 127.0).clamp_min(1e-10)
        q = (w / scale).round().clamp(-127.0, 127.0) * scale
        delta = q - w
    return w + delta

def fq_weight_per_tensor(w):
    """Asymmetric 8-bit per-tensor weight fake-quant (matches QAIRT Linear / MatMul W8)."""
    with torch.no_grad():
        lo = w.amin().clamp_max(0.0)
        hi = w.amax().clamp_min(0.0)
        step = ((hi - lo) / 255.0).clamp_min(1e-10)
        zp = (-lo / step).round()
        q = (((w / step).round() + zp).clamp(0.0, 255.0) - zp) * step
        delta = q - w
    return w + delta

class ActFakeQuant(nn.Module):
    """EMA min-max asymmetric activation fake-quant (U8 for HTP Attention K/V, U16 for A16 ops)."""
    def __init__(self, bits=16, ema=0.05):
        super().__init__()
        self.bits = bits
        self.qmax = float((1 << bits) - 1)
        self.ema = ema
        self.register_buffer('min_val', torch.tensor(0.0))
        self.register_buffer('max_val', torch.tensor(0.0))
        self.register_buffer('inited', torch.tensor(0, dtype=torch.int64))
        self.enabled = False
        self.freeze_obs = False

    def forward(self, x):
        if not self.enabled:
            return x
        xf = x.float()
        with torch.no_grad():
            if self.training and not self.freeze_obs:
                cmin = xf.amin().clamp_max(0.0)
                cmax = xf.amax().clamp_min(0.0)
                if self.inited.item() == 0:
                    self.min_val.copy_(cmin)
                    self.max_val.copy_(cmax)
                    self.inited.fill_(1)
                else:
                    self.min_val.lerp_(cmin, self.ema)
                    self.max_val.lerp_(cmax, self.ema)
            lo = self.min_val.clamp_max(0.0)
            hi = self.max_val.clamp_min(0.0)
            step = ((hi - lo) / self.qmax).clamp_min(1e-8)
            zp = (-lo / step).round()
            q = (((xf / step).round() + zp).clamp(0.0, self.qmax) - zp) * step
            delta = (q - xf).to(x.dtype)
        return x + delta

# ---------------------------------------------------------------------------
# 3x3 Local Shift-Alignment + Motion/Occlusion/dt-Aware DS-ConvGRU
# ---------------------------------------------------------------------------
OFFSETS_3X3 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]

class R5TemporalHead(nn.Module):
    """Drop-in causal temporal head with 3x3 shift-alignment, DS-ConvGRU, and edge-gated 42x74 coupling.
    arch='r5_convgru_v2' adds static-identity motion gating m_align = tanh(6 * |old - cur_v|_mean)
    so static frames/pixels produce IDENTICALLY 0.000000 shift-blur & ringing, plus wider global
    gain/bias headroom (+-22% / +-0.40) to eliminate range pumping on zooms/lectures.
    """
    def __init__(self, arch='r5_convgru'):
        super().__init__()
        assert arch in ('r5_convgru', 'r5_convgru_v2', 'r4_coupled')
        self.arch = arch
        self.is_gru = arch in ('r5_convgru', 'r5_convgru_v2')
        self.qat = False
        self.act_qat = False

        # Normalization buffers (updated from training feature statistics or kept compatible)
        self.register_buffer('center', torch.zeros(1, 64, 1, 1))
        self.register_buffer('scale', torch.ones(1, 64, 1, 1) / 32.0)

        # 21x37 feature encoder (64 DPT ch + 1 coarse depth -> 15 state ch)
        self.encoder = nn.Conv2d(65, 15, 1, bias=True)
        self.context = nn.Conv2d(15, 15, 3, padding=1, groups=15, bias=False)

        # 42x74 detail encoder (64 -> 16)
        self.embed = nn.Conv2d(64, 16, 1, bias=True)
        self.nearby = nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False)
        self.bridge = nn.Conv2d(16, 15, 1, bias=False)

        with torch.no_grad():
            self.embed.weight.mul_(0.14); self.embed.bias.zero_()
            nn.init.normal_(self.bridge.weight, std=0.02)

        if self.is_gru:
            # Learnable center bias & temperature for 3x3 local shift-alignment (9 offsets)
            self.align_temp = nn.Parameter(torch.tensor(4.0))
            init_bias = torch.zeros(1, 9, 1, 1)
            init_bias[0, 4, 0, 0] = 0.8  # mild center-offset prior
            self.align_bias = nn.Parameter(init_bias)

            # Spatial 3x3 Depthwise-Separable ConvGRU gates:
            # Input: [cur(15), diff(15), |diff|(15), valid(1)] = 46 channels
            # Update gate (keep history) & Reset gate (nonlinear refinement + occlusion kill)
            self.gate_dw = nn.Conv2d(46, 46, 3, padding=1, groups=46, bias=False)
            self.gate_u = nn.Conv2d(46, 15, 1, bias=True)
            self.gate_r = nn.Conv2d(46, 15, 1, bias=True)
            # Bias=False ensures cand(0) == 0 when state_in == 0!
            self.cand_dw = nn.Conv2d(15, 15, 3, padding=1, groups=15, bias=False)
            self.cand_pw = nn.Conv2d(15, 15, 1, bias=False)

            with torch.no_grad():
                nn.init.zeros_(self.gate_dw.weight)
                self.gate_dw.weight[:, 0, 1, 1] = 1.0  # identity center init
                nn.init.constant_(self.gate_u.bias, 0.25)  # start moderately responsive (~0.56), NOT 0.76 sticky!
                nn.init.constant_(self.gate_r.bias, 0.0)
                nn.init.normal_(self.cand_pw.weight, std=0.02)

            # Readout from temporal innovation `vec` (strictly zero on frame 0 even with small nonzero weights!)
            self.readout = nn.Conv2d(15, 3, 1, bias=False)
            self.surround = nn.Conv2d(15, 15, 3, padding=1, groups=15, bias=False)
            self.blend = nn.Conv2d(15, 3, 1, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.readout.weight, std=0.01)
                nn.init.normal_(self.blend.weight, std=0.01)

            # Multiplicative edge-gated 42x74 temporal coupling (strictly ZERO on frame 0 because vec==0!)
            self.link = nn.Conv2d(15, 16, 1, bias=False)
            self.edge_gate = nn.Conv2d(16, 16, 1, bias=True)
            self.fine = nn.Conv2d(16, 1, 1, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.link.weight, std=0.04)
                nn.init.constant_(self.edge_gate.bias, 0.5)
                nn.init.normal_(self.fine.weight, std=0.01)

            # A16 activation observers for hardware-faithful QAT
            self.aq_z = ActFakeQuant(16)
            self.aq_diff = ActFakeQuant(16)
            self.aq_vec = ActFakeQuant(16)
            self.aq_out = ActFakeQuant(16)
        else:
            # R4-coupled control architecture (exact structure for Stage 2 ablation)
            self.gate = nn.Conv2d(30, 15, 1, bias=True)
            self.shock = nn.Conv2d(15, 15, 1, bias=False)
            self.readout = nn.Conv2d(15, 3, 1, bias=False)
            self.surround = nn.Conv2d(15, 15, 3, padding=1, groups=15, bias=False)
            self.blend = nn.Conv2d(15, 3, 1, bias=False)
            self.geo = nn.Conv2d(15, 1, 1, bias=False)
            self.link = nn.Conv2d(15, 16, 1, bias=False)
            self.fine = nn.Conv2d(16, 1, 1, bias=False)
            with torch.no_grad():
                nn.init.constant_(self.gate.bias, 0.55)
                for m in (self.shock, self.readout, self.blend, self.geo, self.fine):
                    nn.init.normal_(m.weight, std=0.01)
                nn.init.normal_(self.link.weight, std=0.04)
            self.aq_z = ActFakeQuant(16)
            self.aq_diff = ActFakeQuant(16)
            self.aq_vec = ActFakeQuant(16)
            self.aq_out = ActFakeQuant(16)

    def set_qat(self, weight_qat=False, act_qat=False, freeze_obs=False):
        self.qat = weight_qat
        self.act_qat = act_qat
        for m in (self.aq_z, self.aq_diff, self.aq_vec, self.aq_out):
            m.enabled = act_qat
            m.freeze_obs = freeze_obs

    def cv(self, layer, x):
        w = layer.weight
        if self.qat:
            w = fq_weight_per_channel(w, axis=0)
        return F.conv2d(x, w, layer.bias, stride=layer.stride, padding=layer.padding, groups=layer.groups)

    def encode_obs(self, f, g, coarse):
        # Fold per-channel affine norm into encoder pointwise conv (exact ONNX parity!)
        w = self.encoder.weight
        wf = w[:, :64] * self.scale
        b = self.encoder.bias - (wf * self.center).sum((1, 2, 3)) - w[:, 64, 0, 0]
        full = torch.cat((wf, 0.4 * w[:, 64:]), dim=1)
        if self.qat:
            full = fq_weight_per_channel(full, axis=0)
        v = F.conv2d(torch.cat((f, coarse), dim=1), full, b)
        u = v + 0.3 * self.cv(self.context, v)
        a = self.cv(self.embed, g)
        fine_feat = torch.tanh(a + 0.5 * self.cv(self.nearby, a))
        u = u + self.cv(self.bridge, F.avg_pool2d(fine_feat, 2, 2))
        z = self.aq_z(torch.tanh(u))
        return z, fine_feat

    def shift_align(self, cur_v, old):
        """3x3 local spatial shift-alignment at 21x37 (+-14..21px motion). Pure Pad/Slice/Sub/Abs/Softmax."""
        # old: (B, 15, H, W), cur_v = cur * valid: (B, 15, H, W)
        padded = F.pad(old, (1, 1, 1, 1), mode='replicate')
        H0, W0 = old.shape[-2], old.shape[-1]
        shifts = []
        sims = []
        temp = self.align_temp.clamp(0.5, 12.0)
        for idx, (dy, dx) in enumerate(OFFSETS_3X3):
            y0, x0 = 1 + dy, 1 + dx
            sh = padded[:, :, y0:y0 + H0, x0:x0 + W0]
            shifts.append(sh)
            # Negative mean L1 distance between shifted history and scaled current obs
            dist = (sh - cur_v).abs().mean(dim=1, keepdim=True)
            sims.append(-temp * dist)
        logits = torch.cat(sims, dim=1) + self.align_bias  # (B, 9, H, W)
        weights = torch.softmax(logits, dim=1)             # (B, 9, H, W)
        aligned = sum(weights[:, k:k+1] * shifts[k] for k in range(9))
        if self.arch == 'r5_convgru_v2':
            # Exact static-identity gate: when old == cur_v (static pixel/frame), d0 == 0 -> m_align == 0 -> aligned == old identically!
            d0 = (old - cur_v).abs().mean(dim=1, keepdim=True)
            m_align = torch.tanh(d0 * 6.0)
            aligned = old + m_align * (aligned - old)
        return aligned

    def step_one(self, z, a, raw_d, state_in):
        """Single-frame causal step (used by sequence() and ONNX parity check)."""
        old = state_in[:, :15]
        valid = state_in[:, 15:16]
        cur_v = z * valid

        if self.is_gru:
            aligned_old = self.shift_align(cur_v, old)
            diff = self.aq_diff(aligned_old - cur_v)
            gate_in = torch.cat((z, diff, diff.abs(), valid), dim=1)  # (B, 46, 21, 37)
            gf = self.cv(self.gate_dw, gate_in)
            u_gate = torch.sigmoid(self.cv(self.gate_u, gf))
            r_gate = torch.sigmoid(self.cv(self.gate_r, gf))
            # Bounded convex memory update -> guaranteed in (-1, 1), drift-proof!
            v_mem = u_gate * diff
            h_new = z + v_mem
            # Reset-gated nonlinear residual for readout (strictly 0 when diff == 0!)
            r_diff = r_gate * diff
            cand = torch.tanh(self.cv(self.cand_pw, self.cv(self.cand_dw, r_diff)))
            vec = self.aq_vec(v_mem + 0.25 * u_gate * cand)

            r = self.cv(self.readout, vec) + self.cv(self.blend, self.cv(self.surround, vec))
            g_lim = 0.22 if self.arch == 'r5_convgru_v2' else 0.14
            b_lim = 0.40 if self.arch == 'r5_convgru_v2' else 0.32
            gain = 1.0 + g_lim * torch.tanh(r[:, :1].mean((2, 3), keepdim=True))
            bias = b_lim * torch.tanh(r[:, 1:2].mean((2, 3), keepdim=True))
            field = r[:, 2:3]
            detail = 0.205 * torch.tanh((field - field.mean((2, 3), keepdim=True)) * (0.13 / 0.205))
            out = raw_d * gain + bias + F.interpolate(detail, size=raw_d.shape[-2:], mode='bilinear', align_corners=False)

            # Edge-gated 42x74 temporal coupling (strictly 0 when vec == 0 -> zero frame-0 distortion!)
            eg = torch.sigmoid(self.cv(self.edge_gate, a))
            up_vec = F.interpolate(self.cv(self.link, vec), scale_factor=2.0, mode='bilinear', align_corners=False)
            fine = self.cv(self.fine, eg * up_vec)
            fval = 0.26 * torch.tanh(fine - fine.mean((2, 3), keepdim=True))
            out = out + F.interpolate(fval, size=raw_d.shape[-2:], mode='bilinear', align_corners=False)
            out = self.aq_out(F.relu(out))
            state_out = torch.cat((h_new, torch.ones_like(valid)), dim=1)
            return out, state_out
        else:
            # Exact R4 coupled branch
            diff = self.aq_diff(old - cur_v)
            gate = self.cv(self.gate, torch.cat((z, diff), dim=1)) + self.cv(self.shock, diff.abs())
            vec = self.aq_vec(diff * torch.sigmoid(gate))
            h_new = z + vec
            r = self.cv(self.readout, vec) + self.cv(self.blend, self.cv(self.surround, vec))
            field = r[:, 2:3] + self.cv(self.geo, z)
            gain = 1.0 + 0.14 * torch.tanh(r[:, :1].mean((2, 3), keepdim=True))
            bias = 0.32 * torch.tanh(r[:, 1:2].mean((2, 3), keepdim=True))
            detail = 0.205 * torch.tanh((field - field.mean((2, 3), keepdim=True)) * (0.13 / 0.205))
            out = raw_d * gain + bias + F.interpolate(detail, size=raw_d.shape[-2:], mode='bilinear', align_corners=False)
            a_mix = a + F.interpolate(self.cv(self.link, vec), scale_factor=2.0, mode='bilinear', align_corners=False)
            fine = self.cv(self.fine, a_mix)
            fval = 0.36 * torch.tanh(fine - fine.mean((2, 3), keepdim=True))
            out = out + F.interpolate(fval, size=raw_d.shape[-2:], mode='bilinear', align_corners=False)
            out = self.aq_out(F.relu(out))
            state_out = torch.cat((h_new, torch.ones_like(valid)), dim=1)
            return out, state_out

    def sequence(self, f, g, d, ms, initial=None, smooth_decay=False):
        """f: (B,T,64,21,37), g: (B,T,64,42,74), d: (B,T,H_d,W_d), ms: (B,T)."""
        B, T = d.shape[:2]
        h = d.new_zeros(B, 16, H, W) if initial is None else initial
        img = d.flatten(0, 1)[:, None]
        step = 14 if d.size(-1) == 518 else 7
        z_all, a_all = self.encode_obs(f.flatten(0, 1), g.flatten(0, 1), F.avg_pool2d(img, step, step))
        z_all = z_all.reshape(B, T, 15, H, W)
        a_all = a_all.reshape(B, T, 16, 2 * H, 2 * W)
        betas = (decay_smooth(ms) if smooth_decay else decay_r1(ms)).reshape(B, T, 1, 1, 1)
        outs = []
        for j in range(T):
            y_j, h = self.step_one(z_all[:, j], a_all[:, j], d[:, j:j+1], h * betas[:, j])
            outs.append(y_j[:, 0])
        return torch.stack(outs, dim=1), h


# ---------------------------------------------------------------------------
# Full DA2-Small Backbone + DPT Wrapper with Unfreezing & 24x U8 Attention KV QAT
# ---------------------------------------------------------------------------
class DA2BackboneQAT(nn.Module):
    """Wraps DepthAnythingForDepthEstimation with selective ViT block unfreezing + exact HTP V69 QAT.
    Supports BOTH HuggingFace transformers v4 (attention.attention.{query,key,value} + output.dense)
    and v5+ (attention.{q_proj,k_proj,v_proj,o_proj}) cleanly while preserving SDPA speed and exact
    original state_dict keys.
    Note: Per-tensor affine U8 quantization commutes identically with Reshape, Transpose, and positive
    scalar multiplication (1/sqrt(d_k)), so hooking ActFakeQuant(8) on k_proj & v_proj outputs is
    mathematically identical to QAIRT 2.53 HTP V69's 24x UFIXED_POINT_8 Attention K/V downgrade.
    """
    def __init__(self, da2_model, unfreeze_vit_blocks=4):
        super().__init__()
        self.da2 = da2_model
        self.unfreeze_vit_blocks = unfreeze_vit_blocks
        self.weight_qat = False
        self.kv_u8_qat = False
        self.act_qat = False
        self.aq_f = ActFakeQuant(16)
        self.aq_g = ActFakeQuant(16)
        self.aq_d = ActFakeQuant(16)

        # Freeze everything first, then unfreeze DPT neck+head + last N ViT blocks + layernorm
        self.da2.requires_grad_(False)
        self.da2.neck.requires_grad_(True)
        self.da2.head.requires_grad_(True)
        if unfreeze_vit_blocks > 0:
            self.da2.backbone.layernorm.requires_grad_(True)
            for idx in range(12 - unfreeze_vit_blocks, 12):
                self.da2.backbone.encoder.layer[idx].requires_grad_(True)

        # 24 dedicated U8 activation fake-quantizers (12 K + 12 V across all 12 ViT blocks)
        self.kv_aqs = nn.ModuleList([ActFakeQuant(bits=8, ema=0.05) for _ in range(24)])

        # Monkey-patch Conv2d/ConvTranspose2d (per-channel W8) and Linear (per-tensor W8 + K/V U8)
        self._patch_qat_modules()

    def _get_attn_projs(self, blk):
        """Return (q_lin, k_lin, v_lin, o_lin) regardless of transformers v4 or v5+ Dinov2 layout."""
        attn = blk.attention
        if hasattr(attn, 'q_proj'):
            return attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
        elif hasattr(attn, 'attention') and hasattr(attn.attention, 'query'):
            return attn.attention.query, attn.attention.key, attn.attention.value, attn.output.dense
        raise RuntimeError(f"Unsupported Dinov2Attention layout: {dir(attn)}")

    def _patch_qat_modules(self):
        parent = self
        from types import MethodType

        def qat_conv(mod, x):
            w = fq_weight_per_channel(mod.weight, axis=0) if parent.weight_qat else mod.weight
            return mod._conv_forward(x, w, mod.bias)

        def qat_deconv(mod, x, output_size=None):
            w = fq_weight_per_channel(mod.weight, axis=1) if parent.weight_qat else mod.weight
            return F.conv_transpose2d(x, w, mod.bias, mod.stride, mod.padding, mod.output_padding, mod.groups, mod.dilation)

        def qat_linear(mod, x):
            w = fq_weight_per_tensor(mod.weight) if parent.weight_qat else mod.weight
            return F.linear(x, w, mod.bias)

        def make_qat_linear_kv(aq_mod):
            def fn(mod, x):
                w = fq_weight_per_tensor(mod.weight) if parent.weight_qat else mod.weight
                out = F.linear(x, w, mod.bias)
                return aq_mod(out)
            return fn

        # Patch DPT neck + head convs/deconvs (exact per-channel W8 parity with QAIRT 2.53)
        for m in (self.da2.neck, self.da2.head):
            for child in m.modules():
                if isinstance(child, nn.Conv2d):
                    child.forward = MethodType(qat_conv, child)
                elif isinstance(child, nn.ConvTranspose2d):
                    child.forward = MethodType(qat_deconv, child)

        # Patch patch_embeddings (per-channel conv) + Q/K/V/O + MLP fc1/fc2 in all 12 ViT blocks
        pe = self.da2.backbone.embeddings.patch_embeddings.projection
        pe.forward = MethodType(qat_conv, pe)
        self.patched_kv_count = 0
        for idx in range(12):
            blk = self.da2.backbone.encoder.layer[idx]
            q_lin, k_lin, v_lin, o_lin = self._get_attn_projs(blk)
            q_lin.forward = MethodType(qat_linear, q_lin)
            k_lin.forward = MethodType(make_qat_linear_kv(self.kv_aqs[2 * idx]), k_lin)
            v_lin.forward = MethodType(make_qat_linear_kv(self.kv_aqs[2 * idx + 1]), v_lin)
            o_lin.forward = MethodType(qat_linear, o_lin)
            blk.mlp.fc1.forward = MethodType(qat_linear, blk.mlp.fc1)
            blk.mlp.fc2.forward = MethodType(qat_linear, blk.mlp.fc2)
            self.patched_kv_count += 2
        assert self.patched_kv_count == 24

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

    def trainable_weight_dict(self):
        """Return all updated DA2 weights (neck, head, and unfrozen ViT blocks + layernorm) for clean ONNX export."""
        prefixes = ['neck.', 'head.']
        if self.unfreeze_vit_blocks > 0:
            prefixes.append('backbone.layernorm.')
            for idx in range(12 - self.unfreeze_vit_blocks, 12):
                prefixes.append(f'backbone.encoder.layer.{idx}.')
        pref_t = tuple(prefixes)
        return {k: v.detach().cpu().contiguous() for k, v in self.da2.state_dict().items() if k.startswith(pref_t)}

    def forward_frames(self, rgb_u8_or_f01, half_res_out=False):
        """rgb: (N, 3, 294, 518) float in [0, 1]. Returns f (N,64,21,37), g (N,64,42,74), d (N,H,W)."""
        mean = rgb_u8_or_f01.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = rgb_u8_or_f01.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        x = (rgb_u8_or_f01 - mean) / std
        f_list, g_list = [], []
        ls = self.da2.neck.fusion_stage.layers
        h1 = ls[0].projection.register_forward_hook(lambda m, inp, out: f_list.append(out.float()))
        h2 = ls[1].projection.register_forward_hook(lambda m, inp, out: g_list.append(out.float()))
        try:
            out = self.da2(pixel_values=x).predicted_depth.float()
        finally:
            h1.remove(); h2.remove()
        f = self.aq_f(f_list[0])
        g = self.aq_g(g_list[0])
        d = self.aq_d(out)
        if half_res_out:
            d = F.avg_pool2d(d[:, None], 2, 2)[:, 0]
        return f, g, d
