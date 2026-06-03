"""
Date: 2026-(Modified)
- 物理定律嵌入的动态状态空间分割网络
"""

import re as _re
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from einops import rearrange, repeat
from timm.layers import DropPath, trunc_normal_

logger = logging.getLogger(__name__)

try:
    # 优先级 1: mamba-ssm pip 包提供的 selective_scan
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    try:
        # 优先级 2: VMamba 编译的 selective_scan_cuda_oflex + 自定义 wrapper
        import os as _os
        _torch_lib = _os.path.join(_os.path.dirname(torch.__file__), 'lib')
        if hasattr(_os, 'add_dll_directory'):
            _os.add_dll_directory(_torch_lib)
            # CUDA toolkit DLLs
            for _cv in ['v12.5', 'v11.8', 'v11.3', 'v11.2']:
                _cuda_bin = rf'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{_cv}\bin'
                if _os.path.isdir(_cuda_bin):
                    _os.add_dll_directory(_cuda_bin)
                    break
        import selective_scan_cuda_oflex

        class _SelectiveScanOflex(torch.autograd.Function):
            """Wrapper around selective_scan_cuda_oflex matching mamba_ssm interface."""
            @staticmethod
            @torch.cuda.amp.custom_fwd
            def forward(ctx, u, delta, A, B, C, D, delta_bias, delta_softplus):
                # Ensure contiguity for CUDA kernel
                if u.stride(-1) != 1:
                    u = u.contiguous()
                if delta.stride(-1) != 1:
                    delta = delta.contiguous()
                if B.dim() == 3:
                    B = B.unsqueeze(1)  # [B, N, L] -> [B, 1, N, L]
                if C.dim() == 3:
                    C = C.unsqueeze(1)
                if B.stride(-1) != 1:
                    B = B.contiguous()
                if C.stride(-1) != 1:
                    C = C.contiguous()
                if D is not None and D.dtype != torch.float:
                    D = D.float()
                if delta_bias is not None and delta_bias.dtype != torch.float:
                    delta_bias = delta_bias.float()
                out, x, *rest = selective_scan_cuda_oflex.fwd(
                    u, delta, A, B, C, D, delta_bias, delta_softplus, 1, True)
                ctx.delta_softplus = delta_softplus
                ctx.has_D = D is not None
                ctx.has_delta_bias = delta_bias is not None
                tensors_to_save = [u, delta, A, B, C, x]
                if D is not None:
                    tensors_to_save.append(D)
                if delta_bias is not None:
                    tensors_to_save.append(delta_bias)
                ctx.save_for_backward(*tensors_to_save)
                return out.to(u.dtype)

            @staticmethod
            @torch.cuda.amp.custom_bwd
            def backward(ctx, dout):
                tensors = ctx.saved_tensors
                u, delta, A, B, C, x = tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5]
                idx = 6
                D = tensors[idx] if ctx.has_D else None
                if ctx.has_D:
                    idx += 1
                delta_bias = tensors[idx] if ctx.has_delta_bias else None
                if dout.stride(-1) != 1:
                    dout = dout.contiguous()
                du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = \
                    selective_scan_cuda_oflex.bwd(
                        u, delta, A, B, C, D, delta_bias, dout, x,
                        ctx.delta_softplus, 1)
                dB = dB.squeeze(1) if dB.dim() == 4 else dB
                dC = dC.squeeze(1) if dC.dim() == 4 else dC
                return (du, ddelta, dA, dB, dC,
                        dD if ctx.has_D else None,
                        None, None)

        def selective_scan_fn(u, delta, A, B, C, D=None, z=None,
                              delta_bias=None, delta_softplus=False, **kwargs):
            return _SelectiveScanOflex.apply(
                u, delta, A, B, C, D, delta_bias, delta_softplus)

        logger.info("Using selective_scan_cuda_oflex (VMamba CUDA operator)")
    except ImportError:
        # 优先级 3: 纯 PyTorch fallback (极慢，仅用于调试)
        selective_scan_fn = None

# VMamba ImageNet-1K 预训练权重 URL (dims=[96,192,384,768])
VMAMBA_PRETRAINED = {
    'vmamba_tiny_v0': 'https://github.com/MzeroMiko/VMamba/releases/download/%23v0cls/vssmtiny_dp01_ckpt_epoch_292.pth',
    'vmamba_tiny_v2': 'https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm_tiny_0230_ckpt_epoch_262.pth',
    'vmamba_tiny_v2_s1l8': 'https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm1_tiny_0230s_ckpt_epoch_264.pth',
}


# ==========================================
# VMamba 预训练权重 Mixin（共用）
# ==========================================
class VMambaPretrainedMixin:
    """提供 _init_weights 和 load_pretrained，让 PhysVMambaSeg 和 PhysDehazeNet 共用"""
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def load_pretrained(self, ckpt_path):
        """
        加载 VMamba ImageNet 预训练权重
        """
        # 1. 加载 checkpoint
        import os as _os
        if ckpt_path in VMAMBA_PRETRAINED:
            url = VMAMBA_PRETRAINED[ckpt_path]
            print(f"[Pretrain] Downloading from: {url}")
            checkpoint = torch.hub.load_state_dict_from_url(url, map_location='cpu', check_hash=False)
        elif str(ckpt_path).startswith('http'):
            print(f"[Pretrain] Downloading from: {ckpt_path}")
            checkpoint = torch.hub.load_state_dict_from_url(ckpt_path, map_location='cpu', check_hash=False)
        elif _os.path.isfile(ckpt_path):
            print(f"[Pretrain] Loading from: {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location='cpu')
        else:
            available = ', '.join(VMAMBA_PRETRAINED.keys())
            raise FileNotFoundError(
                f"[Pretrain] '{ckpt_path}' is not a valid key ({available}), "
                f"URL, or local file path."
            )

        # 2~7. 后面逻辑完全不变（和您原来的一模一样）
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        cleaned = {}
        for k, v in state_dict.items():
            new_k = k
            for prefix in ['backbone.', 'vssm.', 'encoder.']:
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix):]
                    break
            cleaned[new_k] = v
        state_dict = cleaned

        # 4. 完美解析 VMamba V2 张量结构
        expanded = {}
        for k, v in state_dict.items():
            if 'x_proj_weight' in k:
                # V2 格式：直接遍历 [4, 8, d_inner] 降维
                for i in range(4):
                    expanded[k.replace('x_proj_weight', f'x_proj.{i}.weight')] = v[i]
            elif 'dt_projs_weight' in k:
                for i in range(4):
                    expanded[k.replace('dt_projs_weight', f'dt_projs.{i}.weight')] = v[i]
            elif 'dt_projs_bias' in k:
                for i in range(4):
                    expanded[k.replace('dt_projs_bias', f'dt_projs.{i}.bias')] = v[i]
            # 解决 A_logs 形状不匹配：如 [768, 1] 塑形为 [4, 192, 1]
            elif 'A_logs' in k and v.dim() == 2 and v.shape[0] > 4:
                expanded[k] = v.view(4, -1, 1)
            # 解决 Ds 形状不匹配：如 [768] 塑形为 [4, 192]
            elif 'Ds' in k and v.dim() == 1 and v.shape[0] > 4:
                expanded[k] = v.view(4, -1)
            else:
                expanded[k] = v
        state_dict = expanded

        # 5. 键名映射法则
        def transform_key(k):
            k = _re.sub(r'layers\.(\d+)\.blocks\.(\d+)', r'stages.\1.\2', k)
            k = k.replace('.norm.', '.ln1.')
            k = k.replace('.norm2.', '.ln2.')
            k = k.replace('.ln_1.', '.ln1.')
            k = k.replace('.ln_2.', '.ln2.')
            k = k.replace('.self_attention.', '.scan.')
            k = k.replace('.op.', '.scan.')
            k = _re.sub(r'\.mlp\.fc1\.', '.mlp.0.', k)
            k = _re.sub(r'\.mlp\.fc2\.', '.mlp.2.', k)
            k = k.replace('patch_embed.proj.', 'patch_embed.')
            return k


        # 6. 匹配并加载（增加详细调试输出）
        model_sd = self.state_dict()
        loaded = {}
        skipped_shape = []
        skipped_nokey = []
        for pk, pv in state_dict.items():
            mk = transform_key(pk)
            if mk in model_sd:
                if pv.shape == model_sd[mk].shape:
                    loaded[mk] = pv
                else:
                    skipped_shape.append((pk, list(pv.shape), mk, list(model_sd[mk].shape)))
            else:
                skipped_nokey.append((pk, list(pv.shape)))

        self.load_state_dict(loaded, strict=False)

        # ====================== 增强版报告 ======================
        total_model = len(model_sd)
        total_loaded = len(loaded)
        print(f"\n{'=' * 75}")
        print(f" VMamba Pretrained Weight Loading Report (Enhanced)")
        print(f"{'=' * 75}")
        print(f" Successfully loaded: {total_loaded}/{total_model} params "
              f"({100 * total_loaded / total_model:.1f}%)")

        if skipped_shape:
            print(f"\n [SKIP] Shape mismatch ({len(skipped_shape)}):")
            for pk, ps, mk, ms in skipped_shape[:15]:
                print(f"   {pk:<55} {str(ps):>15} → {mk:<35} {str(ms):>15}")

        if skipped_nokey:
            print(f"\n [SKIP] VMamba keys not found in model ({len(skipped_nokey)}):")
            for pk, ps in skipped_nokey[:20]:  # 只打印前20个
                print(f"   {pk:<70} {str(ps)}")
            if len(skipped_nokey) > 20:
                print(f"   ... and {len(skipped_nokey) - 20} more")

        print(f"{'=' * 75}\n")
        return loaded



# ==========================================
# 1. 强化的物理先验提取模块 (无损分辨率 + 频域/软性先验)
# ==========================================
class PhysicsPriorEncoder(nn.Module):
    """
    针对遥感图像改进的物理先验提取器：
    1. Soft EP: 引入明度通道，抑制高反射率地物（白屋顶/道路）对暗通道的干扰。
    2. FFT FP: 在频域解耦高频纹理，且不进行任何池化，保持全分辨率。
    """

    def __init__(self, in_channels=3, embed_dim=64, prior_type='both'):
        super().__init__()
        self.prior_type = prior_type

        # 环境先验 (Soft EP): 输入 = RGB(3) + Dark(1) + Bright(1) = 5
        self.ep_extract = nn.Sequential(
            nn.Conv2d(in_channels + 2, embed_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(4, embed_dim // 2),
            nn.GELU()
        )

        # 频率先验 (FFT FP): 映射通道后进行频域滤波
        self.fp_proj = nn.Conv2d(in_channels, embed_dim // 2, kernel_size=1)
        # 【方案C Opt-8】可学习频域滤波器，替代硬编码 10% 高通截止
        self.freq_refine = nn.Sequential(
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 1),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 1),
            nn.Sigmoid()
        )

        # 融合层 (不降采样)
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GroupNorm(4, embed_dim),
            nn.GELU()
        )

    def forward(self, x):
        B, C, H, W = x.shape

        dark_ch, _ = torch.min(x, dim=1, keepdim=True)
        bright_ch, _ = torch.max(x, dim=1, keepdim=True)
        ep_feat = self.ep_extract(torch.cat([x, dark_ch, bright_ch], dim=1))

        x_proj = self.fp_proj(x)
        orig_dtype = x_proj.dtype
        x_proj_fp32 = x_proj.float()

        x_fft = torch.fft.fft2(x_proj_fp32, norm='ortho')
        x_fft_shift = torch.fft.fftshift(x_fft)
        x_mag = torch.abs(x_fft_shift)

        freq_gate = self.freq_refine(x_mag.to(orig_dtype)).float()
        x_fft_filtered = x_fft_shift * freq_gate

        # 【关键修复】：绝对不能用 torch.abs，必须用 torch.real 保留真实相位和负值波谷！
        fp_feat_fp32 = torch.real(torch.fft.ifft2(torch.fft.ifftshift(x_fft_filtered), norm='ortho'))

        fp_feat = fp_feat_fp32.to(orig_dtype)

        if self.prior_type == 'ep_only':
            fp_feat = torch.zeros_like(fp_feat)
        elif self.prior_type == 'fp_only':
            ep_feat = torch.zeros_like(ep_feat)

        out = self.fuse(torch.cat([ep_feat, fp_feat], dim=1))
        return out

# ==========================================
# 2. 防震荡的物理调制 SS2D (Stable PGA-SS2D)
# ==========================================
# class PGA_SS2D(nn.Module):
#     def __init__(self, d_model, d_state=16, dt_rank="auto", fusion_mode='pga'):
#         super().__init__()
#         self.d_model = d_model
#         self.d_state = d_state
#         self.fusion_mode = fusion_mode
#         self.dt_rank = max(1, d_model // 16) if dt_rank == "auto" else dt_rank
#
#         self.x_proj = nn.ModuleList([nn.Linear(d_model, self.dt_rank + d_state * 2, bias=False) for _ in range(4)])
#
#         if self.fusion_mode == 'pga':
#             # 【核心改进】加入 LayerNorm 防止物理特征在早期引起状态方程梯度爆炸
#             self.p_norm = nn.LayerNorm(d_model)
#             self.p_proj = nn.ModuleList([nn.Linear(d_model, self.dt_rank + d_state * 2, bias=False) for _ in range(4)])
#             # 【方案C Opt-3】门控融合：σ(W_g[x;p]) 控制物理信息注入强度
#             self.gate_proj = nn.ModuleList([nn.Linear(d_model * 2, 1) for _ in range(4)])
#
#             # ！！！核心修复：零初始化适配器，保护预训练权重！！！
#             for layer in self.p_proj:
#                 nn.init.zeros_(layer.weight)
#             for layer in self.gate_proj:
#                 # 偏置设为 -5，使得初始 gate 的 Sigmoid 值接近 0.006
#                 nn.init.constant_(layer.bias, -5.0)
#                 nn.init.zeros_(layer.weight)
#
#             # 【方案C Opt-4】dt 物理调制：退化程度编码进状态转移速率
#             self.p_dt_proj = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
#             self.dt_alpha = nn.Parameter(torch.zeros(4))  # init=0, 平滑启动
#
#         self.dt_projs = nn.ModuleList([nn.Linear(self.dt_rank, d_model, bias=True) for _ in range(4)])
#
#         A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=d_model)
#         self.A_logs = nn.Parameter(torch.log(A.unsqueeze(0).expand(4, -1, -1)))
#         self.Ds = nn.Parameter(torch.ones(4, d_model))
#         # 【方案C Opt-6】可学习的 4 方向扫描权重，替代等权平均
#         self.dir_weights = nn.Parameter(torch.zeros(4))
#         self.out_proj = nn.Linear(d_model, d_model)
#
#     def forward(self, x, p_cond=None):
#         B, C, H, W = x.shape
#         L = H * W
#
#         xs = torch.stack([
#             x.view(B, C, L),
#             x.transpose(2, 3).contiguous().view(B, C, L),
#             x.view(B, C, L).flip(-1),
#             x.transpose(2, 3).contiguous().view(B, C, L).flip(-1)
#         ], dim=1)
#
#         if self.fusion_mode == 'pga' and p_cond is not None:
#             # 【核心改进】物理特征防震荡归一化
#             p_cond = self.p_norm(p_cond.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
#             ps = torch.stack([
#                 p_cond.view(B, C, L),
#                 p_cond.transpose(2, 3).contiguous().view(B, C, L),
#                 p_cond.view(B, C, L).flip(-1),
#                 p_cond.transpose(2, 3).contiguous().view(B, C, L).flip(-1)
#             ], dim=1)
#
#         ys = []
#         for i in range(4):
#             xi = xs[:, i].transpose(1, 2)
#
#             if self.fusion_mode == 'pga' and p_cond is not None:
#                 pi = ps[:, i].transpose(1, 2)
#                 # 【方案C Opt-3】门控融合：gate 控制物理调制的注入比例
#                 gate = torch.sigmoid(self.gate_proj[i](torch.cat([xi, pi], dim=-1)))  # [B, L, 1]
#                 p_params = self.p_proj[i](pi)
#                 combined_params = self.x_proj[i](xi) + gate * p_params
#             else:
#                 combined_params = self.x_proj[i](xi)
#
#             dt, B_s, C_s = torch.split(combined_params, [self.dt_rank, self.d_state, self.d_state], dim=-1)
#             # 【方案C Opt-4】dt 物理调制：退化越强 → Δt 越大 → 状态遗忘越快
#             dt_raw = self.dt_projs[i](dt)                                    # [B, L, d_model]
#             if self.fusion_mode == 'pga' and p_cond is not None:
#                 dt_phys = self.p_dt_proj[i](pi)                              # [B, L, d_model]
#                 dt_raw = dt_raw + self.dt_alpha[i] * dt_phys
#             # dt = F.softplus(dt_raw).transpose(1, 2)
#             # A = -torch.exp(self.A_logs[i].float())
#             # B_s = B_s.transpose(1, 2)
#             # C_s = C_s.transpose(1, 2)
#             #
#             # if selective_scan_fn is not None:
#             #     yi = selective_scan_fn(xs[:, i], dt, A, B_s, C_s, self.Ds[i], z=None)
#             # else:
#             dt = F.softplus(dt_raw).transpose(1, 2)
#             A = -torch.exp(self.A_logs[i].float())
#             B_s = B_s.transpose(1, 2)
#             C_s = C_s.transpose(1, 2)
#
#             if selective_scan_fn is not None:
#                 # 【关键修复 2】：满足 Mamba CUDA 算子的严苛要求
#                 u_i = xs[:, i].to(B_s.dtype).contiguous()
#                 # 强制对齐 delta (dt) 的精度与 u_i 完全一致
#                 dt_i = dt.to(u_i.dtype).contiguous()
#                 B_i = B_s.contiguous()
#                 C_i = C_s.contiguous()
#                 D_i = self.Ds[i].float().contiguous()  # A 和 D 通常在底层要求是 FP32
#
#                 yi = selective_scan_fn(u_i, dt_i, A, B_i, C_i, D_i, z=None)
#             else:
#                 # 纯 PyTorch 的 SSM 递推实现 (无 CUDA 算子时的等效替代)
#                 # h[t] = exp(A * dt[t]) * h[t-1] + dt[t] * B[t] * x[t]
#                 # y[t] = C[t] * h[t] + D * x[t]
#                 x_i = xs[:, i]                      # [B, C, L]
#                 D_i = self.Ds[i]                     # [C]
#                 B_seq = B_s.float()                  # [B, N, L]
#                 C_seq = C_s.float()                  # [B, N, L]
#                 dt_f = dt.float()                    # [B, C, L]
#                 A_f = A.float()                      # [C, N]
#                 x_f = x_i.float()                    # [B, C, L]
#
#                 h = torch.zeros(B, C, self.d_state, device=x.device, dtype=torch.float32)
#                 yi_list = []
#                 for t_step in range(L):
#                     dt_t = dt_f[:, :, t_step].unsqueeze(-1)          # [B, C, 1]
#                     dA = torch.exp(A_f.unsqueeze(0) * dt_t)          # [B, C, N]
#                     dB_x = dt_t * B_seq[:, :, t_step].unsqueeze(1) * x_f[:, :, t_step].unsqueeze(-1)  # [B, C, N]
#                     h = dA * h + dB_x
#                     y_t = (h * C_seq[:, :, t_step].unsqueeze(1)).sum(dim=-1)  # [B, C]
#                     y_t = y_t + D_i.unsqueeze(0) * x_f[:, :, t_step]
#                     yi_list.append(y_t)
#                 yi = torch.stack(yi_list, dim=-1).to(x_i.dtype)      # [B, C, L]
#             ys.append(yi)
#
#         # 严谨的特征逆变换与融合
#         y_hw, y_wh, y_hw_rev, y_wh_rev = ys
#         y_wh = y_wh.view(B, C, W, H).transpose(2, 3).contiguous().view(B, C, L)
#         y_wh_rev = y_wh_rev.flip(-1).view(B, C, W, H).transpose(2, 3).contiguous().view(B, C, L)
#
#         # 【方案C Opt-6】可学习方向权重融合
#         w = F.softmax(self.dir_weights, dim=0)
#         out = w[0] * y_hw + w[1] * y_wh + w[2] * y_hw_rev.flip(-1) + w[3] * y_wh_rev
#         return self.out_proj(out.view(B, C, H, W).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


#-----------------------------------
# 增加了“像素级动态路径权重”版本的PGA_SS2D
# #-----------------------------------
# class PGA_SS2D(nn.Module):
#     def __init__(self, d_model, d_state=1, ssm_ratio=2.0, dt_rank="auto", fusion_mode='pga'):
#         super().__init__()
#         self.d_model = d_model
#         self.d_state = d_state
#         self.d_inner = int(d_model * ssm_ratio)
#         self.fusion_mode = fusion_mode
#         self.dt_rank = max(1, d_model // 16) if dt_rank == "auto" else dt_rank
#
#         # ==================== 基础组件（完全保持 V1 结构） ====================
#         self.in_proj = nn.Linear(d_model, self.d_inner, bias=False)
#
#         self.conv2d = nn.Conv2d(
#             in_channels=self.d_inner, out_channels=self.d_inner,
#             kernel_size=3, padding=1, groups=self.d_inner, bias=True
#         )
#         self.act = nn.SiLU()
#
#         self.x_proj = nn.ModuleList([nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False) for _ in range(4)])
#
#         if self.fusion_mode == 'pga':
#             self.p_in_proj = nn.Linear(d_model, self.d_inner)
#             self.p_norm = nn.LayerNorm(self.d_inner)
#             self.p_proj = nn.ModuleList([nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False) for _ in range(4)])
#             self.gate_proj = nn.ModuleList([nn.Linear(self.d_inner * 2, 1) for _ in range(4)])
#
#             for layer in self.p_proj:
#                 nn.init.zeros_(layer.weight)
#             for layer in self.gate_proj:
#                 nn.init.constant_(layer.bias, -5.0)
#                 nn.init.zeros_(layer.weight)
#
#             self.p_dt_proj = nn.ModuleList([nn.Linear(self.d_inner, self.d_inner) for _ in range(4)])
#             self.dt_alpha = nn.Parameter(torch.zeros(4))
#
#         self.dt_projs = nn.ModuleList([nn.Linear(self.dt_rank, self.d_inner, bias=True) for _ in range(4)])
#
#         A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner)
#         self.A_logs = nn.Parameter(torch.log(A.unsqueeze(0).expand(4, -1, -1)))
#         self.Ds = nn.Parameter(torch.ones(4, self.d_inner))
#         self.dir_weights = nn.Parameter(torch.zeros(4))   # V1 原有的可学习方向权重（保留）
#
#         # ==================== 新增：V2 的像素级动态路径权重 ====================
#         if self.fusion_mode == 'pga':
#             self.path_weight_gen = nn.Sequential(
#                 nn.Conv2d(d_model, d_model // 4, kernel_size=1, bias=False),
#                 nn.GroupNorm(4, d_model // 4),
#                 nn.GELU(),
#                 nn.Conv2d(d_model // 4, 4, kernel_size=1, bias=False)
#             )
#             # 防休克初始化：初始接近均值融合
#             nn.init.constant_(self.path_weight_gen[-1].weight, 0.001)
#
#         self.out_norm = nn.LayerNorm(self.d_inner)
#         self.out_proj = nn.Linear(self.d_inner, d_model)
#
#     def forward(self, x, p_cond=None):
#         B, C, H, W = x.shape
#
#         # 1. 输入投影 + 深度卷积
#         x_core = self.in_proj(x.permute(0, 2, 3, 1))
#         x_core = x_core.permute(0, 3, 1, 2)
#         x_core = self.act(self.conv2d(x_core))
#         L = H * W
#         C_inner = self.d_inner
#
#         # 2. 四向扫描输入
#         xs = torch.stack([
#             x_core.view(B, C_inner, L),
#             x_core.transpose(2, 3).contiguous().view(B, C_inner, L),
#             x_core.view(B, C_inner, L).flip(-1),
#             x_core.transpose(2, 3).contiguous().view(B, C_inner, L).flip(-1)
#         ], dim=1)
#
#         if self.fusion_mode == 'pga' and p_cond is not None:
#             p_cond_inner = self.p_in_proj(p_cond.permute(0, 2, 3, 1))
#             p_cond_norm = self.p_norm(p_cond_inner).permute(0, 3, 1, 2)
#             ps = torch.stack([
#                 p_cond_norm.view(B, C_inner, L),
#                 p_cond_norm.transpose(2, 3).contiguous().view(B, C_inner, L),
#                 p_cond_norm.view(B, C_inner, L).flip(-1),
#                 p_cond_norm.transpose(2, 3).contiguous().view(B, C_inner, L).flip(-1)
#             ], dim=1)
#
#         ys = []
#         for i in range(4):
#             xi = xs[:, i].transpose(1, 2)
#
#             if self.fusion_mode == 'pga' and p_cond is not None:
#                 pi = ps[:, i].transpose(1, 2)
#                 gate = torch.sigmoid(self.gate_proj[i](torch.cat([xi, pi], dim=-1)))
#                 p_params = self.p_proj[i](pi)
#                 combined_params = self.x_proj[i](xi) + gate * p_params
#             else:
#                 combined_params = self.x_proj[i](xi)
#
#             dt, B_s, C_s = torch.split(combined_params, [self.dt_rank, self.d_state, self.d_state], dim=-1)
#             dt_raw = self.dt_projs[i](dt)
#
#             if self.fusion_mode == 'pga' and p_cond is not None:
#                 # [安全防线 1]: 用 tanh 压制物理先验的极端波动
#                 dt_phys = torch.tanh(self.p_dt_proj[i](pi))
#                 dt_raw = dt_raw + self.dt_alpha[i] * dt_phys
#
#             # [安全防线 2]: 严格限制 dt 范围，防止梯度爆炸
#             dt = torch.sigmoid(dt_raw) * (0.1 - 1e-4) + 1e-4
#             dt = dt.transpose(1, 2).contiguous()
#
#             A = -torch.exp(self.A_logs[i].float())
#             B_s = B_s.transpose(1, 2).contiguous()
#             C_s = C_s.transpose(1, 2).contiguous()
#
#             if selective_scan_fn is not None:
#                 u_i = xs[:, i].to(B_s.dtype).contiguous()
#                 dt_i = dt.to(u_i.dtype).contiguous()
#                 D_i = self.Ds[i].float().contiguous()
#                 yi = selective_scan_fn(u_i, dt_i, A, B_s, C_s, D_i, z=None)
#             else:
#                 # PyTorch fallback（保持 V1 原有逻辑）
#                 x_i = xs[:, i]
#                 D_i = self.Ds[i]
#                 B_seq = B_s.float()
#                 C_seq = C_s.float()
#                 dt_f = dt.float()
#                 A_f = A.float()
#                 x_f = x_i.float()
#
#                 h = torch.zeros(B, C_inner, self.d_state, device=x.device, dtype=torch.float32)
#                 yi_list = []
#                 for t_step in range(L):
#                     dt_t = dt_f[:, :, t_step].unsqueeze(-1)
#                     dA = torch.exp(A_f.unsqueeze(0) * dt_t)
#                     dB_x = dt_t * B_seq[:, :, t_step].unsqueeze(1) * x_f[:, :, t_step].unsqueeze(-1)
#                     h = dA * h + dB_x
#                     y_t = (h * C_seq[:, :, t_step].unsqueeze(1)).sum(dim=-1)
#                     y_t = y_t + D_i.unsqueeze(0) * x_f[:, :, t_step]
#                     yi_list.append(y_t)
#                 yi = torch.stack(yi_list, dim=-1).to(x_i.dtype)
#
#             ys.append(yi)
#
#         # 3. 恢复空间形状（已优化顺序）
#         y_hw, y_wh, y_hw_rev, y_wh_rev = ys
#
#         y_hw = y_hw.view(B, C_inner, H, W)
#         y_wh = y_wh.view(B, C_inner, W, H).transpose(2, 3).contiguous()
#         y_hw_rev = y_hw_rev.flip(-1).view(B, C_inner, H, W)
#         y_wh_rev = y_wh_rev.flip(-1).view(B, C_inner, W, H).transpose(2, 3).contiguous()
#
#         # 4. 像素级动态路径融合（核心新增）
#         if self.fusion_mode == 'pga' and p_cond is not None:
#             path_logits = self.path_weight_gen(p_cond).float()
#             path_logits = path_logits - path_logits.amax(dim=1, keepdim=True)  # 数值稳定
#             path_weights = F.softmax(path_logits, dim=1).to(x.dtype).unsqueeze(2)  # [B, 4, 1, H, W]
#
#             # 非对称像素级动态加权
#             out = (y_hw * path_weights[:, 0] +
#                    y_wh * path_weights[:, 1] +
#                    y_hw_rev * path_weights[:, 2] +
#                    y_wh_rev * path_weights[:, 3])
#         else:
#             # 非 pga 模式下使用原有可学习方向权重
#             w = F.softmax(self.dir_weights, dim=0)
#             out = (w[0] * y_hw +
#                    w[1] * y_wh +
#                    w[2] * y_hw_rev +
#                    w[3] * y_wh_rev)
#
#         # 5. 输出投影
#         out = out.permute(0, 2, 3, 1)
#         out = self.out_norm(out)
#         return self.out_proj(out).permute(0, 3, 1, 2)


class PGA_SS2D(nn.Module):
    def __init__(self, d_model, d_state=1, dt_rank="auto", fusion_mode='pga', ssm_ratio=2.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * ssm_ratio)
        self.fusion_mode = fusion_mode
        self.dt_rank = max(1, d_model // 16) if dt_rank == "auto" else dt_rank

        # 🔴 【关键架构修正】：严格对齐 V2 权重，输出维度就是 d_inner，没有 x2
        self.in_proj = nn.Linear(d_model, self.d_inner, bias=False)

        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner, out_channels=self.d_inner,
            kernel_size=3, padding=1, groups=self.d_inner, bias=True
        )
        self.act = nn.SiLU()

        self.x_proj = nn.ModuleList([nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False) for _ in range(4)])

        if self.fusion_mode == 'pga':
            self.p_in_proj = nn.Linear(d_model, self.d_inner)
            self.p_norm = nn.LayerNorm(self.d_inner)
            self.p_proj = nn.ModuleList([nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False) for _ in range(4)])
            self.gate_proj = nn.ModuleList([nn.Linear(self.d_inner * 2, 1) for _ in range(4)])

            for layer in self.p_proj:
                nn.init.zeros_(layer.weight)
            for layer in self.gate_proj:
                nn.init.constant_(layer.bias, -5.0)
                nn.init.zeros_(layer.weight)

            self.p_dt_proj = nn.ModuleList([nn.Linear(self.d_inner, self.d_inner) for _ in range(4)])
            self.dt_alpha = nn.Parameter(torch.zeros(4))

        self.dt_projs = nn.ModuleList([nn.Linear(self.dt_rank, self.d_inner, bias=True) for _ in range(4)])

        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner)
        self.A_logs = nn.Parameter(torch.log(A.unsqueeze(0).expand(4, -1, -1)))
        self.Ds = nn.Parameter(torch.ones(4, self.d_inner))
        self.dir_weights = nn.Parameter(torch.zeros(4))

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model)


    def forward(self, x, p_cond=None):
        B, C, H, W = x.shape

        # 🔴 【关键架构修正】：直接映射，不再切割 chunk(2)
        x_core = self.in_proj(x.permute(0, 2, 3, 1))

        x_core = x_core.permute(0, 3, 1, 2)
        x_core = self.act(self.conv2d(x_core))
        L = H * W
        C_inner = self.d_inner

        xs = torch.stack([
            x_core.view(B, C_inner, L),
            x_core.transpose(2, 3).contiguous().view(B, C_inner, L),
            x_core.view(B, C_inner, L).flip(-1),
            x_core.transpose(2, 3).contiguous().view(B, C_inner, L).flip(-1)
        ], dim=1)

        if self.fusion_mode == 'pga' and p_cond is not None:
            p_cond_inner = self.p_in_proj(p_cond.permute(0, 2, 3, 1))
            p_cond_norm = self.p_norm(p_cond_inner).permute(0, 3, 1, 2)
            ps = torch.stack([
                p_cond_norm.view(B, C_inner, L),
                p_cond_norm.transpose(2, 3).contiguous().view(B, C_inner, L),
                p_cond_norm.view(B, C_inner, L).flip(-1),
                p_cond_norm.transpose(2, 3).contiguous().view(B, C_inner, L).flip(-1)
            ], dim=1)

        ys = []
        for i in range(4):
            xi = xs[:, i].transpose(1, 2)

            if self.fusion_mode == 'pga' and p_cond is not None:
                pi = ps[:, i].transpose(1, 2)
                gate = torch.sigmoid(self.gate_proj[i](torch.cat([xi, pi], dim=-1)))
                p_params = self.p_proj[i](pi)
                combined_params = self.x_proj[i](xi) + gate * p_params
            else:
                combined_params = self.x_proj[i](xi)

            dt, B_s, C_s = torch.split(combined_params, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt_raw = self.dt_projs[i](dt)
            if self.fusion_mode == 'pga' and p_cond is not None:
                dt_phys = self.p_dt_proj[i](pi)
                dt_raw = dt_raw + self.dt_alpha[i] * dt_phys

            dt = F.softplus(dt_raw).transpose(1, 2)
            A = -torch.exp(self.A_logs[i].float())
            B_s = B_s.transpose(1, 2)
            C_s = C_s.transpose(1, 2)

            if selective_scan_fn is not None:
                u_i = xs[:, i].to(B_s.dtype).contiguous()
                dt_i = dt.to(u_i.dtype).contiguous()
                B_i = B_s.contiguous()
                C_i = C_s.contiguous()
                D_i = self.Ds[i].float().contiguous()
                yi = selective_scan_fn(u_i, dt_i, A, B_i, C_i, D_i, z=None)
            else:
                x_i = xs[:, i]
                D_i = self.Ds[i]
                B_seq = B_s.float()
                C_seq = C_s.float()
                dt_f = dt.float()
                A_f = A.float()
                x_f = x_i.float()

                h = torch.zeros(B, C_inner, self.d_state, device=x.device, dtype=torch.float32)
                yi_list = []
                for t_step in range(L):
                    dt_t = dt_f[:, :, t_step].unsqueeze(-1)
                    dA = torch.exp(A_f.unsqueeze(0) * dt_t)
                    dB_x = dt_t * B_seq[:, :, t_step].unsqueeze(1) * x_f[:, :, t_step].unsqueeze(-1)
                    h = dA * h + dB_x
                    y_t = (h * C_seq[:, :, t_step].unsqueeze(1)).sum(dim=-1)
                    y_t = y_t + D_i.unsqueeze(0) * x_f[:, :, t_step]
                    yi_list.append(y_t)
                yi = torch.stack(yi_list, dim=-1).to(x_i.dtype)
            ys.append(yi)

        y_hw, y_wh, y_hw_rev, y_wh_rev = ys
        y_wh = y_wh.view(B, C_inner, W, H).transpose(2, 3).contiguous().view(B, C_inner, L)
        y_wh_rev = y_wh_rev.flip(-1).view(B, C_inner, W, H).transpose(2, 3).contiguous().view(B, C_inner, L)

        w = F.softmax(self.dir_weights, dim=0)
        out = w[0] * y_hw + w[1] * y_wh + w[2] * y_hw_rev.flip(-1) + w[3] * y_wh_rev
        out = out.view(B, C_inner, H, W).permute(0, 2, 3, 1)

        out = self.out_norm(out)
        # 🔴 【关键架构修正】：移除了 z 的乘法
        return self.out_proj(out).permute(0, 3, 1, 2)


# ==========================================
# 3. Backbone Blocks
# ==========================================
class PhysicsVSSBlock(nn.Module):
    def __init__(self, dim, fusion_mode='pga', drop_path=0.1):
        super().__init__()
        self.fusion_mode = fusion_mode
        self.ln1 = nn.LayerNorm(dim)

        if fusion_mode == 'concat':
            self.concat_proj = nn.Conv2d(dim * 2, dim, kernel_size=1)

        self.scan = PGA_SS2D(d_model=dim, fusion_mode=fusion_mode)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, p_cond):
        identity = x
        if self.fusion_mode == 'concat' and p_cond is not None:
            x = self.concat_proj(torch.cat([x, p_cond], dim=1))
            identity = x  # 残差基准更新为融合后的 x

        x_norm = self.ln1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        if self.fusion_mode == 'pga':
            scan_out = self.scan(x_norm, p_cond)
        else:
            scan_out = self.scan(x_norm, None)

        x = identity + self.drop_path(scan_out)
        res = x
        x = self.ln2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = res + self.drop_path(self.mlp(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        return x


# ==========================================
# 4. 强大的多尺度分割头 (SegFormer Style)
# ==========================================
class SegFormerHead(nn.Module):
    def __init__(self, in_channels, num_classes, embed_dim=256):
        super().__init__()
        self.linear_c = nn.ModuleList([
            nn.Sequential(nn.Linear(c, embed_dim), nn.LayerNorm(embed_dim)) for c in in_channels
        ])
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, 1, bias=False),
            # 将 nn.BatchNorm2d(embed_dim) 替换为 GroupNorm：
            nn.GroupNorm(16, embed_dim),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(0.1)
        self.linear_pred = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, features):
        B, _, H, W = features[0].shape
        outs = []
        for i, x in enumerate(features):
            x = rearrange(x, 'b c h w -> b (h w) c')
            x = self.linear_c[i](x)
            x = rearrange(x, 'b (h w) c -> b c h w', h=H // (2 ** i), w=W // (2 ** i))
            x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
            outs.append(x)

        out = self.linear_fuse(torch.cat(outs, dim=1))
        out = self.dropout(out)
        out = self.linear_pred(out)
        return out


# ==========================================
# 5. 顶层网络架构
# ==========================================
class PhysVMambaSeg(nn.Module, VMambaPretrainedMixin):
    def __init__(self, num_classes, ablation_cfg, in_channels=3, dims=[96, 192, 384, 768], depths=[2, 2, 9, 2]):
        super().__init__()
        self.cfg = ablation_cfg
        prior_embed_dim = 64

        if self.cfg['USE_PHYSICS']:
            self.prior_encoder = PhysicsPriorEncoder(
                in_channels, embed_dim=prior_embed_dim, prior_type=self.cfg['PRIOR_TYPE']
            )
            # 将统一维度的先验映射到 Backbone 不同 Stage 的维度
            self.prior_projs = nn.ModuleList([nn.Conv2d(prior_embed_dim, d, 1) for d in dims])

        self.patch_embed = nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4)
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i in range(len(dims)):
            self.stages.append(nn.ModuleList([
                PhysicsVSSBlock(dim=dims[i], fusion_mode=self.cfg['FUSION_MODE'] if self.cfg['USE_PHYSICS'] else 'none')
                for _ in range(depths[i])
            ]))
            if i < len(dims) - 1:
                self.downsamples.append(nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2))

        self.head = SegFormerHead(in_channels=dims, num_classes=num_classes)

        # 【方案C Opt-7】轻量去雾辅助分支 (共享 encoder，推理时丢弃)
        self.use_dehaze = self.cfg.get('USE_DEHAZE', False)
        if self.use_dehaze:
            self.dehaze_head = nn.Sequential(
                nn.Conv2d(dims[0], dims[0], 3, padding=1),
                nn.GELU(),
                nn.Conv2d(dims[0], in_channels, 1)
            )

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 权重初始化 (对 A_logs/Ds 等 raw Parameter 无影响，仅作用于 nn.Module)
        self.apply(self._init_weights)


    def forward(self, x):
        # 1. 提取物理先验（完美契合！因为 x 是 [0, 1]，求 Min/Max 获取明暗通道具有绝对物理意义）
        p_raw = self.prior_encoder(x) if self.cfg['USE_PHYSICS'] else None

        # 2. 👇 【核心修复】：为 VMamba 预训练主干网络切换到 ImageNet 分布域
        x_norm = (x - self.mean) / self.std

        # 3. Patch Embedding (注意这里传入的是标准化后的 x_norm)
        x_feat = self.patch_embed(x_norm)

        features = []
        for i in range(len(self.stages)):
            p_cond = None
            if self.cfg['USE_PHYSICS']:
                # 动态将先验插值到当前 Stage 的分辨率，并映射通道数
                p_cond = self.prior_projs[i](
                    F.interpolate(p_raw, size=x_feat.shape[2:], mode='bilinear', align_corners=False))

            for block in self.stages[i]:
                # x_feat 在这里滚动更新
                x_feat = block(x_feat, p_cond)
            features.append(x_feat)

            if i < len(self.downsamples):
                x_feat = self.downsamples[i](x_feat)

        # 4. 分割头融合
        out = self.head(features)
        out = F.interpolate(out, scale_factor=4, mode='bilinear', align_corners=False)

        if self.training:
            dehaze_out = None
            if self.use_dehaze:
                # 用第一阶段特征重建清晰图像
                dehaze_out = self.dehaze_head(features[0])
                dehaze_out = F.interpolate(dehaze_out, scale_factor=4, mode='bilinear', align_corners=False)
            return out, dehaze_out
        return out




class PhysDehazeNet(nn.Module, VMambaPretrainedMixin):
    def __init__(self, in_channels=3, embed_dim=64, dims=[96, 192, 384, 768], depths=[2, 2, 9, 2], ablation_cfg=None,
                 pretrained=None):
        super().__init__()
        self.cfg = ablation_cfg or {'USE_PHYSICS': True, 'PRIOR_TYPE': 'both', 'FUSION_MODE': 'pga'}
        self.pretrained = pretrained

        self.prior_encoder = PhysicsPriorEncoder(in_channels, embed_dim, self.cfg['PRIOR_TYPE'])
        self.prior_projs = nn.ModuleList([nn.Conv2d(embed_dim, d, 1) for d in dims])

        # ================= 核心修复：高分辨率浅层特征提取 =================
        self.feat_1x = nn.Sequential(
            nn.Conv2d(in_channels, dims[0] // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, dims[0] // 2, kernel_size=3, padding=1),
            nn.GELU()
        )
        self.feat_2x = nn.Sequential(
            nn.Conv2d(dims[0] // 2, dims[0], kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(dims[0], dims[0], kernel_size=3, padding=1),
            nn.GELU()
        )
        # =================================================================

        self.patch_embed = nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4)

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(len(dims)):
            stage = nn.ModuleList([
                PhysicsVSSBlock(dim=dims[i], fusion_mode=self.cfg['FUSION_MODE'] if self.cfg['USE_PHYSICS'] else 'none')
                for _ in range(depths[i])
            ])
            self.stages.append(stage)
            if i < len(dims) - 1:
                self.downsamples.append(nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2))

        self.decoder = nn.ModuleList()  #一共有 3 个 Sequential 模块
        # Stage 3, 2, 1 的常规解码
        for i in range(len(dims) - 1, 0, -1):
            in_ch = dims[i] * 2 if i < len(dims) - 1 else dims[i]
            out_ch = dims[i] // 2
            self.decoder.append(nn.Sequential(
                nn.Conv2d(in_ch, dims[i], 3, padding=1),
                nn.GroupNorm(8, dims[i]),
                nn.GELU(),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(dims[i], out_ch, kernel_size=3, padding=1)
                )
            ))

        # 解码到 H/2 分辨率 (对接 feat_2x)
        self.dec_0 = nn.Sequential(
            nn.Conv2d(dims[0] * 2, dims[0], 3, padding=1),
            nn.GroupNorm(8, dims[0]),
            nn.GELU(),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                # 修复点：通道应该是 dims[0] -> dims[0]
                nn.Conv2d(dims[0], dims[0], kernel_size=3, padding=1)
            )
        )

        # 解码到 H 分辨率 (对接 feat_1x)
        self.dec_up_1x = nn.Sequential(
            nn.Conv2d(dims[0] * 2, dims[0], 3, padding=1),
            nn.GroupNorm(8, dims[0]),
            nn.GELU(),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                # 修复点：通道应该是 dims[0] -> dims[0] // 2
                nn.Conv2d(dims[0], dims[0] // 2, kernel_size=3, padding=1)
            )
        )

        self.final = nn.Sequential(
            nn.Conv2d(dims[0], dims[0] // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, 3, 3, padding=1)
        )

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.apply(self._init_weights)
        if self.pretrained is not None:
            self.load_pretrained(self.pretrained)

    def forward(self, x):
        x_input = x  # 保存原始 [0, 1] 输入，用于最后的全局残差

        # 1. 物理先验提取（Dark/Bright Channel 必须基于 [0, 1] 的物理像素才有效）
        p_raw = self.prior_encoder(x) if self.cfg['USE_PHYSICS'] else None

        # 2. 【核心修复】：为 VMamba 预训练主干网络切换到 ImageNet 分布域
        x_norm = (x - self.mean) / self.std

        # 3. 浅层特征提取 (对接标准化数据)
        f_1x = self.feat_1x(x_norm)
        f_2x = self.feat_2x(f_1x)

        # 4. Backbone 深度编码
        x_feat = self.patch_embed(x_norm)  # 注意：这里以后全用 x_feat 推进
        features = []

        for i, stage in enumerate(self.stages):
            p_cond = None
            if self.cfg['USE_PHYSICS'] and p_raw is not None:
                p_cond = self.prior_projs[i](
                    F.interpolate(p_raw, size=x_feat.shape[2:], mode='bilinear', align_corners=False)
                )
            for block in stage:
                x_feat = block(x_feat, p_cond)
            features.append(x_feat)
            if i < len(self.downsamples):
                x_feat = self.downsamples[i](x_feat)

        # 5. 级联解码阶段
        for i, dec in enumerate(self.decoder):
            if i > 0:
                skip = features[len(features) - 1 - i]
                x_feat = F.interpolate(x_feat, size=skip.shape[2:], mode='bilinear', align_corners=False)
                x_feat = torch.cat([x_feat, skip], dim=1)
            x_feat = dec(x_feat)

        # 融合 H/4 Backbone 特征
        skip_0 = features[0]
        x_feat = F.interpolate(x_feat, size=skip_0.shape[2:], mode='bilinear', align_corners=False)
        x_feat = torch.cat([x_feat, skip_0], dim=1)
        x_feat = self.dec_0(x_feat)

        # 融合 H/2 浅层特征
        x_feat = F.interpolate(x_feat, size=f_2x.shape[2:], mode='bilinear', align_corners=False)
        x_feat = torch.cat([x_feat, f_2x], dim=1)
        x_feat = self.dec_up_1x(x_feat)

        # 融合 H 全分辨率细节
        x_feat = F.interpolate(x_feat, size=f_1x.shape[2:], mode='bilinear', align_corners=False)
        x_feat = torch.cat([x_feat, f_1x], dim=1)
        out = self.final(x_feat)

        # 输出拟合出来的残差 + 原图，完美回归到 [0, 1] 空间！
        return out + x_input
