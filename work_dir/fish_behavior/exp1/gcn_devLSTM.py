# -*- coding: utf-8 -*-
"""
Modified Model file that integrates dynamic adjacency computation into the
GCN-DevLSTM pipeline.

Changes made:
 - When calling unit_gcn_dynamic, pass per-sample/per-frame adjacency A and mask.
 - Model.forward computes per-batch dynamic adjacency from (cx,cy) coordinates
   using `dynamic_adj_from_coords_torch` (if A is not supplied by caller).
 - Robust broadcasting/expansion of A if caller supplies a static or per-sample A.

Notes:
 - This file expects `dynamic_adj_from_coords_torch` to be available under
   `utils` (or `utils.graph_utils`). If your project places it elsewhere,
   adjust the import at the top.
 - The code assumes the coordinate channels are at indices 0 and 1 (cx, cy).
   If your `features` differ, change `cx_idx, cy_idx` or expose them via
   Model.__init__.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from utils import import_class
from model.gcn_dynamic import unit_gcn_dynamic
from model.dev_layer import *

# attempt flexible import for dynamic adjacency helper
try:
    from utils import dynamic_adj_from_coords_torch
except Exception:
    try:
        from graph.fully_connected import dynamic_adj_from_coords_torch
    except Exception:
        # if not found, we still define a helpful error at runtime when used
        dynamic_adj_from_coords_torch = None

# ------------------- helpers for per-block adjacency -------------------
def _resample_coords_linear(coords, T_target):
    """
    Linearly resample coords along time axis to length T_target.
    coords: tensor (N_M, T_full, V, D)  (D=2)
    returns: (N_M, T_target, V, D)
    Uses F.interpolate on flattened channel dimension for robustness.
    """
    if coords is None:
        return None
    N_M, T_full, V, D = coords.shape
    if T_full == T_target:
        return coords
    # reshape to (N_M, C_flat, T_full)
    coords_t = coords.permute(0, 3, 2, 1).contiguous().reshape(N_M, D * V, T_full)
    # interpolate along time (last dim)
    coords_t_res = F.interpolate(coords_t, size=T_target, mode='linear', align_corners=True)
    coords_res = coords_t_res.reshape(N_M, D, V, T_target).permute(0, 3, 2, 1).contiguous()
    return coords_res

def _resample_mask_nearest(mask, T_target):
    """
    Resample mask (N_M, T_full, V) to (N_M, T_target, V) using nearest sampling.
    """
    if mask is None:
        return None
    N_M, T_full, V = mask.shape
    if T_full == T_target:
        return mask
    # treat mask as (N_M, C=V, L=T_full)
    mask_t = mask.permute(0, 2, 1).contiguous()  # (N_M, V, T_full)
    mask_t = mask_t.float()  # interpolate as float then threshold
    mask_t_res = F.interpolate(mask_t, size=T_target, mode='nearest')  # nearest keeps binary
    mask_res = mask_t_res.permute(0, 2, 1).contiguous().to(dtype=mask.dtype)
    return mask_res

def _align_A_time_best_effort(A, N_M, T_target, V, device, dtype=torch.float32):
    """
    Try to produce A_block of shape (N_M, T_target, V, V) from given A.
    Supported A shapes: (V,V), (T,V,V), (N, V, V), (N, T, V, V), (N*M, T, V, V).
    Strategy: expand dims when singleton, center-crop if time larger, pad zeros if smaller.
    """
    if A is None:
        return None
    A_t = torch.as_tensor(A, device=device, dtype=dtype)
    # normalize dims to 4
    if A_t.dim() == 2:
        A_t = A_t.unsqueeze(0).unsqueeze(0)  # (1,1,V,V)
    elif A_t.dim() == 3:
        # ambiguous: could be (T,V,V) or (N, V, V) or (N*M, V, V)
        if A_t.shape[0] == T_target:
            A_t = A_t.unsqueeze(0)  # (1, T, V, V)
        elif A_t.shape[0] == N_M:
            A_t = A_t.unsqueeze(1)  # (N_M, 1, V, V)
        else:
            # fall back to treat as (1,T,V,V)
            A_t = A_t.unsqueeze(0)
    # ensure 4-dim
    if A_t.dim() != 4:
        raise ValueError("Unable to normalize A to 4-dim for alignment.")
    aN, aT, aV, _ = A_t.shape
    # expand person dim if needed
    if aN == 1 and N_M > 1:
        A_t = A_t.expand(N_M, aT, aV, aV)
        aN = N_M
    # align time dim
    if aT == T_target:
        return A_t
    if aT == 1:
        return A_t.expand(N_M, T_target, aV, aV)
    if aT > T_target:
        start = (aT - T_target) // 2
        A_c = A_t[:, start:start + T_target, :, :].contiguous()
        if A_c.shape[0] == 1 and N_M > 1:
            return A_c.expand(N_M, T_target, aV, aV)
        return A_c
    # aT < T_target -> pad zeros
    pad = torch.zeros((aN, T_target - aT, aV, aV), device=device, dtype=A_t.dtype)
    A_p = torch.cat([A_t, pad], dim=1)
    if A_p.shape[0] == 1 and N_M > 1:
        return A_p.expand(N_M, T_target, aV, aV)
    return A_p
# ----------------------------------------------------------------------


class GCN_developRNN_basic(nn.Module):
    """
    GCN + DevLSTM block that accepts dynamic adjacency A and mask.
    The only functional change from your original implementation is that the
    GCN call now receives A and mask so unit_gcn_dynamic can use per-frame
    adjacency.
    """

    def __init__(self,
                 num_gcn_scales,
                 c_in,
                 c_out,
                 A_binary,
                 choose_model,
                 dilation,
                 stride,
                 kernel,
                 hidden_size,
                 residual=True,
                 use_sp=True,
                 ):

        super(GCN_developRNN_basic, self).__init__()
        # self.gcn = unit_gcn1(c_in, c_out, A_binary,num_gcn_scales)
        self.gcn = unit_gcn_dynamic(c_in, c_out, A_binary, num_gcn_scales)
        self.choose_model = choose_model
        param = se  # use se Lie algbera (kept from original -- expected from dev_layer)
        h_size = hidden_size
        self.out = c_out
        self.use_sp = use_sp

        self.kernel_size = kernel
        self.stride = stride

        num_branch = len(dilation)
        self.num_branch = num_branch
        self.dev_layers = nn.ModuleList()

        for i in range(self.num_branch):
            if stride == 1 and dilation[i] == 2:
                use_sp = False
                num_branch = 1

            self.dev_layers.append(dilation_dev(
                dilation=dilation[i],
                h_size=h_size,
                param=param,
                input_channel=c_out,
                kernel_size=kernel,
                stride=stride,
                return_sequence=False,
                use_sp=use_sp))

        channel_num = int(num_branch * c_out + 2 * h_size * h_size)

        if choose_model == 'LSTM':
            self.model = nn.LSTM(
                input_size=channel_num,
                hidden_size=c_out,
                num_layers=1,
                batch_first=True,
                bidirectional=False
            )
        else:
            raise NotImplementedError('model type only supports LSTM')

        self.pooling = nn.ModuleList()
        self.pooling.append(nn.Sequential(
            nn.Conv2d(c_out, c_out, kernel_size=1, padding=0),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 1), stride=(stride, 1), padding=(1, 0)),
            nn.BatchNorm2d(c_out)
        ))

        self.conv = nn.ModuleList()
        self.conv.append(nn.Sequential(nn.Conv2d(c_out, int(c_out / 2), kernel_size=1, padding=0),
                                       nn.BatchNorm2d(int(c_out / 2)),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(int(c_out / 2), int(c_out), kernel_size=(5, 1), padding=(2, 0),
                                                 stride=(stride, 1)),
                                       nn.BatchNorm2d(int(c_out))
                                       ))

        if not residual:
            self.residual = lambda x: 0
        elif (c_in == c_out) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(c_out)
            )

        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm1d(c_out)
        self.gelu = torch.nn.GELU()

    # def forward(self, x):
    def forward(self, x, A=None, mask=None):
        '''forward
        Args:
            x (torch.tensor): A batch of skeleton data, shape (B,c_in,T,V)
            A (optional): adjacency (broadcastable to (B,T,V,V) or (B,V,V) or (V,V))
            mask (optional): node presence mask with shape (B,T,V)
        Returns:
            torch.tensor: the result of one GCN-DevLSTM block, shape (B,c_out,T',V)
        '''
        N_M, C, T, V = x.shape

        x_in = x.clone()
        # pass adjacency and mask into the GCN layer
        x = self.gcn(x, A=A, mask=mask)

        for module in self.pooling:
            x_pooling = module(x)

        for module in self.conv:
            x_conv = module(x)

        x = x.permute(0, 3, 2, 1).contiguous().view(
            N_M * V, T, self.out).contiguous()

        x_dev = []
        for i in range(self.num_branch):
            x_dev.append(self.dev_layers[i](x).type_as(x))
        x_dev = torch.cat(x_dev, axis=-1)
        _, T_segments, _ = x_dev.shape

        x, _ = self.model(x_dev)
        x = self.bn(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        x = x.view(
            N_M, V, T_segments, self.out).permute(0, 3, 2, 1).contiguous()

        # --- 在执行 x_pooling + x_conv + x 之前，确保三者 time dim 一致 ---
        # x is currently shaped to (N_M, out, T_segments, V)
        # x_pooling and x_conv are shaped (N_M, out, T_pool, V) (or similar).
        # We will center-crop or pad them along time-dim to match x's T.
        def _align_time_dim(tensor, T_target):
            """
            Align tensor time dim (dim=2) to T_target by:
              - center-cropping if tensor.size(2) > T_target
              - zero-padding at end if tensor.size(2) < T_target
            tensor shape expected (N_M, C, T, V)
            """
            T_now = tensor.size(2)
            if T_now == T_target:
                return tensor
            if T_now > T_target:
                start = (T_now - T_target) // 2
                return tensor[:, :, start:start + T_target, :].contiguous()
            else:
                # pad at the end
                pad_amt = T_target - T_now
                pad_shape = (tensor.size(0), tensor.size(1), pad_amt, tensor.size(3))
                pad = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
                return torch.cat([tensor, pad], dim=2)

        # align pooling/conv outputs (already present)
        T_target = x.size(2)  # target time length (T_segments)
        try:
            x_pooling = _align_time_dim(x_pooling, T_target)
        except NameError:
            pass
        try:
            x_conv = _align_time_dim(x_conv, T_target)
        except NameError:
            pass

        # Now compute residual branch
        if not hasattr(self, 'residual') or (hasattr(self, '__call__') and self.residual is None):
            # no residual
            x_in = 0
        else:
            if hasattr(self.residual, '__iter__'):
                for module in self.residual:
                    x_in = module(x_in)
            else:
                x_in = self.residual(x_in)

        # x_in expected shape: (N_M, c_out, T_res, V) or a scalar 0
        # Align x_in to x's time dim if it's a tensor
        if isinstance(x_in, torch.Tensor):
            # ensure contiguous
            x_in = x_in.contiguous()
            # If channel dims mismatch, try to adapt channels: usually c_in == c_out handled by residual conv
            # Align along time dimension
            x_in = _align_time_dim(x_in, T_target)
        else:
            # x_in is 0 or scalar; create zero tensor of same shape as x
            x_in = torch.zeros_like(x)

        # final combine
        out = self.gelu(x + x_in)
        return out

class Model(nn.Module):
    """This class is used to build the GCN-DevLSTM model
    The forward now computes dynamic adjacency from input coords (cx,cy) if A
    is not provided. The computed adjacency has shape (N*M, T, V, V) and is
    passed down to each GCN block.
    """

    def __init__(self,
                 num_class,
                 num_point,
                 num_person,
                 num_gcn_scales,
                 graph,
                 labeling_mode,
                 choose_model,
                 hidden_size,
                 kernel_size,
                 stride,
                 dilation,
                 in_channels=3,
                 coord_channel_idx=(0, 1),
                 use_dynamic_graph=False,  # 新增：来自 config 的开关（可选）
                 graph_params=None,  # 新增：传入 graph 参数字典
                 **kwargs
                 ):

        super(Model, self).__init__()

        self.use_dynamic_graph = bool(use_dynamic_graph)
        self.graph_params = {} if graph_params is None else dict(graph_params)
        Graph = import_class(graph)
        A_binary = Graph(labeling_mode=labeling_mode).A_binary
        self.data_bn = nn.BatchNorm1d([num_person * in_channels * num_point])
        self.channels = [in_channels, 64, 64, 64, 64, 128, 128, 128, 256, 256]
        # --- 在设置 self.channels 后，插入下面代码以规范化并扩展参数列表 ---
        num_blocks = len(self.channels) - 1

        def _expand_param(p, default):
            """
            Ensure returned list has length == num_blocks.
            - if p is None -> return [default] * num_blocks
            - if p is int/tuple -> repeat it
            - if p is list shorter than num_blocks -> repeat last element to fill
            - if p is list longer -> truncate to num_blocks
            """
            if p is None:
                return [default] * num_blocks
            if isinstance(p, (int, float, tuple)):
                return [p] * num_blocks
            if not isinstance(p, list):
                # try to coerce to list
                try:
                    return list(p)[:num_blocks] + [list(p)[-1]] * max(0, num_blocks - len(list(p)))
                except Exception:
                    return [default] * num_blocks
            # p is a list
            if len(p) == num_blocks:
                return p
            if len(p) < num_blocks:
                return p + [p[-1]] * (num_blocks - len(p))
            # len(p) > num_blocks
            return p[:num_blocks]

        # normalize user-supplied lists (these names come from Model.__init__ args)
        dilation = _expand_param(dilation, [1])
        stride = _expand_param(stride, 1)
        kernel_size = _expand_param(kernel_size, 1)
        hidden_size = _expand_param(hidden_size, 64)
        # now these lists have length == num_blocks
        # Optionally you can log to verify
        print(
            f"[Model] normalized lists: num_blocks={num_blocks}, len(dilation)={len(dilation)}, len(stride)={len(stride)}, len(kernel_size)={len(kernel_size)}, len(hidden_size)={len(hidden_size)}")
        # -----------------------------------------------------------------------

        self.developRNN_blocks = nn.ModuleList()

        # store coord channel indices so user can change ordering
        self.cx_idx, self.cy_idx = coord_channel_idx
        # sanity check: ensure coord indices are within in_channels
        if not (0 <= self.cx_idx < in_channels and 0 <= self.cy_idx < in_channels):
            raise ValueError(f"coord_channel_idx {coord_channel_idx} out of range for in_channels={in_channels}")
        print(f"[Model] coord channels: cx_idx={self.cx_idx}, cy_idx={self.cy_idx}, in_channels={in_channels}")

        for i in range(len(self.channels) - 1):
            c_in = self.channels[i]
            c_out = self.channels[i + 1]
            developRNN = GCN_developRNN_basic(
                num_gcn_scales,
                c_in,
                c_out,
                A_binary,
                choose_model,
                dilation[i],
                stride[i],
                kernel_size[i],
                hidden_size[i]
            )
            self.developRNN_blocks.append(developRNN)

        self.fc = nn.Linear(c_out, num_class)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, A=None, mask=None):
        # x: (N, C, T, V, M)
        N, C, T, V, M = x.shape
        device = x.device

        # coord channel indices
        try:
            cx_idx = int(self.cx_idx)
            cy_idx = int(self.cy_idx)
        except Exception:
            cx_idx, cy_idx = 0, 1

        # extract coords: (N, T, V, 2)
        coords = x[:, [cx_idx, cy_idx], :, :, 0]  # (N, 2, T, V)
        coords = coords.permute(0, 2, 3, 1).contiguous()  # (N, T, V, 2)

        # expand to per-person samples (N*M, T, V, 2)
        coords_NM = coords.repeat_interleave(M, dim=0).to(device=device, dtype=torch.float32)

        # prepare mask per-person if provided
        mask_NM = None
        if mask is not None:
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)  # (N, T, V)
            mask_NM = mask_t.repeat_interleave(M, dim=0)  # (N*M, T, V)

        # sanitize user-supplied A for later alignment (if any)
        A_user = None
        if A is not None:
            A_user = torch.as_tensor(A, device=device, dtype=torch.float32)

        # Preprocess data_bn and reshape once (original input -> model-internal layout)
        # x: (N, C, T, V, M) -> (N, M*V*C, T) -> BN -> (N*M, C, T, V)
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N, M * V * C, T)
        x = self.data_bn(x)
        x = x.view(N * M, V, C, T).permute(0, 2, 3, 1).contiguous()
        # now x: (N*M, C, T, V)

        # Prepare graph params (use defaults if not provided)
        gp = getattr(self, 'graph_params', {}) if hasattr(self, 'graph_params') else {}
        method = gp.get('method', 'gaussian')
        knn = gp.get('knn', 8)
        sigma = gp.get('sigma', None)
        thresh = gp.get('thresh', None)
        self_conn = gp.get('self_connection', False)
        # builder_normalize: if you want builder to normalize A; by default we let GCN layer normalize
        builder_normalize = gp.get('normalize', None)

        # caching structures: map T_block -> (A_block, mask_block)
        A_cache = {}
        mask_cache = {}

        coords_full = coords_NM
        mask_full = mask_NM
        T_full = coords_full.shape[1]

        num_blocks = len(self.channels) - 1
        for i in range(num_blocks):
            # current input time length for this block
            T_block = x.shape[2]  # (N*M, C, T_block, V)

            # check cache
            if T_block in A_cache:
                A_block = A_cache[T_block]
                mask_block = mask_cache.get(T_block, None)
            else:
                # build coords_block and mask_block for this T_block
                if T_block == T_full:
                    coords_block = coords_full
                    mask_block = mask_full
                    if mask_block is not None:
                        mask_block = mask_block.bool()
                else:
                    coords_block = _resample_coords_linear(coords_full, T_block)
                    mask_block = None if mask_full is None else _resample_mask_nearest(mask_full, T_block)
                    if mask_block is not None:
                        mask_block = mask_block.bool()

                # compute/align adjacency for this T_block
                if A_user is not None:
                    A_block = _align_A_time_best_effort(A_user, N * M, T_block, V, device)
                else:
                    if dynamic_adj_from_coords_torch is None:
                        raise RuntimeError('dynamic_adj_from_coords_torch not found.')
                    A_block = dynamic_adj_from_coords_torch(
                        coords_block,
                        mask=mask_block,
                        method=method,
                        sigma=sigma,
                        knn=knn,
                        thresh=thresh,
                        normalize=builder_normalize,
                        self_connection=self_conn,
                        device=device
                    )

                # cache for reuse
                A_cache[T_block] = A_block
                mask_cache[T_block] = mask_block

            # call block with per-block A and mask
            x = self.developRNN_blocks[i](x, A=A_block, mask=mask_block)

        # after all blocks, x shape is (N*M, C_out, T_final, V)
        out = x
        out_channels = out.size(1)
        # aggregate spatial & people dims
        out = out.view(N, M, out_channels, -1)
        out = out.mean(3)  # average over time*V
        out = out.mean(1)  # average over people M
        out = self.fc(out)

        return out

