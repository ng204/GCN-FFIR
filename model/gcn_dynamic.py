# model/gcn_dynamic.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class unit_gcn_dynamic(nn.Module):
    """
    Simple dynamic spatial GCN that supports per-frame adjacency matrices.
    - x: (N_M, C_in, T, V)
    - A: can be
        * None -> fallback to learned static adjacency (identity)
        * tensor (V, V) -> broadcast to (N_M, T, V, V)
        * tensor (N_M, T, V, V) -> per-sample, per-frame adjacency
        * tensor (N_M, V, V) -> broadcast across T
    Produces: (N_M, C_out, T, V)
    This is a minimal, easy-to-reason GCN: H = A_norm @ (X @ W)
    """
    def __init__(self, in_channels, out_channels, A_binary=None, num_scales=1, bias=True):
        super(unit_gcn_dynamic, self).__init__()
        self.in_c = in_channels
        self.out_c = out_channels
        # simple linear projection (channel transform)
        self.fc = nn.Linear(in_channels, out_channels, bias=bias)
        # optionally keep a default static adjacency (if provided) as fallback
        if A_binary is None:
            self.register_buffer('A_static', torch.eye(1))  # placeholder
            self.has_A_static = False
        else:
            A_binary = torch.tensor(A_binary, dtype=torch.float32)
            self.register_buffer('A_static', A_binary)
            self.has_A_static = True

    def forward(self, x, A=None, mask=None):
        # x: (N_M, C_in, T, V)
        N_M, C, T, V = x.shape
        # project channels
        # rearrange: (N_M, T, V, C)
        x_t = x.permute(0, 2, 3, 1).contiguous()
        x_proj = self.fc(x_t)  # (N_M, T, V, C_out)

        # prepare adjacency A_eff of shape (N_M, T, V, V)
        if A is None:
            if self.has_A_static:
                A_eff = self.A_static  # (V,V) or (K,V,V)
            else:
                # fallback to identity
                A_eff = torch.eye(V, device=x.device, dtype=x.dtype)
        else:
            A_eff = A

        # normalize & broadcast A_eff
        # allow A to be (V,V), (N_M, V, V), (N_M, T, V, V)
        if A_eff.dim() == 2:
            A_eff = A_eff.unsqueeze(0).unsqueeze(0)  # (1,1,V,V)
        elif A_eff.dim() == 3:
            # (N_M, V, V) -> (N_M,1,V,V)
            A_eff = A_eff.unsqueeze(1)
        elif A_eff.dim() == 4:
            # assume (N_M, T, V, V)
            pass
        else:
            raise ValueError("A must have dim 2,3 or 4")

        # broadcast to (N_M, T, V, V)
        if A_eff.size(0) == 1 and A_eff.size(1) == 1:
            A_eff = A_eff.expand(N_M, T, V, V)
        elif A_eff.size(0) == N_M and A_eff.size(1) == 1:
            A_eff = A_eff.expand(N_M, T, V, V)
        elif A_eff.size(0) == N_M and A_eff.size(1) == T:
            pass
        else:
            # try broadcast if possible
            A_eff = A_eff.expand(N_M, T, V, V)

        # Optionally apply mask to adjacency (zero out rows/cols of missing nodes)
        if mask is not None:
            # mask : (N_M, T, V) binary: 1 exists, 0 missing
            m = mask.unsqueeze(-1) * mask.unsqueeze(-2)  # (N_M,T,V,V)
            A_eff = A_eff * m

        # normalize rows: A_norm = D^{-1} A
        eps = 1e-6
        deg = A_eff.sum(-1, keepdim=True)  # (N_M,T,V,1)
        deg_inv = 1.0 / (deg + eps)
        A_norm = A_eff * deg_inv  # row-normalize

        # graph conv: out_ntvc = einsum('ntij,ntjc->ntic')
        out = torch.einsum('ntij,ntjc->ntic', A_norm, x_proj)
        # permute to (N_M, C_out, T, V)
        out = out.permute(0, 3, 1, 2).contiguous()
        return out
