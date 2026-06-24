import torch

EPS = 1e-6

def dynamic_adj_from_coords_torch(coords,      # tensor (B, T, V, 2) or (T, V, 2) or (V, 2)
                                  mask=None,   # None or tensor same leading dims (B,T,V) or (T,V) bool/int (1=present)
                                  method='gaussian',
                                  sigma=None,  # None -> compute per-frame median
                                  knn=None,    # int or None
                                  thresh=None, # float or None
                                  normalize='symmetric',  # 'symmetric'|'row'|None
                                  self_connection=False,
                                  device=None):
    """
    Returns adjacency:
      - if coords (B,T,V,2) -> (B,T,V,V) tensor
      - if coords (T,V,2) -> (T,V,V)
      - if coords (V,2) -> (V,V)
    """
    x = torch.as_tensor(coords)
    orig_dim = x.dim()
    own_device = device if device is not None else x.device

    # normalize shapes to (B,T,V,2)
    if x.dim() == 2:  # (V,2)
        x = x.unsqueeze(0).unsqueeze(0)  # (1,1,V,2)
    elif x.dim() == 3:  # (T,V,2)
        x = x.unsqueeze(0)  # (1,T,V,2)

    B, T, V, D = x.shape
    x = x.to(own_device)

    if mask is None:
        mask_t = torch.ones((B, T, V), dtype=torch.bool, device=own_device)
    else:
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=own_device)
        if mask_t.dim() == 2:  # (T,V)
            mask_t = mask_t.unsqueeze(0).expand(B, -1, -1)
        elif mask_t.dim() == 3:  # (B,T,V)
            pass
        else:
            raise ValueError("mask must be (T,V) or (B,T,V)")

    # compute pairwise distances: use broadcasting
    # x: (B,T,V,2) -> (B,T,V,1,2) - (B,T,1,V,2) -> (B,T,V,V,2)
    x_i = x.unsqueeze(3)  # (B,T,V,1,2)
    x_j = x.unsqueeze(2)  # (B,T,1,V,2)
    diff = x_i - x_j
    dist = torch.norm(diff, dim=-1)  # (B,T,V,V)

    # mask out absent nodes by setting distances large
    node_present = mask_t.to(own_device)  # (B,T,V)
    node_present_i = node_present.unsqueeze(3)  # (B,T,V,1)
    node_present_j = node_present.unsqueeze(2)  # (B,T,1,V)
    present_pair = node_present_i & node_present_j  # (B,T,V,V)

    INF = 1e6
    dist_masked = dist.clone()
    dist_masked[~present_pair] = INF

    # compute sigma per frame if not provided
    if sigma is None:
        # median of upper triangle distances excluding inf and zeros on diagonal
        # flatten (B,T,V*V) and compute median (this includes symmetric duplicates)
        flat = dist_masked.view(B, T, -1)  # (B,T,V*V)
        # replace INF with large but finite for median computation:
        flat = torch.where(flat >= INF, torch.tensor(float('nan'), device=own_device), flat)
        # compute nanmedian via torch.nanmedian (PyTorch >=1.8). Fallback if unavailable.
        try:
            sigma_frame = torch.nanmedian(flat, dim=2).values  # (B,T)
        except Exception:
            # fallback: replace nan with 0, then take median of positive elements
            flat2 = torch.where(torch.isnan(flat), torch.tensor(0.0, device=own_device), flat)
            sigma_frame = flat2.median(dim=2).values
        # ensure non-zero
        sigma_frame = torch.where(sigma_frame <= 0, torch.ones_like(sigma_frame), sigma_frame)
        # expand to shape (B,T,1,1)
        sigma_frame = sigma_frame.unsqueeze(-1).unsqueeze(-1)
    else:
        # scalar or tensor per-frame
        if isinstance(sigma, (int, float)):
            sigma_frame = torch.tensor(float(sigma), device=own_device).view(1,1,1,1).expand(B, T, 1, 1)
        else:
            sigma_frame = torch.as_tensor(sigma, device=own_device)
            if sigma_frame.dim() == 2:  # (B,T)
                sigma_frame = sigma_frame.unsqueeze(-1).unsqueeze(-1)
            elif sigma_frame.dim() == 1:  # (T,)
                sigma_frame = sigma_frame.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(B, -1, -1, -1)
            else:
                sigma_frame = sigma_frame.unsqueeze(-1).unsqueeze(-1)

    # compute weight matrix
    if method == 'gaussian':
        W = torch.exp(-(dist_masked ** 2) / (2.0 * (sigma_frame ** 2 + EPS)))
    elif method == 'inverse':
        W = 1.0 / (dist_masked + EPS)
    else:
        raise ValueError("Unsupported method")

    # set weights to zero where pair not present or dist==INF
    W[~present_pair] = 0.0
    if not self_connection:
        diag_idx = torch.arange(V, device=own_device)
        W[:, :, diag_idx, diag_idx] = 0.0

    # apply knn mask if requested (sparsify)
    if knn is not None and knn > 0:
        # we want k nearest excluding self: use topk on negative dist (smallest)
        # set self to INF to exclude
        dist_knn = dist_masked.clone()
        # ensure self excluded by setting diagonal to INF
        diag_idx = torch.arange(V, device=own_device)
        dist_knn[:, :, diag_idx, diag_idx] = INF
        # topk smallest: use torch.topk with largest=False (PyTorch >=1.8)
        # but topk returns largest by default; use largest=False
        try:
            _, inds = torch.topk(dist_knn, k=knn, dim=-1, largest=False)
        except TypeError:
            # older torch may not support largest arg; emulate by sorting
            inds = torch.argsort(dist_knn, dim=-1)[:, :, :knn]
        # build knn mask
        knn_mask = torch.zeros_like(W, dtype=torch.bool)
        # inds shape (B,T,V,k)
        B_, T_, V_, k_ = inds.shape
        # scatter
        range_b = torch.arange(B_, device=own_device)[:,None,None,None]
        range_t = torch.arange(T_, device=own_device)[None,:,None,None]
        range_v = torch.arange(V_, device=own_device)[None,None,:,None]
        knn_mask[range_b, range_t, range_v, inds] = True
        # symmetrize
        knn_mask = knn_mask | knn_mask.transpose(2,3)
        W = W * knn_mask.float()

    # apply threshold mask if provided
    if thresh is not None:
        W = W * (dist <= thresh).float()

    # normalization
    if normalize == 'row':
        row_sum = W.sum(dim=-1, keepdim=True)
        row_sum[row_sum == 0] = 1.0
        W = W / row_sum
    elif normalize == 'symmetric':
        # D^{-1/2} W D^{-1/2}
        deg = W.sum(dim=-1)  # (B,T,V)
        deg_inv_sqrt = torch.pow(deg + EPS, -0.5)
        deg_inv_sqrt = deg_inv_sqrt.unsqueeze(-1)  # (B,T,V,1)
        W = deg_inv_sqrt * W * deg_inv_sqrt.transpose(2,3)
        # ensure NaNs become zero
        W = torch.nan_to_num(W, nan=0.0, posinf=0.0, neginf=0.0)
    elif normalize is None:
        pass
    else:
        raise ValueError("normalize must be 'row','symmetric', or None")

    # collapse batch dims if originally small
    if orig_dim == 2:
        return W[0,0]  # (V,V)
    if orig_dim == 3:
        return W[0]    # (T,V,V)
    return W  # (B,T,V,V)
