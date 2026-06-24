# check_with_feeder.py
import torch
import numpy as np
from feeders.feeder import Feeder

NPZ_PATH = 'fish_dataset/train_group.npz'  # 修改为实际路径

ds = Feeder(NPZ_PATH, split='train', debug=False, center='none')
print("Dataset length:", len(ds))
print("Dataset has mask attribute:", hasattr(ds, 'mask') and ds.mask is not None)
if hasattr(ds, 'mask') and ds.mask is not None:
    print("ds.mask.shape:", ds.mask.shape, "dtype:", ds.mask.dtype)

# inspect first sample
data0, label0, idx0 = ds[0]
print("sample 0 shapes:")
print(" data0.shape (C,T,V,M):", data0.shape)
print(" label0:", label0, "index:", idx0)

# verify that mask aligns with data0
if ds.mask is not None:
    mask0 = ds.mask[idx0]  # (T, V)
    print(" mask0.shape (T,V):", mask0.shape)
    # quick consistency check: frames with any node present
    valid_frames = (mask0.sum(axis=1) > 0).sum()
    print(" valid frames (mask):", int(valid_frames), "/", mask0.shape[0])

# check coordinate channel indices in data0
# assume data0 channels are [cx,cy,...]
C = data0.shape[0]
print("channel count C =", C)
print("first frame, first node coords (per channel):")
print(data0[:,0,0,0])  # prints vector of channel values for T=0, V=0, M=0
