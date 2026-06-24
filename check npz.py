# check_data_npz.py
import numpy as np
import json
from pathlib import Path

DATA_DIR = Path('fish_dataset')  # 修改为你的 out_dir 路径
TRAIN_NPZ = DATA_DIR / 'train_group.npz'
TEST_NPZ  = DATA_DIR / 'test_group.npz'
TRAIN_META = DATA_DIR / 'train_meta.json'

def check_npz(npz_path):
    print(f"=== {npz_path} ===")
    npz = np.load(npz_path, allow_pickle=True)
    print("keys:", npz.files)
    if 'x' in npz:
        x = npz['x']
        print("x.shape:", x.shape, "dtype:", x.dtype)
        # expected (N, C, T, V, M)
        if x.ndim not in (4,5):
            print("  -> 警告: x 维度看起来不常见，请检查")
    else:
        print("  -> 未找到键 'x'")

    if 'mask' in npz:
        mask = npz['mask']
        print("mask.shape:", mask.shape, "dtype:", mask.dtype)
    else:
        print("  -> 未找到键 'mask'。Feeder 需要 mask 才能可靠计算有效帧数。")

    # labels
    if 'y_int' in npz:
        print("y_int shape:", npz['y_int'].shape)
    elif 'y' in npz:
        print("y (one-hot or ints) shape:", npz['y'].shape)

def check_meta(meta_path):
    print(f"=== {meta_path} ===")
    with open(meta_path, 'r') as fr:
        meta = json.load(fr)
    print("meta entries:", len(meta))
    if len(meta) > 0:
        first = meta[0]
        print("first entry keys:", list(first.keys()))
        print("features field (per-video):", first.get('features'))
        print("normalize_coords:", first.get('normalize_coords'))
        print("normalize_sizes:", first.get('normalize_sizes'))

if __name__ == '__main__':
    if TRAIN_NPZ.exists():
        check_npz(TRAIN_NPZ)
    else:
        print("train_group.npz 不存在:", TRAIN_NPZ)

    if TEST_NPZ.exists():
        check_npz(TEST_NPZ)

    if TRAIN_META.exists():
        check_meta(TRAIN_META)
    else:
        print("train_meta.json 不存在:", TRAIN_META)
