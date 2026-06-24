"""
Feeder + preprocessing script to precompute per-frame adjacency matrices (A)
and save them into the existing .npz files (train_group.npz / test_group.npz).

Usage:
    python feeder_precompute_adj_and_save.py --input ./dataset/train_group.npz --output ./dataset/train_group_adj.npz --features_idx 0 1 --knn 4

Behavior:
- If the input npz already contains key 'adj', it will be skipped unless --force is given.
- Produces 'adj' stored as float32 with shape (N, T, V, V), and optionally 'adj_params'.
- Also includes an updated Feeder class that loads 'adj' from the npz and returns it
  in __getitem__ along with x, y, mask.

Assumes the original proposser produced arrays like:
    x: shape (N, C, T, V, M)  (M typically 1)
    mask (optional): shape (N, T, V) where 1 means node exists, 0 missing
    y: labels

This file contains both the preprocessing function and an example Feeder class
that will use precomputed adj if present.

"""

import numpy as np
import argparse
import os
import sys
import time
from typing import Optional, Tuple

import torch


def compute_adj_from_coords_batch(coords: np.ndarray,
                                  mask: Optional[np.ndarray] = None,
                                  sigma: Optional[float] = None,
                                  knn: Optional[int] = None,
                                  eps: float = 1e-8) -> np.ndarray:
    """
    Compute per-frame adjacency matrices for a batch of samples.

    Args:
        coords: np.ndarray, shape (N, T, V, 2) — coordinates (cx, cy) in pixel or normalized space
        mask: optional np.ndarray, shape (N, T, V), binary (1 exists, 0 missing)
        sigma: optional float. If None, sigma is set to the median sqrt(distance)
               across non-diagonal distances (global scalar).
        knn: optional int. If set, keeps only top-k edges per node (row), else keeps full dense affinities.
        eps: small const to avoid div by zero.

    Returns:
        A: np.ndarray, shape (N, T, V, V) float32
    """
    N, T, V, C = coords.shape
    assert C == 2, "coords must be (N,T,V,2)"

    # compute pairwise squared distances (vectorized)
    # coords: (N, T, V, 2)
    # expand and subtract
    coords1 = coords[..., np.newaxis, :]  # (N, T, V, 1, 2)
    coords2 = coords[..., np.newaxis, :, :]  # (N, T, 1, V, 2)
    dif = coords1 - coords2  # (N, T, V, V, 2)
    dist2 = np.sum(dif * dif, axis=-1)  # (N, T, V, V)

    # zero-out diagonal distances to avoid affecting sigma
    for v in range(V):
        dist2[:, :, v, v] = np.inf

    if sigma is None:
        # compute median sqrt(distance) across all non-inf entries
        valid = dist2[np.isfinite(dist2)]
        if valid.size == 0:
            sigma_val = 1.0
        else:
            # use sqrt of median squared distance
            sigma_val = float(np.sqrt(np.median(valid))) + eps
    else:
        sigma_val = float(sigma)

    # gaussian affinity
    A = np.exp(-dist2 / (2.0 * (sigma_val ** 2 + eps)))  # (N,T,V,V)
    # zero diag
    for v in range(V):
        A[:, :, v, v] = 0.0

    # apply mask if present
    if mask is not None:
        # mask: (N,T,V)
        m_row = mask[..., :, np.newaxis]  # (N,T,V,1)
        m_col = mask[..., :, np.newaxis, :]  # (N,T,1,V)
        m = (m_row * m_col).astype(np.float32)
        A = A * m

    # sparsify with knn if requested
    if knn is not None and 1 <= knn < V:
        A_sparse = np.zeros_like(A, dtype=A.dtype)
        # for readability and safety we loop over batch/time if V moderate
        for n in range(N):
            for t in range(T):
                row = A[n, t]  # (V,V)
                # for each node, choose top-k columns
                # note: if many zeros (masked nodes), topk will choose zeros; it's fine
                idx = np.argpartition(-row, range(min(knn, V-1)), axis=1)[:, :min(knn, V-1)]
                # idx: (V, knn)
                for i in range(V):
                    A_sparse[n, t, i, idx[i]] = row[i, idx[i]]
        A = A_sparse

    return A.astype(np.float32)


class FeederWithAdj:
    """
    Feeder that loads dataset npz and uses precomputed 'adj' if present.
    If 'adj' missing, it will compute using coords channels and optionally
    save augmented npz if `save_augmented`==True.

    __getitem__ returns (x, y, mask, adj) where adj shape is (T,V,V) for the sample.
    """
    def __init__(self, data_path: str, features_idx=(0,1), use_adj: bool = True,
                 save_augmented: bool = True, adj_knn: Optional[int] = 4,
                 adj_sigma: Optional[float] = None, verbose: bool = True):
        self.data_path = data_path
        self.features_idx = tuple(features_idx)
        self.use_adj = use_adj
        self.save_augmented = save_augmented
        self.adj_knn = adj_knn
        self.adj_sigma = adj_sigma
        self.verbose = verbose

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(self.data_path)

        # load npz (we keep keys in memory)
        with np.load(self.data_path, allow_pickle=True) as data:
            self.data = {k: data[k] for k in data.files}
        if 'x' not in self.data:
            raise KeyError("input npz must contain 'x' array")

        self.x = self.data['x']  # (N, C, T, V, M)
        self.N, self.C, self.T, self.V, self.M = self.x.shape

        # load mask if exists
        self.mask = self.data['mask'] if 'mask' in self.data else None

        # If adj exists and use_adj, keep pointer
        if self.use_adj and 'adj' in self.data:
            # adj in npz stored as (N,T,V,V)
            self.adj = self.data['adj']
            if self.verbose:
                print(f"Loaded existing adj from {self.data_path} with shape {self.adj.shape}")
        else:
            self.adj = None
            if self.use_adj and self.save_augmented:
                if self.verbose:
                    print("adj not found in npz -> computing and saving augmented npz (this may take time)...")
                self.precompute_and_save_adj()
                # reload the augmented file
                self.data = np.load(self.data_path, allow_pickle=True)
                if 'adj' in self.data:
                    self.adj = self.data['adj']
                else:
                    self.adj = None

    def precompute_and_save_adj(self):
        if self.features_idx is None or len(self.features_idx) != 2:
            raise ValueError(f"features_idx must contain exactly 2 indices, got {self.features_idx}")

        if self.x.ndim != 5:
            raise ValueError(f"Expected x with shape (N,C,T,V,M), but got {self.x.shape}")

        N, C, T, V, M = self.x.shape

        if self.verbose:
            print(f"x.shape = {self.x.shape}")
            print(f"features_idx = {self.features_idx}")

        if M != 1:
            print(f"Warning: M={M} > 1. This script currently uses slot 0 only.")

        # 关键修改：用 np.take 避免高级索引打乱维度顺序
        selected = np.take(self.x, indices=self.features_idx, axis=1)  # (N, 2, T, V, M)
        selected = selected[:, :, :, :, 0]  # (N, 2, T, V)

        if self.verbose:
            print(f"selected.shape = {selected.shape}")

        if selected.shape[1] != 2:
            raise ValueError(
                f"After selecting features_idx={self.features_idx}, got shape {selected.shape}, "
                f"but expected (N,2,T,V)."
            )

        coords = selected.transpose(0, 2, 3, 1).copy()  # (N, T, V, 2)

        if self.verbose:
            print(f"coords.shape = {coords.shape}")

        mask = self.mask if self.mask is not None else np.ones((N, T, V), dtype=np.uint8)

        start = time.time()
        adj = compute_adj_from_coords_batch(coords, mask=mask, sigma=self.adj_sigma, knn=self.adj_knn)
        dur = time.time() - start
        if self.verbose:
            print(f"Computed adj for {N} samples, T={T}, V={V} in {dur:.1f}s; adj shape={adj.shape}")

        base = os.path.splitext(self.data_path)[0]
        tmp_path = base + '_tmp.npz'

        save_dict = dict(self.data)
        save_dict['adj'] = adj
        save_dict['adj_params'] = np.array([['knn', str(self.adj_knn)], ['sigma', str(self.adj_sigma)]], dtype=object)

        if self.verbose:
            print(f"Saving augmented npz to temporary file {tmp_path} ...")
        np.savez_compressed(tmp_path, **save_dict)

        # 原地替换回输入文件名
        os.replace(tmp_path, self.data_path)

        if self.verbose:
            print(f"Updated original file with adj: {self.data_path}")




    def __len__(self):
        return self.N

    def __getitem__(self, index: int):
        # x: (N,C,T,V,M) -> returns sample
        x = self.x[index].astype(np.float32)
        y = None
        if 'y' in self.data:
            y = self.data['y'][index]
        if 'label' in self.data:
            y = self.data['label'][index]

        mask = self.mask[index] if self.mask is not None else np.ones((self.T, self.V), dtype=np.uint8)

        adj = None
        if self.adj is not None:
            adj = self.adj[index].astype(np.float32)  # (T,V,V)

        return x, y, mask, adj


def parse_args():
    parser = argparse.ArgumentParser(description='Precompute per-frame adj and save into npz')
    parser.add_argument('--input', '-i', type=str, required=True, help='input npz path')
    parser.add_argument('--output', '-o', type=str, default=None, help='optional output path; if not set, overwrite input')
    parser.add_argument('--features_idx', type=int, nargs=2, default=[0,1], help='indices of channels used as cx,cy')
    parser.add_argument('--knn', type=int, default=4, help='k for k-NN sparsify, set 0 or 1 to keep full dense')
    parser.add_argument('--sigma', type=float, default=None, help='global sigma for gaussian. If omitted median-based heuristic used')
    parser.add_argument('--force', action='store_true', help='force recompute even if adj exists')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    npz_in = args.input
    if not os.path.exists(npz_in):
        print(f"Input file not found: {npz_in}")
        sys.exit(1)

    with np.load(npz_in, allow_pickle=True) as data:
        has_adj = 'adj' in data

    if has_adj and not args.force:
        print("Adj already exists in input file. Use --force to recompute.")
        sys.exit(0)

    feeder = FeederWithAdj(npz_in, features_idx=tuple(args.features_idx), use_adj=True,
                            save_augmented=True, adj_knn=(None if args.knn<=0 else args.knn),
                            adj_sigma=args.sigma, verbose=True)
    print("Done. The input .npz has been augmented with 'adj' and overwritten (or new file written).")

    # Example of using Feeder:
    # x, y, mask, adj = feeder[0]
    # print(x.shape, adj.shape)
#python "Feeder Precompute Adj and Save.py" --input ./fish_dataset/train_group.npz --knn 4 --features_idx 0 1
#python "Feeder Precompute Adj and Save.py" --input ./fish_dataset/test_group.npz --knn 4 --features_idx 0 1
