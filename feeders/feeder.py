import sys
sys.path.extend(['../'])
import numpy as _np
import torch
import numpy as np
from torch.utils.data import Dataset

# 假定你的项目里有 feeders/tools.py（包含 valid_crop_resize, random_rot 等）
from feeders import tools


class Feeder(Dataset):
    """
    Feeder for the proposser_modified dataset format.

    支持的数据格式（npz）：
      1) 新格式（来自 proposser_modified.py 保存的文件）:
         - keys: 'x' (N, C, T, V, 1), 'mask' (N, T, V), 'y' (N, num_classes) or 'y_int'
         该文件通常分别为 train_group.npz / test_group.npz
      2) 旧格式（某些实现用到）:
         - keys: 'x_train' / 'x_test', 'y_train' / 'y_test'
         若使用这种文件，设 split='train' 或 'test'。
    输出 data shape: (N, C, T, V, M)

    新增可配置项：
      - center: 'first'|'frame'|'none'，用于减去帧中心或第一个节点（用于把节点转换到局部坐标）
      - use_mask_for_length: 当 True 时利用 mask 判断每个样本的有效帧数
    """

    def __init__(self, data_path, split='train', p_interval=1,
                 random_choose=False, random_shift=False,
                 random_move=False, random_rot=False,
                 window_size=-1, normalization=False, debug=False,
                 use_mmap=False, bone=False, vel=False,
                 random_miss=False, center='frame', use_mask_for_length=True):
        self.debug = debug
        self.data_path = data_path
        self.split = split
        self.random_choose = random_choose
        self.random_shift = random_shift
        self.random_move = random_move
        self.window_size = window_size
        self.normalization = normalization
        self.use_mmap = use_mmap
        if isinstance(p_interval, (int, float)):
            # single scalar -> make it a single-element list
            self.p_interval = [int(p_interval)]
        elif isinstance(p_interval, (list, tuple, _np.ndarray)):
            # copy to list of ints
            self.p_interval = [int(x) for x in p_interval]
        else:
            # try to coerce any iterable; fallback to [1]
            try:
                self.p_interval = [int(x) for x in list(p_interval)]
            except Exception:
                self.p_interval = [1]
        self.random_rot = random_rot
        self.bone = bone
        self.vel = vel
        self.random_miss = random_miss
        self.center = center
        self.use_mask_for_length = use_mask_for_length

        self.load_data()
        if normalization:
            self.get_mean_map()

    def load_data(self):
        """
        Load npz and unify into attributes:
          self.data -> (N, C, T, V, M)
          self.mask -> (N, T, V)  (optional, may be None)
          self.label -> (N,) int labels
          self.sample_name -> list of names
        """
        npz = np.load(self.data_path, allow_pickle=True)

        # detect new-style single-file with 'x' key
        if 'x' in npz:
            X = npz['x']  # expected shape (N, C, T, V, M=1)
            # try mask and labels
            mask = npz['mask'] if 'mask' in npz else None
            # labels may be one-hot 'y' or integer 'y_int'
            if 'y_int' in npz:
                y_int = np.array(npz['y_int'])
            elif 'y' in npz:
                y_arr = np.array(npz['y'])
                # if one-hot convert to int
                if y_arr.ndim == 2:
                    y_int = np.argmax(y_arr, axis=1)
                else:
                    y_int = np.array(y_arr).flatten()
            else:
                y_int = np.zeros((X.shape[0],), dtype=np.int64)

            self.data = X.astype(np.float32)
            self.mask = mask if mask is None else mask.astype(np.uint8)
            self.label = y_int.astype(np.int64)
            self.sample_name = [f'{self.split}_{i}' for i in range(self.data.shape[0])]

        # legacy: separate x_train / x_test in single file
        elif f'x_{self.split}' in npz or f'x_{self.split}' in npz:
            key_x = f'x_{self.split}'
            key_y = f'y_{self.split}'
            X = npz[key_x]
            Y = npz[key_y]
            # older formats might store x as (N, T, V, C) or other
            self.data = np.array(X, dtype=np.float32)
            # convert labels (one-hot or int)
            Y = np.array(Y)
            if Y.ndim == 2:
                self.label = np.argmax(Y, axis=1)
            else:
                self.label = Y.flatten().astype(np.int64)
            self.mask = None
            self.sample_name = [f'{self.split}_{i}' for i in range(self.data.shape[0])]

        else:
            # try keys like 'x_train'/'x_test' (no prefix)
            if 'x_train' in npz and 'x_test' in npz:
                key_x = 'x_train' if self.split == 'train' else 'x_test'
                key_y = 'y_train' if self.split == 'train' else 'y_test'
                X = npz[key_x]
                Y = npz[key_y]
                self.data = np.array(X, dtype=np.float32)
                Y = np.array(Y)
                if Y.ndim == 2:
                    self.label = np.argmax(Y, axis=1)
                else:
                    self.label = Y.flatten().astype(np.int64)
                self.mask = None
                self.sample_name = [f'{self.split}_{i}' for i in range(self.data.shape[0])]
            else:
                raise RuntimeError(f'Unrecognized npz format in {self.data_path}. Found keys: {list(npz.keys())}')

        # ensure data shape is (N, C, T, V, M)
        # common case from proposser_modified: (N, C, T, V, 1) already correct
        if self.data.ndim == 5:
            # already (N, C, T, V, M)
            pass
        elif self.data.ndim == 4:
            # possible shapes: (N, T, C, V) or (N, C, T, V)
            N, a, b, c = self.data.shape
            # try to guess: if 'C' small (<=6) assume (N, C, T, V)
            if a <= 6:
                # (N, C, T, V) -> add M dim
                self.data = self.data.reshape((N, a, b, c, 1))
            else:
                # fallback assume (N, T, V, C) -> transpose to (N, C, T, V, 1)
                self.data = self.data.transpose(0, 3, 1, 2).reshape((N, c, a, b, 1))
        else:
            raise RuntimeError(f'Unsupported data ndim={self.data.ndim} for file {self.data_path}')

        # sanity dtypes
        self.data = self.data.astype(np.float32)
        # ensure mask dtype is uint8 (0/1) for robust collation
        if hasattr(self, 'mask') and self.mask is not None:
            self.mask = np.array(self.mask, dtype=np.uint8)

        # debug truncation
        if self.debug:
            keep = min(100, len(self.label))
            self.data = self.data[:keep]
            if self.mask is not None:
                self.mask = self.mask[:keep]
            self.label = self.label[:keep]
            self.sample_name = self.sample_name[:keep]

    def get_mean_map(self):
        """
        Compute channel mean/std across dataset. Result shapes compatible with typical pipeline.
        """
        data = self.data
        N, C, T, V, M = data.shape
        # mean_map shape (C,1,V,1)
        self.mean_map = data.mean(axis=2, keepdims=True).mean(axis=4, keepdims=True).mean(axis=0)
        self.std_map = data.transpose((0, 2, 4, 1, 3)).reshape((N * T * M, C * V)).std(axis=0).reshape((C, 1, V, 1))

    def __len__(self):
        return len(self.label)

    def __iter__(self):
        return self

    def _get_valid_frame_num(self, data_numpy, mask=None):
        # data_numpy shape: (C, T, V, M)
        if mask is not None:
            # mask shape expected (T, V) or (N, T, V) external; caller will pass per-sample mask
            # if mask per sample shape (T, V)
            if mask.ndim == 2:
                return int((mask.sum(axis=1) > 0).sum())
            else:
                return int((mask.sum(axis=2) > 0).sum())
        # fallback: count frames where any coordinate non-zero
        nonzeros_per_frame = (np.abs(data_numpy).sum(axis=(0, 2, 3)) != 0)
        return int(nonzeros_per_frame.sum())

    def __getitem__(self, index):
        """
        Return:
          data_numpy: (C, T, V, M)
          label: int
          index: sample index
        Post-processing follows similar steps to original feeder to be compatible with model expects.
        """
        data_numpy = self.data[index]  # (C, T, V, M)
        label = int(self.label[index])

        # convert to numpy in case it's memmap
        data_numpy = np.array(data_numpy, dtype=np.float32)

        # determine valid frame count using mask if available
        per_sample_mask = None
        if self.mask is not None:
            per_sample_mask = self.mask[index]  # (T, V)

        valid_frame_num = self._get_valid_frame_num(data_numpy, per_sample_mask)

        # crop/resize to window using tools helper used in project
        data_numpy = tools.valid_crop_resize(data_numpy, valid_frame_num, self.p_interval, self.window_size)
        # --- start: synchronize per_sample_mask with data_numpy's time length ---
        # data_numpy shape: (C, T_new, V, M)
        T_new = data_numpy.shape[1]

        if per_sample_mask is not None:
            mask_arr = np.array(per_sample_mask)  # (T_orig, V) or (T_orig, V) dtype uint8/bool
            # if mask has leading dimensions (e.g., (N,T,V)), ensure 2D (T,V)
            if mask_arr.ndim == 3:
                # unlikely here because per_sample_mask should be (T,V) for a single sample,
                # but handle defensively by taking first element
                mask_arr = mask_arr[0]

            T_mask = mask_arr.shape[0]
            V_mask = mask_arr.shape[1]

            # if number of joints differs (V vs mask), try to align on min V
            if V_mask != data_numpy.shape[2]:
                # if mask has more or fewer joints, crop/pad columns accordingly
                V_new = data_numpy.shape[2]
                if V_mask > V_new:
                    mask_arr = mask_arr[:, :V_new]
                else:
                    pad_cols = np.zeros((T_mask, V_new - V_mask), dtype=mask_arr.dtype)
                    mask_arr = np.concatenate([mask_arr, pad_cols], axis=1)

            # now align time dimension
            if T_mask > T_new:
                # trim trailing frames
                mask_arr = mask_arr[:T_new, :]
            elif T_mask < T_new:
                # pad with zeros (missing nodes) at the end
                pad = np.zeros((T_new - T_mask, mask_arr.shape[1]), dtype=mask_arr.dtype)
                mask_arr = np.concatenate([mask_arr, pad], axis=0)

            per_sample_mask = mask_arr.astype(np.uint8)
        # --- end: synchronize per_sample_mask with data_numpy's time length ---

        # optional random rotation
        if self.random_rot:
            data_numpy = tools.random_rot(data_numpy)

        # center normalization: choose a reference node or frame centroid
        # data_numpy shape: (C, T, V, M)
        if self.center == 'frame':
            # subtract per-frame mean over visible nodes (use channel dims too)
            C, T, V, M = data_numpy.shape
            # compute frame-wise centroid (mean over V and M)
            centroid = data_numpy.mean(axis=(2, 3), keepdims=True)  # (C, T, 1, 1)
            data_numpy = data_numpy - centroid
        elif self.center == 'first':
            # subtract coordinates of node 0 (first node) as 'spine' proxy if exists
            if data_numpy.shape[2] >= 1:
                ref = data_numpy[:, :, 0:1, :]  # (C, T, 1, M)
                data_numpy = data_numpy - ref
                # keep a record of trajectory in node 0 slot (mimic original code storing trajectory)
                # but here we won't specially store; if desired, user can keep it externally
        else:
            # 'none' do nothing
            pass

        # bone transform (compute edge vectors) - if requested.
        if self.bone:
            # NOTE: for fish there is no predefined ntu_pairs. User should define edges if needed.
            try:
                from .bone_pairs import ntu_pairs  # might not exist
                bone_data_numpy = np.zeros_like(data_numpy)
                for v1, v2 in ntu_pairs:
                    # ensure indices in range
                    if v1-1 < data_numpy.shape[2] and v2-1 < data_numpy.shape[2]:
                        bone_data_numpy[:, :, v1 - 1] = data_numpy[:, :, v1 - 1] - data_numpy[:, :, v2 - 1]
                data_numpy = bone_data_numpy
            except Exception:
                # if no bone_pairs provided, fallback to identity
                pass

        # velocity option (temporal difference)
        if self.vel:
            data_numpy[:, :-1, :, :] = data_numpy[:, 1:, :, :] - data_numpy[:, :-1, :, :]
            data_numpy[:, -1, :, :] = 0

        # random missing frames robustness (keeps behavior from original feeder)
        if self.random_miss:
            miss_num = 0
            channels, origin_t, num_joint, num_people = np.shape(data_numpy)
            t_index = np.arange(origin_t)
            if miss_num > 0:
                filter = np.random.choice(t_index, size=miss_num, replace=False)
                indices = np.argwhere(np.isin(t_index, filter))
                valid_t_index = np.delete(t_index, indices)
                data_tmp = data_numpy[:, valid_t_index, :, :].transpose(3, 1, 2, 0)  # M,valid_T,V,C
                data_rescaled = np.zeros((num_people, origin_t, num_joint, channels))
                import cv2
                for i in range(num_people):
                    data_rescaled[i] = cv2.resize(data_tmp[i], (num_joint, origin_t), interpolation=cv2.INTER_LINEAR)
                data_numpy = data_rescaled.transpose(3, 1, 2, 0)

        #return data_numpy, label, index
        # 返回 data, mask, label, index
        # per_sample_mask 在函数中已有（用于计算 valid_frame_num），如果不存在则为 None
        return data_numpy, per_sample_mask, label, index

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:] for i, l in enumerate(self.label)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)


def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod
