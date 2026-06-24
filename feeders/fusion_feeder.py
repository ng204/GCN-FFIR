import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
from transforms import build_transform

from transforms import *


class VideoRecord(object):
    def __init__(self, row):
        self._data = row

    @property
    def path(self):
        return self._data[0]

    @property
    def num_frames(self):
        return int(self._data[1])

    @property
    def label(self):
        return int(self._data[2])


class Feeder(Dataset):
    """
    融合版 Feeder：
      - RGB 图像从 list_file + rgb_root 读取
      - 图结构数据从 npz 读取
    返回：
      rgb_data   : 由 transform 处理后的 RGB 输入
      graph_data : (C, T, V, M)
      mask       : (T, V)
      label      : int
      index      : int
    """

    def __init__(self,
                 rgb_root,
                 list_file,
                 graph_npz_path,
                 num_segments=3,
                 new_length=1,
                 modality='RGB',
                 image_tmpl='img_{:05d}.jpg',
                 transform=None,
                 force_grayscale=False,
                 random_shift=True,
                 test_mode=False,
                 p_interval=1,
                 random_choose=False,
                 random_move=False,
                 random_rot=False,
                 window_size=-1,
                 normalization=False,
                 debug=False,
                 use_mmap=False,
                 bone=False,
                 vel=False,
                 random_miss=False,
                 center='frame',
                 use_mask_for_length=True):

        self.rgb_root = rgb_root
        self.list_file = list_file
        self.graph_npz_path = graph_npz_path

        self.num_segments = num_segments
        self.new_length = new_length
        self.modality = modality
        self.image_tmpl = image_tmpl
        self.random_shift = random_shift
        self.test_mode = test_mode
        self.force_grayscale = force_grayscale
        self.split = 'test' if test_mode else 'train'

        self.debug = debug
        self.use_mmap = use_mmap
        self.random_choose = random_choose
        self.random_move = random_move
        self.window_size = window_size
        self.normalization = normalization

        if isinstance(p_interval, (int, float)):
            self.p_interval = [int(p_interval)]
        elif isinstance(p_interval, (list, tuple, np.ndarray)):
            self.p_interval = [int(x) for x in p_interval]
        else:
            try:
                self.p_interval = [int(x) for x in list(p_interval)]
            except Exception:
                self.p_interval = [1]
        if transform is None:
            self.transform = build_transform(
                is_train=not test_mode,
                input_size=224,  # 这里按你的 TSN 输入大小
                num_segments=num_segments,
                is_flow=False
            )
        else:
            self.transform = transform

        self.random_rot = random_rot
        self.bone = bone
        self.vel = vel
        self.random_miss = random_miss
        self.center = center
        self.use_mask_for_length = use_mask_for_length

        self._parse_list()
        self._load_graph_npz()

    def _parse_list(self):
        self.video_list = []
        with open(self.list_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = line.split(maxsplit=2)
                if len(row) != 3:
                    raise ValueError(f'Bad line in list_file: {line}')
                self.video_list.append(VideoRecord(row))


    def _load_graph_npz(self):
        npz = np.load(self.graph_npz_path, allow_pickle=True)

        if 'x' in npz:
            X = npz['x']
            self.graph_data = X.astype(np.float32)
            self.graph_mask = npz['mask'].astype(np.uint8) if 'mask' in npz else None

            if 'y_int' in npz:
                self.graph_label = np.array(npz['y_int']).astype(np.int64)
            elif 'y' in npz:
                y_arr = np.array(npz['y'])
                self.graph_label = np.argmax(y_arr, axis=1).astype(np.int64) if y_arr.ndim == 2 else y_arr.astype(np.int64)
            else:
                self.graph_label = None

            if 'video_id' in npz:
                self.graph_ids = np.array(npz['video_id']).astype(str).tolist()
            elif 'sample_name' in npz:
                self.graph_ids = np.array(npz['sample_name']).astype(str).tolist()
            else:
                self.graph_ids = [str(i) for i in range(len(self.graph_data))]

        elif 'x_train' in npz and 'x_test' in npz:
            key_x = 'x_train' if self.split == 'train' else 'x_test'
            key_y = 'y_train' if self.split == 'train' else 'y_test'
            self.graph_data = np.array(npz[key_x], dtype=np.float32)

            Y = np.array(npz[key_y])
            self.graph_label = np.argmax(Y, axis=1).astype(np.int64) if Y.ndim == 2 else Y.flatten().astype(np.int64)
            self.graph_mask = None
            self.graph_ids = [str(i) for i in range(len(self.graph_data))]

        else:
            raise RuntimeError(f'Unrecognized npz format in {self.graph_npz_path}. Found keys: {list(npz.keys())}')

        self.graph_id2idx = {k: i for i, k in enumerate(self.graph_ids)}

        self.sample_name = []
        for i, record in enumerate(self.video_list):
            self.sample_name.append(os.path.splitext(os.path.basename(record.path))[0])

        if self.debug:
            keep = min(100, len(self.video_list))
            self.video_list = self.video_list[:keep]
            self.sample_name = self.sample_name[:keep]
            self.graph_data = self.graph_data[:keep]
            if self.graph_mask is not None:
                self.graph_mask = self.graph_mask[:keep]
            if self.graph_label is not None:
                self.graph_label = self.graph_label[:keep]
            self.graph_ids = self.graph_ids[:keep]
            self.graph_id2idx = {k: i for i, k in enumerate(self.graph_ids)}

    def __len__(self):
        return len(self.video_list)

    def _load_video_frames(self, video_path, frame_indices):
        """
        从视频文件中按给定帧号读取图像。
        frame_indices: 1-based frame indices
        返回: PIL.Image 列表
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f'Cannot open video: {video_path}')

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise IOError(f'Invalid frame count for video: {video_path}')

        images = []
        last_valid_img = None

        for idx in frame_indices:
            # 你采样的 idx 是从 1 开始，这里转成 0 开始
            frame_id = max(int(idx) - 1, 0)
            frame_id = min(frame_id, total_frames - 1)

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()

            if not ret:
                if last_valid_img is not None:
                    images.append(last_valid_img.copy())
                    continue
                else:
                    cap.release()
                    raise IOError(f'Cannot read frame {frame_id} from {video_path}')

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            images.append(img)
            last_valid_img = img

        cap.release()
        return images

    def _sample_indices(self, record):
        average_duration = (record.num_frames - self.new_length + 1) // self.num_segments
        if average_duration > 0:
            offsets = np.multiply(list(range(self.num_segments)), average_duration) + np.random.randint(
                average_duration, size=self.num_segments)
        elif record.num_frames > self.num_segments:
            offsets = np.sort(np.random.randint(record.num_frames - self.new_length + 1, size=self.num_segments))
        else:
            offsets = np.zeros((self.num_segments,))
        return offsets + 1

    def _get_val_indices(self, record):
        if record.num_frames > self.num_segments + self.new_length - 1:
            tick = (record.num_frames - self.new_length + 1) / float(self.num_segments)
            offsets = np.array([int(tick / 2.0 + tick * x) for x in range(self.num_segments)])
        else:
            offsets = np.zeros((self.num_segments,))
        return offsets + 1

    def _get_test_indices(self, record):
        tick = (record.num_frames - self.new_length + 1) / float(self.num_segments)
        offsets = np.array([int(tick / 2.0 + tick * x) for x in range(self.num_segments)])
        return offsets + 1

    def _get_valid_frame_num(self, data_numpy, mask=None):
        if mask is not None and self.use_mask_for_length:
            if mask.ndim == 2:
                return int((mask.sum(axis=1) > 0).sum())
            return int((mask.sum(axis=2) > 0).sum())
        nonzeros_per_frame = (np.abs(data_numpy).sum(axis=(0, 2, 3)) != 0)
        return int(nonzeros_per_frame.sum())

    def __getitem__(self, index):
        record = self.video_list[index]

        if not self.test_mode:
            segment_indices = self._sample_indices(record) if self.random_shift else self._get_val_indices(record)
        else:
            segment_indices = self._get_test_indices(record)

        if len(segment_indices) == 0:
            print(record.path, record.num_frames)
            raise ValueError('segment_idx is null!')

        frame_indices = []
        for seg_ind in segment_indices:
            p = int(seg_ind)
            for _ in range(self.new_length):
                frame_indices.append(p)
                if p < record.num_frames:
                    p += 1

        images = self._load_video_frames(record.path, frame_indices)
        #rgb_data = self.transform(images) if self.transform is not None else images
        rgb_data = self.transform(images)

        # ---------------- 图数据 ----------------
        graph_idx = index
        rgb_key = os.path.splitext(os.path.basename(record.path))[0]
        if rgb_key in self.graph_id2idx:
            graph_idx = self.graph_id2idx[rgb_key]

        graph_data = self.graph_data[graph_idx]
        graph_label = self.graph_label[graph_idx] if self.graph_label is not None else record.label
        mask = self.graph_mask[graph_idx] if self.graph_mask is not None else None

        if graph_data.ndim == 3:
            graph_data = graph_data[:, :, :, np.newaxis]
        elif graph_data.ndim == 4:
            pass
        else:
            raise ValueError(f'Unexpected graph_data shape: {graph_data.shape}')

        if mask is None:
            T = graph_data.shape[1]
            V = graph_data.shape[2]
            mask = np.ones((T, V), dtype=np.uint8)

        graph_data = torch.from_numpy(np.ascontiguousarray(graph_data)).float()
        mask = torch.from_numpy(np.ascontiguousarray(mask)).bool()

        label = int(graph_label)

        return rgb_data, graph_data, mask, label, index

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:] for i, l in enumerate(self.graph_label)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)