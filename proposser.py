#!/usr/bin/env python3
"""
proposser_modified.py

Preprocess fish bbox CSVs into group-skeleton dataset (one video -> one sample).
This is a modified version of your original `proposser.py` with improved
coordinate/size normalization options and additional CLI flags.

Backward-compatible: the original `--normalize_by_diag` boolean still works
and is mapped to the new `normalize_coords='bbox'` behavior.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import json
import glob
import os
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ----------------- Defaults -----------------
DEFAULT_COL_MAP_CANDIDATES = {
    'frame': ['frame', 'frm', 'frame_id', 'frameIdx', 'Frame', 'frameIndex'],
    'id': ['id', 'fish_id', 'track_id', 'instance_id', 'trackID'],
    'x': ['x', 'left', 'bbox_x', 'xmin', 'X'],
    'y': ['y', 'top', 'bbox_y', 'ymin', 'Y'],
    'w': ['w', 'width', 'bbox_w', 'W'],
    'h': ['h', 'height', 'bbox_h', 'H']
}
LABEL_COL_CANDIDATES = ['label', 'class', 'behavior', 'action']

DEFAULT_K = 10
DEFAULT_FEATURES = ['cx', 'cy']  # minimal default used in your run
DEFAULT_ORDER_BY = 'x'
DEFAULT_NORMALIZE_BY_DIAG = False  # legacy flag
DEFAULT_NORMALIZE_COORDS = 'none'  # choices: 'none','bbox','frame_diag','video_median_diag'
DEFAULT_NORMALIZE_SIZES = False
RANDOM_SEED = 10000

# --------------- Logging --------------------
logger = logging.getLogger('proposser')
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(asctime)s %(levelname)s: %(message)s'))
    logger.addHandler(ch)
logger.setLevel(logging.INFO)

# --------------- Helpers --------------------
def parse_col_map_arg(arg):
    """
    Parse --col_map argument.
    Accepts:
      - path to JSON file mapping keys -> values
      - string "frame=FrameNo,id=TrackID,..."
      - string using integer indices "frame=0,id=2,..."
    Returns mapping dict with values as either str (column name) or int (column index).
    """
    if arg is None:
        return None
    p = Path(arg)
    if p.exists():
        with open(p, 'r') as fr:
            d = json.load(fr)
        out = {}
        for k, v in d.items():
            try:
                out[k] = int(v)
            except Exception:
                out[k] = str(v)
        return out
    mapping = {}
    for pair in arg.split(','):
        if '=' in pair:
            k, v = pair.split('=', 1)
            kv = v.strip()
            if kv.isdigit():
                mapping[k.strip()] = int(kv)
            else:
                try:
                    mapping[k.strip()] = int(kv)
                except Exception:
                    mapping[k.strip()] = kv
    return mapping


def detect_column_in_df(df: pd.DataFrame, candidates):
    lower_map = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        lc = cand.lower()
        if lc in lower_map:
            return lower_map[lc]
    return None


def map_columns_from_header(df: pd.DataFrame):
    """
    Auto-detect standard columns from header names.
    Returns dict mapping standard keys -> actual column names (strings).
    """
    mapping = {}
    lower_map = {c.lower(): c for c in df.columns}
    for std, cand_list in DEFAULT_COL_MAP_CANDIDATES.items():
        found = None
        for cand in cand_list:
            if cand in df.columns:
                found = cand
                break
            if cand.lower() in lower_map:
                found = lower_map[cand.lower()]
                break
        if found is None:
            raise ValueError(f"Cannot find column for '{std}'. Candidates: {cand_list}.")
        mapping[std] = found
    label_col = detect_column_in_df(df, LABEL_COL_CANDIDATES)
    if label_col:
        mapping['label'] = label_col
    return mapping


def read_csv_detect(path: str, col_map_override: dict = None):
    """
    Read CSV and return (df, mapping).
    If col_map_override provided and contains any int -> read with header=None and use indices.
    If col_map_override provided and all strings -> read header and map names case-insensitively.
    If no override -> auto-detect using header (will raise if header missing).
    """
    use_header_none = False
    if col_map_override:
        for v in col_map_override.values():
            if isinstance(v, int):
                use_header_none = True
                break

    if use_header_none:
        df = pd.read_csv(path, header=None)
        mapping = {}
        cols = list(df.columns)
        for key, val in col_map_override.items():
            if isinstance(val, int):
                idx = int(val)
                if idx < 0 or idx >= len(cols):
                    raise ValueError(f"Column index {idx} out of range in file {path} (cols={len(cols)}).")
                mapping[key] = cols[idx]
            else:
                try:
                    if str(val).isdigit():
                        idx = int(val)
                        mapping[key] = cols[idx]
                    else:
                        mapping[key] = val
                except Exception:
                    mapping[key] = val
        label_col = detect_column_in_df(df, LABEL_COL_CANDIDATES)
        if label_col:
            mapping['label'] = label_col
        return df, mapping
    else:
        df = pd.read_csv(path)
        if col_map_override:
            mapping = {}
            lower_map = {c.lower(): c for c in df.columns}
            for key, val in col_map_override.items():
                if isinstance(val, int):
                    cols = list(df.columns)
                    idx = int(val)
                    if idx < 0 or idx >= len(cols):
                        raise ValueError(f"Column index {idx} out of range in file {path}.")
                    mapping[key] = cols[idx]
                else:
                    if val in df.columns:
                        mapping[key] = val
                    elif val.lower() in lower_map:
                        mapping[key] = lower_map[val.lower()]
                    else:
                        mapping[key] = val
            label_col = detect_column_in_df(df, LABEL_COL_CANDIDATES)
            if label_col:
                mapping['label'] = label_col
            return df, mapping
        else:
            mapping = map_columns_from_header(df)
            return df, mapping

# --------------- Label helpers ----------------
def build_label_map_from_dir(csv_paths, label_map_file=None):
    if label_map_file:
        with open(label_map_file, 'r') as fr:
            d = json.load(fr)
        return {str(k): int(v) for k, v in d.items()}
    classes = set()
    for p in csv_paths:
        pth = Path(p)
        parent = pth.parent.name
        if parent and parent not in ('.', ''):
            classes.add(parent)
        else:
            stem = pth.stem
            prefix = stem.split('-')[0] if '-' in stem else (stem.split('_')[0] if '_' in stem else stem)
            classes.add(prefix)
    classes = sorted(list(classes))
    return {c: i for i, c in enumerate(classes)}


def resolve_label_for_csv(csv_path: str, mapping: dict, df: pd.DataFrame, label_map: dict):
    pth = Path(csv_path)
    parent = pth.parent.name
    if parent in label_map:
        return label_map[parent], parent
    stem = pth.stem
    prefix = stem.split('-')[0] if '-' in stem else (stem.split('_')[0] if '_' in stem else stem)
    if prefix in label_map:
        return label_map[prefix], prefix
    if 'label' in mapping and mapping['label'] in df.columns:
        try:
            raw_label = df[mapping['label']].mode().iloc[0]
            if isinstance(raw_label, str):
                raw_label = raw_label.strip()
                for k in label_map.keys():
                    if k.lower() == raw_label.lower():
                        return label_map[k], k
            else:
                return int(raw_label), str(raw_label)
        except Exception:
            pass
    return -1, None

# --------------- Feature functions (modified) ----------------
def build_group_skeleton_from_df(df: pd.DataFrame, mapping: dict, K: int,
                                 features: list, order_by: str = 'x',
                                 normalize_coords: str = 'none',   # 'none'|'bbox'|'frame_diag'|'video_median_diag'
                                 normalize_sizes: bool = False):
    """
    改进说明:
      - normalize_coords 控制坐标 (cx,cy) 的归一化方式：
          'none'               : 不对 cx,cy 做任何个体尺度除法（保留绝对/相对位置）
          'bbox'               : 用该物体的 bbox 对角线除（原来的行为）
          'frame_diag'         : 用当前帧中所有标注物的 frame 对角线作为尺度
          'video_median_diag'  : 用整个 csv 中所有 bbox diag 的中位数作为尺度
      - normalize_sizes: 如果为 True，则对尺寸相关特征（w,h,area,diag）统一按 frame_diag 归一化（推荐 True）

    返回: frames_feat (T, K, C), mask (T, K), sorted_frames
    """
    frame_col = mapping['frame']; id_col = mapping['id']
    xcol = mapping['x']; ycol = mapping['y']; wcol = mapping['w']; hcol = mapping['h']

    # 收集每行信息
    rows = []
    for _, row in df.iterrows():
        try:
            frame_idx = int(row[frame_col])
        except Exception:
            frame_idx = int(float(row[frame_col]))
        fid = row[id_col]
        x = float(row[xcol]); y = float(row[ycol]); w = float(row[wcol]); h = float(row[hcol])
        cx = x + w / 2.0; cy = y + h / 2.0
        area = w * h
        aspect = (w / h) if h > 0 else 0.0
        diag = np.sqrt(w * w + h * h)
        rows.append({'frame': frame_idx, 'id': fid, 'x': x, 'y': y, 'w': w, 'h': h,
                     'cx': cx, 'cy': cy, 'area': area, 'aspect': aspect, 'diag': diag})

    if len(rows) == 0:
        return np.zeros((0, K, len(features)), dtype=np.float32), np.zeros((0, K), dtype=np.uint8), []

    # 计算 video 级别的中位 diag（如果需要）
    all_diags = np.array([r['diag'] for r in rows], dtype=np.float32)
    video_median_diag = float(np.median(all_diags)) if all_diags.size > 0 else 1.0
    if video_median_diag == 0:
        video_median_diag = 1.0

    # 按帧组织
    frames = defaultdict(list)
    for r in rows:
        frames[r['frame']].append(r)

    sorted_frames = sorted(frames.keys())
    T = len(sorted_frames)
    C = len(features)
    frames_feat = np.zeros((T, K, C), dtype=np.float32)
    mask = np.zeros((T, K), dtype=np.uint8)

    for ti, f in enumerate(sorted_frames):
        items = frames[f]
        # 计算 frame 范围（用于 frame_diag）
        xs = [it['x'] for it in items] + [it['x'] + it['w'] for it in items]
        ys = [it['y'] for it in items] + [it['y'] + it['h'] for it in items]
        frame_w = max(xs) - min(xs) if len(xs) > 0 else 1.0
        frame_h = max(ys) - min(ys) if len(ys) > 0 else 1.0
        frame_diag = np.sqrt(frame_w * frame_w + frame_h * frame_h)
        if frame_diag == 0:
            frame_diag = 1.0

        # 排序
        if order_by == 'x':
            items = sorted(items, key=lambda e: e['cx'])
        elif order_by == 'area':
            items = sorted(items, key=lambda e: e['area'], reverse=True)
        else:
            items = sorted(items, key=lambda e: e['cx'])

        # 处理每个节点特征
        for k, ent in enumerate(items[:K]):
            feat_list = []
            for fname in features:
                val = float(ent.get(fname, 0.0))
                # 对坐标类做按策略归一化（只影响 cx,cy）
                if fname in ('cx', 'cy'):
                    if normalize_coords == 'bbox':
                        denom = ent.get('diag', 1.0) or 1.0
                        feat_list.append(val / denom)
                    elif normalize_coords == 'frame_diag':
                        feat_list.append(val / frame_diag)
                    elif normalize_coords == 'video_median_diag':
                        feat_list.append(val / video_median_diag)
                    else:  # 'none'
                        feat_list.append(val)
                # 对尺寸类按统一尺度归一化（可选）
                elif fname in ('w', 'h', 'area', 'diag'):
                    if normalize_sizes:
                        feat_list.append(val / frame_diag)
                    else:
                        feat_list.append(val)
                else:
                    feat_list.append(val)

            frames_feat[ti, k, :] = np.array(feat_list, dtype=np.float32)
            mask[ti, k] = 1

    return frames_feat, mask, sorted_frames


def pad_time_and_stack(list_feats, list_masks, max_len=None):
    if len(list_feats) == 0:
        return np.zeros((0,0,0,0), dtype=np.float32), np.zeros((0,0,0), dtype=np.uint8)
    if max_len is None:
        max_len = max(f.shape[0] for f in list_feats)
    N = len(list_feats)
    K = list_feats[0].shape[1]
    C = list_feats[0].shape[2]
    feats_padded = np.zeros((N, K, max_len, C), dtype=np.float32)
    masks_padded = np.zeros((N, max_len, K), dtype=np.uint8)
    for i, (f, m) in enumerate(zip(list_feats, list_masks)):
        T_i = f.shape[0]
        feats_padded[i, :, :T_i, :] = f.transpose(1, 0, 2)
        masks_padded[i, :T_i, :] = m
    return feats_padded, masks_padded


def to_one_hot(labels_int, num_classes=None):
    labels_int = np.array(labels_int, dtype=int)
    if num_classes is None:
        num_classes = int(labels_int.max()) + 1 if labels_int.size>0 else 1
    Y = np.zeros((labels_int.shape[0], num_classes), dtype=np.int32)
    for i, l in enumerate(labels_int):
        if l < 0 or l >= num_classes:
            logger.warning(f"Label {l} out of range [0,{num_classes-1}]. Setting all-zero one-hot for index {i}.")
            continue
        Y[i, l] = 1
    return Y

# --------------- Main pipeline ----------------
def load_ids_from_split_file(split_file):
    """
    读取类似：
    D:\\path\\xxx.mp4 33 1
    D:\\path\\yyy.mp4 31 2

    返回样本 id 集合，例如：
    {"xxx", "yyy"}
    """
    ids = set()
    with open(split_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            video_path = parts[0]
            sample_id = Path(video_path).stem
            ids.add(sample_id)
    return ids

def process_folder(ann_dir: str, out_dir: str, K:int=DEFAULT_K, features:list=None,
                   order_by:str=DEFAULT_ORDER_BY, label_map_file: str=None,
                   train_split_file: str=None,
                   test_split_file: str=None,
                   test_size: float = 0.2,
                   normalize_coords: str = DEFAULT_NORMALIZE_COORDS,
                   normalize_sizes: bool = DEFAULT_NORMALIZE_SIZES,
                   random_seed: int = RANDOM_SEED, col_map_override: dict = None):
    features = features or DEFAULT_FEATURES
    allowed = {'cx','cy','w','h','area','aspect','diag'}
    for f in features:
        if f not in allowed:
            raise ValueError(f"Feature '{f}' not supported. Allowed: {allowed}")

    os.makedirs(out_dir, exist_ok=True)
    csv_paths = sorted(glob.glob(os.path.join(ann_dir, '**', '*.csv'), recursive=True))
    logger.info(f"Found {len(csv_paths)} csv files under {ann_dir}")

    if len(csv_paths) == 0:
        raise RuntimeError("No CSV files found.")

    label_map = build_label_map_from_dir(csv_paths, label_map_file)
    logger.info(f"Label map: {label_map}")
    with open(os.path.join(out_dir, 'label_map.json'), 'w') as fw:
        json.dump(label_map, fw, indent=2)

    video_infos=[]
    feats_per_video=[]
    masks_per_video=[]
    labels_int=[]
    video_names=[]

    for csv_path in csv_paths:
        video_name = Path(csv_path).stem
        try:
            df, mapping = read_csv_detect(csv_path, col_map_override=col_map_override)
        except Exception as e:
            logger.warning(f"Skipping {csv_path}: failed to read/detect columns: {e}")
            continue

        label_int, label_name = resolve_label_for_csv(csv_path, mapping, df, label_map)
        feats, mask, frames_idx = build_group_skeleton_from_df(df, mapping, K=K, features=features,
                                                               order_by=order_by,
                                                               normalize_coords=normalize_coords,
                                                               normalize_sizes=normalize_sizes)
        if feats.shape[0] == 0:
            logger.info(f"Video {video_name} produced no frames, skip.")
            continue

        video_infos.append({
            'video_name': video_name,
            'csv_path': str(Path(csv_path).absolute()),
            'frame_interval': [int(frames_idx[0]), int(frames_idx[-1])],
            'label_int': int(label_int),
            'label_name': None if label_name is None else str(label_name),
            'K': int(K),
            'features': features,
            'ordering': order_by,
            'normalize_coords': normalize_coords,
            'normalize_sizes': normalize_sizes
        })
        feats_per_video.append(feats)
        masks_per_video.append(mask)
        labels_int.append(int(label_int))
        video_names.append(video_name)
        logger.info(f"Processed {video_name}: frames={feats.shape[0]}, label={label_int} ({label_name})")

    if len(feats_per_video) == 0:
        raise RuntimeError("No valid videos processed after reading CSVs.")

    if train_split_file is not None and test_split_file is not None:
        train_ids = load_ids_from_split_file(train_split_file)
        test_ids = load_ids_from_split_file(test_split_file)

        overlap = train_ids & test_ids
        if overlap:
            raise ValueError(f"Train/Test split overlap found: {sorted(list(overlap))[:10]}")

        train_idx = [i for i, n in enumerate(video_names) if n in train_ids]
        test_idx = [i for i, n in enumerate(video_names) if n in test_ids]

        missing_train = train_ids - set(video_names)
        missing_test = test_ids - set(video_names)
        if missing_train:
            logger.warning(f"{len(missing_train)} train ids not found in CSVs, e.g. {list(missing_train)[:5]}")
        if missing_test:
            logger.warning(f"{len(missing_test)} test ids not found in CSVs, e.g. {list(missing_test)[:5]}")
    else:
        train_videos, test_videos = train_test_split(video_names, test_size=test_size, random_state=random_seed)
        train_idx = [i for i, n in enumerate(video_names) if n in train_videos]
        test_idx = [i for i, n in enumerate(video_names) if n in test_videos]
    logger.info(f"Train videos: {len(train_idx)}, Test videos: {len(test_idx)}")

    max_T = max(f.shape[0] for f in feats_per_video)
    feats_padded, masks_padded = pad_time_and_stack(feats_per_video, masks_per_video, max_len=max_T)
    N, V, T_pad, C = feats_padded.shape
    logger.info(f"Stacked data shape (N,V,T,C) = {(N,V,T_pad,C)}")

    X_all = np.zeros((N, C, T_pad, V, 1), dtype=np.float32)
    for i in range(N):
        X_all[i, :, :T_pad, :, 0] = feats_padded[i].transpose(2, 1, 0)

    MASK_all = masks_padded
    Y_int_all = np.array(labels_int, dtype=int)
    num_classes = max(label_map.values()) + 1 if len(label_map)>0 else (int(Y_int_all.max())+1 if Y_int_all.size>0 else 1)
    Y_onehot_all = to_one_hot(Y_int_all, num_classes=num_classes)

    X_train = X_all[train_idx]; M_train = MASK_all[train_idx]; Y_train = Y_onehot_all[train_idx]; Y_train_int = Y_int_all[train_idx]
    X_test = X_all[test_idx];  M_test  = MASK_all[test_idx];  Y_test  = Y_onehot_all[test_idx];  Y_test_int  = Y_int_all[test_idx]
    meta_train = [video_infos[i] for i in train_idx]
    meta_test  = [video_infos[i] for i in test_idx]

    train_npz = os.path.join(out_dir, 'train_group.npz')
    test_npz  = os.path.join(out_dir, 'test_group.npz')
    np.savez(train_npz, x=X_train, mask=M_train, y=Y_train, y_int=Y_train_int)
    np.savez(test_npz, x=X_test,  mask=M_test,  y=Y_test,  y_int=Y_test_int)
    logger.info(f"Saved train npz: {train_npz} ; test npz: {test_npz}")

    # save npz files already done earlier
    with open(os.path.join(out_dir, 'train_meta.json'), 'w') as fw:
        json.dump(meta_train, fw, indent=2)
    with open(os.path.join(out_dir, 'test_meta.json'), 'w') as fw:
        json.dump(meta_test, fw, indent=2)
    with open(os.path.join(out_dir, 'label_map.json'), 'w') as fw:
        json.dump(label_map, fw, indent=2)

    logger.info("Done.")
    return {
        'train': train_npz,
        'test': test_npz,
        'meta_train': os.path.join(out_dir, 'train_meta.json'),
        'meta_test': os.path.join(out_dir, 'test_meta.json'),
        'label_map': os.path.join(out_dir, 'label_map.json')
    }

# --------------- CLI -------------------------
def main():
    parser = argparse.ArgumentParser(description="Preprocess fish bbox CSVs into group-skeleton dataset.")
    parser.add_argument('--ann_dir', required=True)
    parser.add_argument('--out_dir', default='./fish_dataset')
    parser.add_argument('--K', type=int, default=DEFAULT_K)
    parser.add_argument('--features', nargs='+', default=DEFAULT_FEATURES)
    parser.add_argument('--order_by', choices=['x','area'], default=DEFAULT_ORDER_BY)
    parser.add_argument('--label_map', default=None)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--train_split_file', default='./train_test_files/train_list.txt', help='txt file listing training samples')
    parser.add_argument('--test_split_file', default='./train_test_files/test_list.txt', help='txt file listing testing samples')
    # New normalization options
    parser.add_argument('--normalize_coords', choices=['none','bbox','frame_diag','video_median_diag'],
                        default=DEFAULT_NORMALIZE_COORDS,
                        help="How to normalize coordinates cx,cy (bbox: per-instance diag; frame_diag: per-frame; video_median_diag: global median)")
    parser.add_argument('--normalize_sizes', action='store_true',
                        help='If set, normalize size features (w,h,area,diag) by frame_diag')
    # Backward-compatible flag (maps to bbox)
    parser.add_argument('--normalize_by_diag', action='store_true', help='(legacy) normalize coords by bbox diag (same as --normalize_coords=bbox)')

    parser.add_argument('--col_map', default=None, help='JSON file or "key=val,key2=val2" (val can be int index).')
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    logger.info(f"Args: {args}")
    col_map_override = parse_col_map_arg(args.col_map)

    # handle backward compatibility
    normalize_coords = args.normalize_coords
    if args.normalize_by_diag:
        normalize_coords = 'bbox'

    result = process_folder(
        ann_dir=args.ann_dir,
        out_dir=args.out_dir,
        K=args.K,
        features=args.features,
        order_by=args.order_by,
        label_map_file=args.label_map,
        train_split_file=args.train_split_file,
        test_split_file=args.test_split_file,
        test_size=args.test_size,
        normalize_coords=normalize_coords,
        normalize_sizes=args.normalize_sizes,
        random_seed=args.seed,
        col_map_override=col_map_override
    )
    logger.info(f"Result: {result}")

if __name__ == '__main__':
    main()




#python proposser.py --ann_dir ./GCNdata --out_dir ./fish_dataset --K 10 --features cx cy --order_by x --test_size 0.2
#python proposser.py --ann_dir ./GCNdata --out_dir ./fish_dataset --K 10 --features cx cy --order_by x --test_size 0.2 --col_map "frame=0,id=2,x=3,y=4,w=5,h=6"
#python proposser.py --ann_dir ./GCNdata --out_dir ./fish_dataset --K 10 --features cx cy --order_by x --test_size 0.2 --col_map "frame=0,id=2,x=3,y=4,w=5,h=6" --normalize_coords frame_diag --normalize_sizes