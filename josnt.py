import os
import json
import argparse
import glob
import xml.etree.ElementTree as ET
import re

def parse_voc_xml(xmlfile):
    """Parse Pascal VOC xml file; return dict with filename, size and object list."""
    tree = ET.parse(xmlfile)
    root = tree.getroot()
    info = {}
    info['filename'] = root.findtext('filename') or os.path.splitext(os.path.basename(xmlfile))[0] + '.jpg'
    size = root.find('size')
    if size is not None:
        try:
            info['width'] = int(size.findtext('width', '0'))
            info['height'] = int(size.findtext('height', '0'))
        except:
            info['width'] = info['height'] = None
    else:
        info['width'] = info['height'] = None
    objs = []
    for obj in root.findall('object'):
        name = obj.findtext('name', 'unknown')
        truncated = obj.findtext('truncated')
        occluded = False
        if truncated is not None:
            try:
                occluded = bool(int(truncated))
            except:
                occluded = False
        bnd = obj.find('bndbox')
        if bnd is None:
            continue
        try:
            xmin = int(float(bnd.findtext('xmin', '0')))
            ymin = int(float(bnd.findtext('ymin', '0')))
            xmax = int(float(bnd.findtext('xmax', '0')))
            ymax = int(float(bnd.findtext('ymax', '0')))
        except:
            # skip malformed bndbox
            continue
        objs.append({'class': name, 'bbox': [xmin, ymin, xmax, ymax], 'occluded': occluded})
    info['objects'] = objs
    return info

def infer_frame_index_from_filename(filename):
    """
    Try to parse a numeric frame index from filename like '0001.jpg' or 'frame_00123.jpg'.
    If numeric part found, return int(part)-1 (so '0001'->0). Otherwise return None.
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    m = re.search(r'(\d+)$', base)
    if m:
        try:
            return int(m.group(1)) - 1
        except:
            return None
    return None


def build_sample_from_xml_dir(xml_dir, fps=None, label=-1, video_name=None):
    """
    Parse all xmls in xml_dir and build the sample dict:
    {
      'name': video_name,
      'fps': fps or None,
      'width': int or None,
      'height': int or None,
      'label': int (from folder),
      'frames': [ list_of_detections_for_frame0, list_for_frame1, ... ]
    }
    Each detection dict: {'bbox':[x1,y1,x2,y2], 'score':None, 'occluded':bool,
                          'centroid':[cx,cy], 'area':area_norm_or_pixels, 'class':str, 'frame_id':int}
    Frames are ordered by the sorted XML file names, and indices are 0, 1, 2, ...
    """
    # 获取排序后的XML文件路径列表
    xml_paths = sorted(glob.glob(os.path.join(xml_dir, '*.xml')))
    if len(xml_paths) == 0:
        raise RuntimeError(f'No xml files found in {xml_dir}')

    # 直接初始化 frames 列表
    frames = []
    width = height = None

    # 遍历排序后的XML文件，并使用其索引作为帧ID
    for i, xp in enumerate(xml_paths):
        info = parse_voc_xml(xp)

        # 仅在第一次获取到有效尺寸时设置 width 和 height
        if width is None and info.get('width') and info.get('height'):
            width = info['width']
            height = info['height']

        # 转换目标对象信息
        dets = []
        for o in info['objects']:
            x1, y1, x2, y2 = o['bbox']
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)

            if width and height:
                area = float(w * h) / (float(width) * float(height))
            else:
                area = float(w * h)

            det = {
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'score': None,
                'occluded': bool(o.get('occluded', False)),
                'centroid': [float(cx), float(cy)],
                'area': float(area),
                'class': o.get('class', 'unknown'),
                'frame_id': i  # 直接使用列表索引作为帧ID
            }
            dets.append(det)

        # 将当前帧的检测结果添加到 frames 列表
        frames.append(dets)

    sample = {
        'name': video_name if video_name else os.path.basename(os.path.abspath(xml_dir)),
        'fps': int(fps) if fps is not None else None,
        'width': int(width) if width is not None else None,
        'height': int(height) if height is not None else None,
        'label': int(label) if label is not None else -1,
        'frames': frames
    }
    return sample

def extract_label_from_foldername(foldername):
    """
    Parse leading 'A' label from foldername like 'A0-001-0070' -> returns int 0
    If not found, returns -1.
    """
    m = re.match(r'^[Aa](\-?\d+)', foldername)
    if m:
        try:
            return int(m.group(1))
        except:
            return -1
    # fallback search anywhere like '...A03...'
    m2 = re.search(r'[Aa](\d{1,3})', foldername)
    if m2:
        return int(m2.group(1))
    return -1

def process_parent_dir(root_dir, out_dir, fps=None, overwrite=False):
    """
    root_dir: parent directory that contains many sample subdirectories,
              each sample dir contains xml files for that video.
    out_dir: directory where JSON outputs are saved (one JSON per sample subdir).
    """
    os.makedirs(out_dir, exist_ok=True)
    # list immediate subdirectories
    subs = [d for d in sorted(glob.glob(os.path.join(root_dir, '*'))) if os.path.isdir(d)]
    if not subs:
        raise RuntimeError(f'No subdirectories found in {root_dir}. Each sample should be a folder of xmls.')

    processed = []
    for s in subs:
        basename = os.path.basename(s)
        print(f'Processing folder: {basename}')
        label = extract_label_from_foldername(basename)
        if label < 0:
            print(f'  Warning: could not extract label from folder name "{basename}". label set to -1.')
        try:
            sample = build_sample_from_xml_dir(s, fps=fps, label=label, video_name=basename)
        except Exception as e:
            print(f'  Error processing {s}: {e}')
            continue
        out_file = os.path.join(out_dir, basename + '.json')
        if os.path.exists(out_file) and not overwrite:
            print(f'  Skipping (exists): {out_file}')
            processed.append(out_file)
            continue
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(sample, f, indent=2, ensure_ascii=False)
        processed.append(out_file)
        print(f'  Saved JSON: {out_file}  (frames: {len(sample["frames"])}, label: {sample["label"]})')
    return processed

def main():
    parser = argparse.ArgumentParser(description='Convert folders of Pascal-VOC XMLs into per-video JSONs; '
                                     'folder name should encode label as leading A<number>, e.g. A0-001-0070')
    parser.add_argument('--root_dir', required=True, help='Parent directory containing sample subfolders')
    parser.add_argument('--out_dir', required=True, help='Output directory for sample JSON files')
    parser.add_argument('--fps', type=int, default=None, help='Optional fps to store in JSON')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing json files in out_dir')
    args = parser.parse_args()
    processed = process_parent_dir(args.root_dir, args.out_dir, fps=args.fps, overwrite=args.overwrite)
    print(f'Done. Processed {len(processed)} samples.')

if __name__ == '__main__':
    main()
#python josnt.py --root_dir ./xml --out_dir ./sample --fps 25 --overwrite
