#!/usr/bin/env python3
"""
Convert a folder of Pascal-VOC style XMLs (one xml per image) into a per-video JSON file
with schema:
{
  "name": "<video_name_or_folder>",
  "fps": <fps or null>,
  "width": W,
  "height": H,
  "label": <int label or -1>,
  "frames": [
     [ {"bbox":[x1,y1,x2,y2], "score":null, "occluded":bool,
        "centroid":[cx,cy], "area":area, "frame_id": idx, "class":"left"}, ... ],  # frame 0
     [ ... ],  # frame 1
     ...
  ]
}
Usage:
  python voc_xmls_to_samples.py --xml_dir ./annotations_xml --img_dir ./img --out ./samples.json --fps 25 --label 2
"""
import os, sys, json, argparse, glob
import xml.etree.ElementTree as ET

def parse_voc_xml(xmlfile):
    """Parse one Pascal VOC xml file -> dict with image info and object list."""
    tree = ET.parse(xmlfile)
    root = tree.getroot()
    info = {}
    # filename
    fn = root.findtext('filename')
    info['filename'] = fn if fn is not None else os.path.splitext(os.path.basename(xmlfile))[0] + '.jpg'
    # size
    size = root.find('size')
    if size is not None:
        info['width'] = int(size.findtext('width', '0'))
        info['height'] = int(size.findtext('height', '0'))
    else:
        info['width'] = info['height'] = None
    # objects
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
        xmin = int(float(bnd.findtext('xmin', '0')))
        ymin = int(float(bnd.findtext('ymin', '0')))
        xmax = int(float(bnd.findtext('xmax', '0')))
        ymax = int(float(bnd.findtext('ymax', '0')))
        bbox = [xmin, ymin, xmax, ymax]
        objs.append({'class': name, 'bbox': bbox, 'occluded': occluded})
    info['objects'] = objs
    return info

def infer_frame_index_from_filename(filename):
    """
    Try to parse a numeric frame index from filename like '0001.jpg' or 'frame_00123.jpg'.
    If numeric part found, return int(part)-1 (so '0001'->0). Otherwise return None.
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    # find trailing number
    import re
    m = re.search(r'(\d+)$', base)
    if m:
        try:
            return int(m.group(1)) - 1  # map '1'->frame 0 for consistency
        except:
            return None
    return None

def build_sample_from_xml_dir(xml_dir, img_dir=None, fps=None, label=-1, video_name=None):
    """
    xml_dir: directory contains *.xml (Pascal VOC) - one per frame
    img_dir: optional directory for image files (used to verify existence)
    fps: optional int
    label: int label for whole video (feeding strength)
    video_name: optional name to use, default: basename of xml_dir
    """
    xml_paths = sorted(glob.glob(os.path.join(xml_dir, '*.xml')))
    if len(xml_paths) == 0:
        raise RuntimeError(f'No xml files found in {xml_dir}')

    frames_map = {}  # map frame_idx -> list of detections
    width = height = None
    # If filenames have prefix indicating multiple videos, we assume xml_dir is per-video.
    for xp in xml_paths:
        info = parse_voc_xml(xp)
        fn = info['filename']
        # If images are in img_dir, optionally check and adjust filename path
        if img_dir:
            img_path = os.path.join(img_dir, fn)
            if not os.path.exists(img_path):
                # try basename match
                if not os.path.exists(fn) and not os.path.exists(os.path.join(xml_dir, fn)):
                    # file missing: still continue using xml filename
                    pass
        # infer frame index
        fidx = infer_frame_index_from_filename(fn)
        if fidx is None:
            # fallback: use incrementing index based on sorted xml order
            fidx = len(frames_map)
        # set size if available
        if width is None and info.get('width'):
            width = info['width']; height = info['height']
        # convert objects to desired dict with centroid and area
        dets = []
        for o in info['objects']:
            x1,y1,x2,y2 = o['bbox']
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            area = float(w * h) / (float(width)*float(height)) if width and height else float(w*h)
            det = {
                'bbox': [x1, y1, x2, y2],
                'score': None,
                'occluded': bool(o.get('occluded', False)),
                'centroid': [cx, cy],
                'area': area,
                'class': o.get('class', 'unknown'),
                'frame_id': int(fidx)
            }
            dets.append(det)
        # store per frame (if multiple xmls map to same fidx, append)
        if fidx in frames_map:
            frames_map[fidx].extend(dets)
        else:
            frames_map[fidx] = dets

    # Build frames list: if fidxs are contiguous from 0..max_idx, fill empty frames with []
    max_idx = max(frames_map.keys())
    frames = []
    for i in range(max_idx+1):
        frames.append(frames_map.get(i, []))

    sample = {
        'name': video_name if video_name else os.path.basename(os.path.abspath(xml_dir)),
        'fps': int(fps) if fps is not None else None,
        'width': int(width) if width is not None else None,
        'height': int(height) if height is not None else None,
        'label': int(label) if label is not None else -1,
        'frames': frames
    }
    return sample

def main():
    parser = argparse.ArgumentParser(description='Convert Pascal VOC XMLs -> per-video JSON sample')
    parser.add_argument('--xml_dir', required=True, help='Directory with xml files (one per image)')
    parser.add_argument('--img_dir', default=None, help='Optional image dir (for verification)')
    parser.add_argument('--out', required=True, help='Output JSON file path')
    parser.add_argument('--fps', type=int, default=None)
    parser.add_argument('--label', type=int, default=-1, help='Label for this video (0..3), default -1')
    parser.add_argument('--video_name', default=None, help='Name to use in JSON; default is xml_dir basename')
    args = parser.parse_args()

    sample = build_sample_from_xml_dir(args.xml_dir, args.img_dir, args.fps, args.label, args.video_name)

    # Save json
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(sample, f, indent=2, ensure_ascii=False)
    print(f'Saved sample JSON to {args.out}. Frames: {len(sample["frames"])}')

if __name__ == '__main__':
    main()
#python josn.py --xml_dir ./A0-001-0001 --img_dir ./img --out ./sample_video001.json --fps 25 --label 2 --video_name pond_001