#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Computes the 68 facial landmarks for every GLips video and saves them in the format
expected by preprocessing/crop_mouth_from_video.py from vsr_phm:

  <landmark-dir>/<word>/<partition>/<name>.pkl
  content: a list with one element per frame, each containing
           - a numpy.ndarray (68, 2) with the (x, y) coordinates in pixels, or
           - None if no face was detected in the frame
             (the mouth-cropping script interpolates these frames)

Uses the face-alignment library (SFD detector + 2D FAN network) on the GPU.
Face detection is performed in batches across all frames of a video.
If multiple faces appear in the frame, the largest one is retained.

The script can be stopped and rerun: videos already processed are skipped.

Example (Windows):
  python glips_landmarks.py --video-dir    "C:\\...\\GLips_lrw\\videos" ^
                            --csv          "C:\\...\\GLips_lrw\\glips_files.csv" ^
                            --landmark-dir "C:\\...\\GLips_lrw\\landmarks"
"""
import argparse
import os
import pickle
import sys
import time
import warnings

import cv2
import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    tqdm = None

import face_alignment


def parse_args():
    p = argparse.ArgumentParser(description='68-point landmarks for GLips (vsr_phm format)')
    p.add_argument('--video-dir', required=True, help='videos folder created by prepare_glips.py')
    p.add_argument('--csv', required=True, help='glips_files.csv created by prepare_glips.py')
    p.add_argument('--landmark-dir', required=True, help='where to save .pkl files')
    p.add_argument('--device', default='cuda', help="'cuda' (default) or 'cpu'")
    p.add_argument('--det-batch', type=int, default=32,
                   help='frames per batch in the face detector (reduce if the GPU runs out of memory)')
    p.add_argument('--partition', default=None, choices=['train', 'val', 'test'],
                   help='(optional) process only this partition')
    p.add_argument('--overwrite', action='store_true', help='recalculate existing .pkl files too')
    return p.parse_args()


def build_model(device):
    lt = face_alignment.LandmarksType
    landmarks_type = getattr(lt, 'TWO_D', None) or getattr(lt, '_2D')  # names differ between versions
    kwargs = dict(device=device, face_detector='sfd', flip_input=False)
    try:
        # Recent versions try torch.compile, which is not supported on Windows
        return face_alignment.FaceAlignment(landmarks_type, compile=False, **kwargs)
    except TypeError:
        return face_alignment.FaceAlignment(landmarks_type, **kwargs)


def read_frames(path):
    """Reads frames exactly as the cropping script does (cv2, BGR)."""
    cap = cv2.VideoCapture(path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


@torch.no_grad()
def video_landmarks(fa, frames_bgr, device, det_batch):
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]

    # 1) Batch face detection
    boxes = []
    for s in range(0, len(rgb), det_batch):
        chunk = np.stack(rgb[s:s + det_batch])
        tensor = torch.from_numpy(chunk).permute(0, 3, 1, 2).float().to(device)
        boxes.extend(fa.face_detector.detect_from_batch(tensor))

    # 2) Landmarks for the largest face in each frame
    landmarks = []
    for img, faces in zip(rgb, boxes):
        faces = [b for b in faces if b is not None and len(b) >= 4]
        if not faces:
            landmarks.append(None)
            continue
        best = max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pts = fa.get_landmarks_from_image(img, detected_faces=[best])
        if pts is None or len(pts) == 0:
            landmarks.append(None)
        else:
            landmarks.append(np.asarray(pts[0][:, :2], dtype=np.float32))
    return landmarks


def main():
    args = parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        sys.exit('CUDA unavailable: install PyTorch with CUDA support or use --device cpu')

    with open(args.csv, encoding='utf-8') as f:
        entries = [l.strip().split(',')[0] for l in f if l.strip()]
    if args.partition:
        entries = [e for e in entries if e.split('/')[-2] == args.partition]

    print(f'Videos to process: {len(entries)}')
    fa = build_model(args.device)

    no_face_log = os.path.join(args.landmark_dir, 'videos_without_faces.txt')
    os.makedirs(args.landmark_dir, exist_ok=True)
    n_done = n_skip = n_noface = n_err = frames_missing = frames_total = 0
    t0 = time.time()

    it = tqdm(entries, unit='video') if tqdm else entries
    for i, entry in enumerate(it, 1):
        video_path = os.path.join(args.video_dir, *entry.split('/')) + '.mp4'
        out_path = os.path.join(args.landmark_dir, *entry.split('/')) + '.pkl'
        if os.path.exists(out_path) and not args.overwrite:
            n_skip += 1
            continue
        try:
            frames = read_frames(video_path)
            if not frames:
                raise RuntimeError('unable to read the video')
            lms = video_landmarks(fa, frames, args.device, args.det_batch)
        except Exception as e:  # a damaged video should not stop everything
            n_err += 1
            print(f'\nERROR {entry}: {e}')
            continue

        missing = sum(l is None for l in lms)
        frames_missing += missing
        frames_total += len(lms)
        if missing == len(lms):
            n_noface += 1
            with open(no_face_log, 'a', encoding='utf-8') as f:
                f.write(entry + '\n')

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp = out_path + '.tmp'
        with open(tmp, 'wb') as f:  # atomic write: no corrupted .pkl if interrupted
            pickle.dump(lms, f)
        os.replace(tmp, out_path)
        n_done += 1

        if not tqdm and i % 200 == 0:
            rate = n_done / max(time.time() - t0, 1e-6)
            print(f'{i}/{len(entries)}  ({rate:.1f} video/s)')

    print(f'\nProcessed: {n_done}, already present: {n_skip}, errors: {n_err}, '
          f'without any face: {n_noface}')
    if frames_total:
        print(f'Frames without a face: {frames_missing}/{frames_total} '
              f'({100 * frames_missing / frames_total:.2f}%)')
    if n_noface:
        print(f'List of videos without a face: {no_face_log}')


if __name__ == '__main__':
    main()