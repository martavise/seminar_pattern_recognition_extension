#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Calcola i 68 landmark facciali per ogni video GLips e li salva nel formato atteso da
preprocessing/crop_mouth_from_video.py di vsr_phm:

  <landmark-dir>/<parola>/<partizione>/<nome>.pkl
  contenuto: lista con un elemento per fotogramma, ognuno
             - numpy.ndarray (68, 2) con le coordinate (x, y) in pixel, oppure
             - None se nel fotogramma non e' stato trovato un volto
               (lo script di ritaglio interpola questi fotogrammi)

Usa la libreria face-alignment (rilevatore SFD + rete FAN 2D) sulla GPU.
Il rilevamento dei volti e' fatto in batch su tutti i fotogrammi di un video.
Se ci sono piu' volti nell'inquadratura viene tenuto il piu' grande.

Lo script si puo' interrompere e rilanciare: i video gia' elaborati vengono saltati.

Esempio (Windows):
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
except ImportError:  # tqdm e' facoltativo
    tqdm = None

import face_alignment


def parse_args():
    p = argparse.ArgumentParser(description='Landmark a 68 punti per GLips (formato vsr_phm)')
    p.add_argument('--video-dir', required=True, help='cartella videos creata da prepare_glips.py')
    p.add_argument('--csv', required=True, help='glips_files.csv creato da prepare_glips.py')
    p.add_argument('--landmark-dir', required=True, help='dove salvare i file .pkl')
    p.add_argument('--device', default='cuda', help="'cuda' (default) oppure 'cpu'")
    p.add_argument('--det-batch', type=int, default=32,
                   help='fotogrammi per batch nel rilevatore di volti (riduci se la GPU va in memoria piena)')
    p.add_argument('--partition', default=None, choices=['train', 'val', 'test'],
                   help='(opzionale) elabora solo questa partizione')
    p.add_argument('--overwrite', action='store_true', help='ricalcola anche i .pkl gia\' esistenti')
    return p.parse_args()


def build_model(device):
    lt = face_alignment.LandmarksType
    landmarks_type = getattr(lt, 'TWO_D', None) or getattr(lt, '_2D')  # nomi diversi tra versioni
    kwargs = dict(device=device, face_detector='sfd', flip_input=False)
    try:
        # le versioni recenti provano torch.compile, che su Windows non e' supportato
        return face_alignment.FaceAlignment(landmarks_type, compile=False, **kwargs)
    except TypeError:
        return face_alignment.FaceAlignment(landmarks_type, **kwargs)


def read_frames(path):
    """Legge i fotogrammi esattamente come fa lo script di ritaglio (cv2, BGR)."""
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

    # 1) rilevamento volti in batch
    boxes = []
    for s in range(0, len(rgb), det_batch):
        chunk = np.stack(rgb[s:s + det_batch])
        tensor = torch.from_numpy(chunk).permute(0, 3, 1, 2).float().to(device)
        boxes.extend(fa.face_detector.detect_from_batch(tensor))

    # 2) landmark sul volto piu' grande di ogni fotogramma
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
        sys.exit('CUDA non disponibile: installa PyTorch con supporto CUDA oppure usa --device cpu')

    with open(args.csv, encoding='utf-8') as f:
        entries = [l.strip().split(',')[0] for l in f if l.strip()]
    if args.partition:
        entries = [e for e in entries if e.split('/')[-2] == args.partition]

    print(f'Video da elaborare: {len(entries)}')
    fa = build_model(args.device)

    no_face_log = os.path.join(args.landmark_dir, 'video_senza_volto.txt')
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
                raise RuntimeError('impossibile leggere il video')
            lms = video_landmarks(fa, frames, args.device, args.det_batch)
        except Exception as e:  # un video difettoso non deve fermare tutto
            n_err += 1
            print(f'\nERRORE {entry}: {e}')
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
        with open(tmp, 'wb') as f:  # scrittura atomica: niente .pkl corrotti se si interrompe
            pickle.dump(lms, f)
        os.replace(tmp, out_path)
        n_done += 1

        if not tqdm and i % 200 == 0:
            rate = n_done / max(time.time() - t0, 1e-6)
            print(f'{i}/{len(entries)}  ({rate:.1f} video/s)')

    print(f'\nElaborati: {n_done}, gia\' presenti: {n_skip}, errori: {n_err}, '
          f'senza alcun volto: {n_noface}')
    if frames_total:
        print(f'Fotogrammi senza volto: {frames_missing}/{frames_total} '
              f'({100 * frames_missing / frames_total:.2f}%)')
    if n_noface:
        print(f'Elenco dei video senza volto: {no_face_log}')


if __name__ == '__main__':
    main()