#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Salva in un'immagine PNG alcuni ritagli della bocca (.npz) per controllarli a occhio.

Ogni riga dell'immagine e' un video: 6 fotogrammi distribuiti lungo i 29,
con il nome del file a sinistra. Ogni ritaglio dovrebbe mostrare una bocca
centrata, in scala di grigi, 96x96.

Esempio:
  python view_crops.py --rois-dir "C:\\...\\GLips_lrw\\rois" --out controllo_ritagli.png
  python view_crops.py --rois-dir "C:\\...\\GLips_lrw\\rois" --word aber --n 8
"""
import argparse
import glob
import os
import random

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description='Griglia di controllo dei ritagli .npz')
    p.add_argument('--rois-dir', required=True, help='cartella rois creata dal ritaglio')
    p.add_argument('--out', default='controllo_ritagli.png', help='immagine PNG da creare')
    p.add_argument('--n', type=int, default=12, help='numero di video da mostrare')
    p.add_argument('--word', default=None, help='(opzionale) solo questa parola (nome cartella)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    pattern = os.path.join(args.rois_dir, args.word or '*', '*', '*.npz')
    files = glob.glob(pattern)
    if not files:
        raise SystemExit(f'Nessun file .npz trovato in {pattern}')
    random.Random(args.seed).shuffle(files)
    files = files[:args.n]

    label_w, scale, rows = 260, 1, []
    for fp in files:
        data = np.load(fp)['data']
        rel = os.path.relpath(fp, args.rois_dir).replace('\\', '/')
        print(f'{rel}: forma {data.shape}, tipo {data.dtype}, min {data.min()}, max {data.max()}')
        if data.ndim == 4:                       # ritagli a colori (senza --convert-gray)
            data = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in data])
        idx = np.linspace(0, len(data) - 1, 6).round().astype(int)
        frames = [cv2.resize(data[i].astype(np.uint8), (96 * scale, 96 * scale)) for i in idx]
        h = frames[0].shape[0]
        label = np.full((h, label_w), 255, np.uint8)
        name = rel.rsplit('.', 1)[0]
        for k, part in enumerate([name[:30], name[30:60]]):
            cv2.putText(label, part, (5, 35 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1, cv2.LINE_AA)
        sep = np.full((h, 4), 255, np.uint8)
        row = [label]
        for f in frames:
            row += [f, sep]
        rows.append(np.hstack(row))
        rows.append(np.full((4, rows[-1].shape[1]), 255, np.uint8))

    cv2.imwrite(args.out, np.vstack(rows))
    print(f'\nImmagine salvata: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
