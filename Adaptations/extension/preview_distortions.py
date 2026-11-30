#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Crea un'immagine con un ritaglio della bocca sottoposto a tutte le distorsioni e livelli:
una riga per tipo di distorsione, colonne = originale + livelli 1..5.
Mostra il fotogramma centrale nella zona 88x88 che il modello vede. Utile per la relazione.

Esempio:
  python preview_distortions.py --npz "C:\\...\\rois\\aber\\test\\aber_0327-4291.npz" --out anteprima_distorsioni.png
"""
import argparse

import cv2
import numpy as np

from lipreading.distortions import KINDS, LEVELS, CROP, apply_distortion, fixed_rng


def main():
    p = argparse.ArgumentParser(description='Anteprima delle distorsioni su un ritaglio')
    p.add_argument('--npz', required=True)
    p.add_argument('--out', default='anteprima_distorsioni.png')
    p.add_argument('--scale', type=int, default=2, help='ingrandimento delle immagini')
    args = p.parse_args()

    frames = np.load(args.npz)['data']
    if frames.ndim == 4:
        frames = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])
    mid = len(frames) // 2
    h, w = frames.shape[1:]
    y0, x0 = (h - CROP) // 2, (w - CROP) // 2

    def tile(img, text):
        img = img[y0:y0 + CROP, x0:x0 + CROP]
        img = cv2.resize(img, (CROP * args.scale, CROP * args.scale), interpolation=cv2.INTER_NEAREST)
        bar = np.full((22, img.shape[1]), 255, np.uint8)
        cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1, cv2.LINE_AA)
        return np.vstack([bar, img])

    rows = []
    for kind in KINDS:
        tiles = [tile(frames[mid], f'{kind}: originale')]
        for lvl in range(1, len(LEVELS[kind]) + 1):
            dist = apply_distortion(frames, kind, lvl, fixed_rng(args.npz, 0))
            tiles.append(tile(dist[mid], f'livello {lvl} ({LEVELS[kind][lvl - 1]})'))
        sep = np.full((tiles[0].shape[0], 6), 255, np.uint8)
        row = []
        for t in tiles:
            row += [t, sep]
        rows.append(np.hstack(row[:-1]))
        rows.append(np.full((6, rows[-1].shape[1]), 255, np.uint8))
    cv2.imwrite(args.out, np.vstack(rows[:-1]))
    print(f'Salvata: {args.out}')


if __name__ == '__main__':
    main()
