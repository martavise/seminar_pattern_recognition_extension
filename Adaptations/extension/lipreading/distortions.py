# -*- coding: utf-8 -*-
"""
Distorsioni visive applicate ai ritagli della bocca (.npz) al momento del caricamento.

I dati arrivano come array uint8 di forma (T, 96, 96), cioe' prima della normalizzazione
e del ritaglio 88x88. Ogni distorsione e' la stessa su tutti i fotogrammi del video
(stessa intensita'), come avverrebbe in una ripresa reale.

Tipi e livelli (1 = lieve ... 5 = forte):
  noise      rumore gaussiano, deviazione standard in livelli di grigio (scala 0-255)
  blur       sfocatura gaussiana, sigma in pixel
"""
import zlib

import cv2
import numpy as np

KINDS = ('noise', 'blur')

LEVELS = {
    'noise':     [5, 10, 20, 35, 50],
    'blur':      [0.5, 1.0, 1.5, 2.5, 4.0],
}

CROP = 88          # lato della zona che il modello vede (ritaglio centrale/casuale 88x88)


def _noise(frames, sigma, rng):
    noisy = frames.astype(np.float32) + rng.normal(0.0, sigma, size=frames.shape).astype(np.float32)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def _blur(frames, sigma, rng):
    return np.stack([cv2.GaussianBlur(f, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                      borderType=cv2.BORDER_REFLECT) for f in frames])


_FUNCS = {'noise': _noise, 'blur': _blur}


def apply_distortion(frames, kind, level, rng):
    """frames: uint8 (T, H, W); kind: uno di KINDS; level: 1..5; rng: numpy Generator."""
    if kind in (None, 'none') or level == 0:
        return frames
    if kind not in _FUNCS:
        raise ValueError(f'Distorsione sconosciuta: {kind}. Possibili: {KINDS}')
    if not 1 <= level <= len(LEVELS[kind]):
        raise ValueError(f'Livello {level} non valido per {kind} (1-{len(LEVELS[kind])})')
    return _FUNCS[kind](frames, LEVELS[kind][level - 1], rng)


def fixed_rng(filename, seed):
    """Generatore deterministico per un file: ogni modello vede esattamente la stessa distorsione."""
    name = filename.replace('\\', '/').split('/')[-1]
    return np.random.default_rng([seed, zlib.crc32(name.encode('utf-8'))])
