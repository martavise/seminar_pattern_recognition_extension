# -*- coding: utf-8 -*-
"""
Visual distortions applied to mouth crops (.npz) at load time.

The data arrives as a uint8 array with shape (T, 96, 96), i.e. before normalization
and the 88x88 crop. Each distortion is the same across all frames in the video
(same intensity), as it would be in a real recording.

Types and levels (1 = mild ... 5 = strong):
  noise      Gaussian noise, standard deviation in grayscale levels (0-255 scale)
  blur       Gaussian blur, sigma in pixels
"""
import zlib

import cv2
import numpy as np

KINDS = ('noise', 'blur')

LEVELS = {
    'noise':     [5, 10, 20, 35, 50],
    'blur':      [0.5, 1.0, 1.5, 2.5, 4.0],
}

CROP = 88          # side length of the region seen by the model (88x88 central/random crop)


def _noise(frames, sigma, rng):
    noisy = frames.astype(np.float32) + rng.normal(0.0, sigma, size=frames.shape).astype(np.float32)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def _blur(frames, sigma, rng):
    return np.stack([cv2.GaussianBlur(f, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                      borderType=cv2.BORDER_REFLECT) for f in frames])


_FUNCS = {'noise': _noise, 'blur': _blur}


def apply_distortion(frames, kind, level, rng):
    """frames: uint8 (T, H, W); kind: one of KINDS; level: 1..5; rng: numpy Generator."""
    if kind in (None, 'none') or level == 0:
        return frames
    if kind not in _FUNCS:
        raise ValueError(f'Distorsione sconosciuta: {kind}. Possibili: {KINDS}')
    if not 1 <= level <= len(LEVELS[kind]):
        raise ValueError(f'Livello {level} non valido per {kind} (1-{len(LEVELS[kind])})')
    return _FUNCS[kind](frames, LEVELS[kind][level - 1], rng)


def fixed_rng(filename, seed):
    """Deterministic generator for a file: every model sees exactly the same distortion."""
    name = filename.replace('\\', '/').split('/')[-1]
    return np.random.default_rng([seed, zlib.crc32(name.encode('utf-8'))])
