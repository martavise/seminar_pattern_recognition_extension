#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Checks all landmark .pkl files and finds those that are damaged
(for example, because of an unexpected PC shutdown: files filled with zeros or truncated).

Without --delete, it only lists the damaged files.
With --delete, it removes them. Then rerun the landmark script, which
recalculates only the missing files, followed by the mouth-cropping script.

Example:
  python check_landmarks.py --landmark-dir "C:\\...\\GLips_lrw\\landmarks"
  python check_landmarks.py --landmark-dir "C:\\...\\GLips_lrw\\landmarks" --delete
"""
import argparse
import os
import pickle

import numpy as np


def is_valid(path):
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f)
    except Exception:
        return False
    if not isinstance(data, list) or len(data) == 0:
        return False
    return all(x is None or (isinstance(x, np.ndarray) and x.shape == (68, 2)) for x in data)


def main():
    p = argparse.ArgumentParser(description='Find (and delete) damaged landmark .pkl files')
    p.add_argument('--landmark-dir', required=True)
    p.add_argument('--delete', action='store_true', help='delete damaged files and leftover .tmp files')
    args = p.parse_args()

    n_ok, bad, tmp = 0, [], []
    for root, _, files in os.walk(args.landmark_dir):
        for fn in files:
            path = os.path.join(root, fn)
            if fn.endswith('.pkl.tmp'):
                tmp.append(path)
            elif fn.endswith('.pkl'):
                if is_valid(path):
                    n_ok += 1
                else:
                    bad.append(path)

    print(f'Valid files: {n_ok}')
    print(f'Damaged files: {len(bad)}')
    for b in bad:
        print('  ' + b)
    if tmp:
        print(f'Leftover temporary files: {len(tmp)}')

    if args.delete:
        for f in bad + tmp:
            os.remove(f)
        print(f'Deleted {len(bad) + len(tmp)} files. Now rerun the landmark script.')
    elif bad or tmp:
        print('To delete them, rerun with --delete')


if __name__ == '__main__':
    main()