#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Controlla tutti i file .pkl dei landmark e trova quelli danneggiati
(ad esempio da uno spegnimento improvviso del PC: file pieni di zeri o troncati).

Senza --delete elenca soltanto i file danneggiati.
Con --delete li cancella: poi basta rilanciare lo script dei landmark, che
ricalcola solo i file mancanti, e infine il ritaglio della bocca.

Esempio:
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
    p = argparse.ArgumentParser(description='Trova (e cancella) i .pkl dei landmark danneggiati')
    p.add_argument('--landmark-dir', required=True)
    p.add_argument('--delete', action='store_true', help='cancella i file danneggiati e i .tmp rimasti')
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

    print(f'File validi: {n_ok}')
    print(f'File danneggiati: {len(bad)}')
    for b in bad:
        print('  ' + b)
    if tmp:
        print(f'File temporanei rimasti: {len(tmp)}')

    if args.delete:
        for f in bad + tmp:
            os.remove(f)
        print(f'Cancellati {len(bad) + len(tmp)} file. Ora rilancia lo script dei landmark.')
    elif bad or tmp:
        print('Per cancellarli rilancia con --delete')


if __name__ == '__main__':
    main()