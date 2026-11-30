#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Raccoglie i risultati di tutte le run di vsr_phm in due tabelle CSV.

Per ogni sottocartella di --runs-dir (es. runs\\glips_n4, runs\\glips_baseline):
  - accuratezza sul test del checkpoint migliore (ultima riga del log)
  - migliore accuratezza di validazione e relativa epoca
  - numero di parametri del modello (letti da ckpt.best.pth)
  - dimensione del file del checkpoint in MB (come la colonna "Size" del README)

Scrive:
  risultati.csv          una riga per run (tabella del confronto)
  curve_validazione.csv  accuratezza di validazione per epoca, una colonna per run

Se una run e' stata interrotta e ripresa, per ogni epoca viene tenuto l'ultimo
valore scritto nel log (cioe' quello della ripresa).

Esempio:
  python collect_results.py --runs-dir runs
"""
import argparse
import csv
import glob
import os
import re

import torch

VAL_RE = re.compile(r'val Epoch:\s*(\d+)\s+Loss val:\s*([\d.]+)\s+Acc val:\s*([\d.]+)')
TEST_RE = re.compile(r'Test time performance of best epoch:\s*([\d.]+)')
BUFFER_SUFFIXES = ('running_mean', 'running_var', 'num_batches_tracked')


def read_log(run_dir):
    logs = sorted(glob.glob(os.path.join(run_dir, '*_log.txt')))
    val, test = {}, None
    for log in logs:
        with open(log, encoding='utf-8', errors='replace') as f:
            for line in f:
                m = VAL_RE.search(line)
                if m:
                    val[int(m.group(1))] = float(m.group(3))
                m = TEST_RE.search(line)
                if m:
                    test = float(m.group(1))
    return val, test


def count_params(ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    except TypeError:  # versioni di torch senza weights_only
        ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt.get('model_state_dict', ckpt)
    return sum(t.numel() for k, t in sd.items()
               if torch.is_tensor(t) and not k.endswith(BUFFER_SUFFIXES))


def main():
    p = argparse.ArgumentParser(description='Tabella dei risultati delle run vsr_phm')
    p.add_argument('--runs-dir', default='runs', help='cartella che contiene le cartelle delle run')
    p.add_argument('--out', default='risultati.csv')
    p.add_argument('--curves-out', default='curve_validazione.csv')
    args = p.parse_args()

    rows, curves = [], {}
    for run_dir in sorted(d for d in glob.glob(os.path.join(args.runs_dir, '*')) if os.path.isdir(d)):
        name = os.path.basename(run_dir)
        val, test = read_log(run_dir)
        best_ckpt = os.path.join(run_dir, 'ckpt.best.pth')
        if not val and not os.path.isfile(best_ckpt):
            continue
        params = count_params(best_ckpt) if os.path.isfile(best_ckpt) else None
        size_mb = os.path.getsize(best_ckpt) / 2 ** 20 if os.path.isfile(best_ckpt) else None
        best_ep = max(val, key=val.get) if val else None
        rows.append({
            'run': name,
            'parametri_M': round(params / 1e6, 2) if params else '',
            'dimensione_MB': round(size_mb, 1) if size_mb else '',
            'epoche_completate': len(val),
            'migliore_acc_val_%': round(100 * val[best_ep], 2) if val else '',
            'epoca_migliore': best_ep if val else '',
            'acc_test_%': round(100 * test, 2) if test is not None else 'non ancora',
        })
        curves[name] = val

    if not rows:
        raise SystemExit(f'Nessuna run trovata in {args.runs_dir}')

    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    epochs = sorted({e for v in curves.values() for e in v})
    with open(args.curves_out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['epoca'] + list(curves))
        for e in epochs:
            w.writerow([e] + [round(100 * curves[r][e], 2) if e in curves[r] else '' for r in curves])

    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print('  '.join(k.ljust(widths[k]) for k in rows[0]))
    for r in rows:
        print('  '.join(str(r[k]).ljust(widths[k]) for k in r))
    print(f'\nTabella: {os.path.abspath(args.out)}')
    print(f'Curve:   {os.path.abspath(args.curves_out)}')


if __name__ == '__main__':
    main()
