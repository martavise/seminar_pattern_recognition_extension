#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Valuta in serie piu' modelli sul test set con tutte le distorsioni e tutti i livelli,
lanciando main.py --test per ogni combinazione, e raccoglie i risultati in un CSV.

Il file dei modelli (--models-file) ha una riga per modello, nel formato
    nome ; percorso del checkpoint ; opzioni del modello
ad esempio
    baseline ; runs\\glips_baseline\\ckpt.best.pth ;
    n4       ; runs\\glips_n4\\ckpt.best.pth       ; --h --n 4
    n16      ; runs\\glips_n16\\ckpt.best.pth      ; --h --n 16
    n16_aware; runs\\glips_n16_aware\\ckpt.best.pth; --h --n 16
Le opzioni devono essere le stesse usate per addestrare quel modello (--h, --n, --f, --ablate_b, ...).
Le righe che iniziano con # vengono ignorate.

Lo script si puo' interrompere e rilanciare: le combinazioni gia' presenti nel CSV vengono saltate.

Esempio:
  python run_distortion_eval.py --models-file modelli.txt --data-dir "C:\\...\\rois" ^
      --annonation-direc "C:\\...\\annotations" --label-path "C:\\...\\GLipsWordsSortedList.txt"
"""
import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time

ACC_RE = re.compile(r'Test-time performance on partition test.*?Loss:\s*([\d.]+)\s+Acc:\s*([\d.]+)')


def parse_args():
    p = argparse.ArgumentParser(description='Valutazione di robustezza alle distorsioni')
    p.add_argument('--models-file', required=True)
    p.add_argument('--config-path', default=os.path.join('configs', 'resnet_dctcn.json'))
    p.add_argument('--data-dir', required=True)
    p.add_argument('--annonation-direc', required=True)
    p.add_argument('--label-path', required=True)
    p.add_argument('--num-classes', type=int, default=500)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--kinds', nargs='+', default=['noise', 'blur'])
    p.add_argument('--levels', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    p.add_argument('--seed', type=int, default=0, help='seme delle distorsioni (uguale per tutti i modelli)')
    p.add_argument('--out', default='risultati_distorsioni.csv')
    p.add_argument('--eval-dir', default='runs_eval', help='cartella per i log delle valutazioni')
    return p.parse_args()


def read_models(path):
    models = []
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [x.strip() for x in line.split(';')]
            if len(parts) < 2:
                raise SystemExit(f'Riga non valida in {path}: {line}')
            name, ckpt = parts[0], parts[1]
            opts = shlex.split(parts[2], posix=False) if len(parts) > 2 and parts[2] else []
            if not os.path.isfile(ckpt):
                raise SystemExit(f'Checkpoint non trovato per {name}: {ckpt}')
            models.append((name, ckpt, opts))
    return models


def main():
    args = parse_args()
    models = read_models(args.models_file)
    combos = [('none', 0)] + [(k, l) for k in args.kinds for l in args.levels]

    done = set()
    if os.path.isfile(args.out):
        with open(args.out, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                done.add((r['modello'], r['distorsione'], int(r['livello'])))
    new_file = not os.path.isfile(args.out)

    todo = [(m, k, l) for m in models for (k, l) in combos if (m[0], k, l) not in done]
    print(f'Valutazioni da fare: {len(todo)} (gia\' fatte: {len(done)})')

    with open(args.out, 'a', newline='', encoding='utf-8') as fout:
        w = csv.writer(fout)
        if new_file:
            w.writerow(['modello', 'distorsione', 'livello', 'acc_test_%', 'loss_test'])
        for i, ((name, ckpt, opts), kind, level) in enumerate(todo, 1):
            cmd = [sys.executable, 'main.py',
                   '--config-path', args.config_path,
                   '--data-dir', args.data_dir,
                   '--annonation-direc', args.annonation_direc,
                   '--label-path', args.label_path,
                   '--num-classes', str(args.num_classes),
                   '--workers', str(args.workers),
                   '--model-path', ckpt, '--test',
                   '--expn', os.path.join(args.eval_dir, name),
                   '--distortion', kind, '--distortion-level', str(level),
                   '--distortion-seed', str(args.seed)] + opts
            t0 = time.time()
            print(f'[{i}/{len(todo)}] {name}  {kind} livello {level} ...', flush=True)
            res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
            m = ACC_RE.search(res.stdout + res.stderr)
            if res.returncode != 0 or not m:
                print('  ERRORE, ultime righe dell\'output:')
                print('\n'.join((res.stdout + res.stderr).strip().splitlines()[-15:]))
                raise SystemExit('Valutazione interrotta: correggi l\'errore e rilancia (riprende da qui).')
            loss, acc = float(m.group(1)), float(m.group(2))
            w.writerow([name, kind, level, round(100 * acc, 2), round(loss, 4)])
            fout.flush()
            print(f'  acc {100 * acc:.2f}%  ({time.time() - t0:.0f} s)')

    print(f'\nRisultati in {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
