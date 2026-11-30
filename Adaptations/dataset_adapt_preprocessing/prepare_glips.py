#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepara GLips nella struttura attesa dal codice vsr_phm (stile LRW).

Cosa fa:
  1. trova tutti i video .mp4 di ogni parola (cartella lipread_files/<parola>/...)
  2. crea una suddivisione train/val/test riproducibile (default: 50 val e 50 test per parola)
  3. ricrea la struttura   <out>/videos/<parola>/<partizione>/<nome>.mp4
     insieme ai file con lo stesso nome (es. .txt dei metadati, audio)
     usando hard link (nessuno spazio disco in piu') o, se non possibile, copie
  4. scrive:
       <out>/glips_files.csv              elenco per crop_mouth_from_video.py e glips_landmarks.py
       <out>/GLipsWordsSortedList.txt     file delle etichette per main.py (--label-path)
       <out>/word_mapping.csv             corrispondenza parola originale -> nome cartella

Per default le lettere tedesche vengono traslitterate (ae, oe, ue, ss) nei nomi di
cartelle e file: il codice originale apre file e video senza specificare la codifica,
e su Windows i caratteri non ASCII causano errori o esempi scartati in silenzio.
Usa --keep-umlauts per mantenerle.

Esempio (Windows):
  python prepare_glips.py --glips-dir "C:\\Users\\Benjamin\\Documents\\Marta\\GLips\\lipread_files" ^
                          --out-dir   "C:\\Users\\Benjamin\\Documents\\Marta\\GLips_lrw"
"""
import argparse
import csv
import os
import random
import shutil
import sys

TRANSLIT = {'ä': 'ae', 'ö': 'oe', 'ü': 'ue', 'ß': 'ss',
            'Ä': 'Ae', 'Ö': 'Oe', 'Ü': 'Ue'}


def to_ascii(s, keep_umlauts):
    if keep_umlauts:
        return s
    return ''.join(TRANSLIT.get(c, c) for c in s)


def link_or_copy(src, dst, force_copy):
    if os.path.exists(dst):
        return
    if not force_copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass  # disco diverso o file system senza hard link -> copia
    shutil.copy2(src, dst)


def parse_args():
    p = argparse.ArgumentParser(description='Prepara GLips in formato LRW per vsr_phm')
    p.add_argument('--glips-dir', required=True,
                   help='cartella che contiene le 500 cartelle delle parole (lipread_files)')
    p.add_argument('--out-dir', required=True, help='cartella di destinazione')
    p.add_argument('--words-file', default=None,
                   help='(opzionale) file di testo UTF-8 con le parole da usare, una per riga, '
                        'scritte come le cartelle originali. Se omesso usa tutte le parole.')
    p.add_argument('--n-val', type=int, default=50, help='esempi di validazione per parola')
    p.add_argument('--n-test', type=int, default=50, help='esempi di test per parola')
    p.add_argument('--seed', type=int, default=0, help='seme per una suddivisione riproducibile')
    p.add_argument('--keep-umlauts', action='store_true',
                   help='non traslitterare ä/ö/ü/ß nei nomi di cartelle e file')
    p.add_argument('--copy', action='store_true', help='copia i file invece di creare hard link')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.glips_dir):
        sys.exit(f'Cartella non trovata: {args.glips_dir}')

    words = sorted(d for d in os.listdir(args.glips_dir)
                   if os.path.isdir(os.path.join(args.glips_dir, d)))
    if args.words_file:
        with open(args.words_file, encoding='utf-8-sig') as f:
            wanted = [w.strip() for w in f if w.strip()]
        missing = [w for w in wanted if w not in words]
        if missing:
            sys.exit(f'Parole non trovate in {args.glips_dir}: {missing}')
        words = sorted(set(wanted))

    # nomi delle cartelle in uscita + controllo collisioni dopo la traslitterazione
    out_names = {w: to_ascii(w, args.keep_umlauts) for w in words}
    if len(set(out_names.values())) != len(out_names):
        sys.exit('Due parole diventano uguali dopo la traslitterazione: usa --keep-umlauts')

    video_root = os.path.join(args.out_dir, 'videos')
    os.makedirs(video_root, exist_ok=True)
    rng = random.Random(args.seed)
    csv_rows, mapping_rows = [], []
    n_files_total = 0

    for wi, word in enumerate(words, 1):
        wdir = os.path.join(args.glips_dir, word)
        # tutti i .mp4 della parola, anche in eventuali sottocartelle
        videos = []
        for root, _, files in os.walk(wdir):
            for fn in files:
                if fn.lower().endswith('.mp4'):
                    videos.append(os.path.join(root, fn))
        videos.sort()
        if len(videos) <= args.n_val + args.n_test:
            print(f'ATTENZIONE: "{word}" ha solo {len(videos)} video, saltata')
            continue

        rng.shuffle(videos)
        parts = (['val'] * args.n_val + ['test'] * args.n_test +
                 ['train'] * (len(videos) - args.n_val - args.n_test))

        used_stems = set()
        for src_video, part in zip(videos, parts):
            src_dir = os.path.dirname(src_video)
            src_stem = os.path.splitext(os.path.basename(src_video))[0]
            stem = to_ascii(src_stem, args.keep_umlauts).replace(' ', '_')
            # evita nomi duplicati (es. stesso nome in sottocartelle diverse)
            base, k = stem, 1
            while stem in used_stems:
                stem, k = f'{base}_{k}', k + 1
            used_stems.add(stem)

            dst_dir = os.path.join(video_root, out_names[word], part)
            os.makedirs(dst_dir, exist_ok=True)
            # video + tutti i file con lo stesso nome (metadati .txt, audio, ...)
            for fn in os.listdir(src_dir):
                fstem, ext = os.path.splitext(fn)
                if fstem == src_stem:
                    link_or_copy(os.path.join(src_dir, fn),
                                 os.path.join(dst_dir, stem + ext.lower()), args.copy)
                    n_files_total += 1
            csv_rows.append(f'{out_names[word]}/{part}/{stem},0')

        mapping_rows.append((word, out_names[word], len(videos)))
        print(f'[{wi}/{len(words)}] {word} -> {out_names[word]}: {len(videos)} video')

    labels = sorted(r[1] for r in mapping_rows)
    with open(os.path.join(args.out_dir, 'GLipsWordsSortedList.txt'), 'w',
              encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(labels) + '\n')
    with open(os.path.join(args.out_dir, 'glips_files.csv'), 'w',
              encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(csv_rows) + '\n')
    with open(os.path.join(args.out_dir, 'word_mapping.csv'), 'w',
              encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['parola_originale', 'cartella', 'n_video'])
        w.writerows(mapping_rows)

    print(f'\nFatto: {len(labels)} parole, {len(csv_rows)} video, {n_files_total} file collegati.')
    print(f'Etichette:      {os.path.join(args.out_dir, "GLipsWordsSortedList.txt")}  '
          f'(--num-classes {len(labels)})')
    print(f'Elenco video:   {os.path.join(args.out_dir, "glips_files.csv")}')


if __name__ == '__main__':
    main()
