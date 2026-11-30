#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepares GLips in the structure expected by the vsr_phm code (LRW style).

What it does:
  1. Finds all .mp4 videos for each word (lipread_files/<word>/... directory).
  2. Creates a reproducible train/val/test split (default: 50 val and 50 test per word).
  3. Recreates the structure <out>/videos/<word>/<partition>/<name>.mp4
     together with files sharing the same name (e.g. metadata .txt files or audio),
     using hard links (no additional disk space) or copies if hard links are unavailable.
  4. Writes:
       <out>/glips_files.csv              list for crop_mouth_from_video.py and glips_landmarks.py
       <out>/GLipsWordsSortedList.txt     label file for main.py (--label-path)
       <out>/word_mapping.csv             mapping from original word -> folder name

By default, German letters are transliterated (ae, oe, ue, ss) in directory and file names.
The original code opens files and videos without specifying an encoding, and on Windows
non-ASCII characters cause errors or silently discarded samples.
Use --keep-umlauts to preserve them.

Example (Windows):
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
            pass  # different disk or file system without hard-link support -> copy
    shutil.copy2(src, dst)


def parse_args():
    p = argparse.ArgumentParser(description='Prepare GLips in LRW format for vsr_phm')
    p.add_argument('--glips-dir', required=True,
                   help='folder containing the 500 word directories (lipread_files)')
    p.add_argument('--out-dir', required=True, help='destination folder')
    p.add_argument('--words-file', default=None,
                   help='(optional) UTF-8 text file containing one word per line, '
                        'written as in the original directories. If omitted, uses all words.')
    p.add_argument('--n-val', type=int, default=50, help='validation samples per word')
    p.add_argument('--n-test', type=int, default=50, help='test samples per word')
    p.add_argument('--seed', type=int, default=0, help='seed for a reproducible split')
    p.add_argument('--keep-umlauts', action='store_true',
                   help='do not transliterate ä/ö/ü/ß in directory and file names')
    p.add_argument('--copy', action='store_true', help='copy files instead of creating hard links')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.glips_dir):
        sys.exit(f'Folder not found: {args.glips_dir}')

    words = sorted(d for d in os.listdir(args.glips_dir)
                   if os.path.isdir(os.path.join(args.glips_dir, d)))
    if args.words_file:
        with open(args.words_file, encoding='utf-8-sig') as f:
            wanted = [w.strip() for w in f if w.strip()]
        missing = [w for w in wanted if w not in words]
        if missing:
            sys.exit(f'Words not found in {args.glips_dir}: {missing}')
        words = sorted(set(wanted))

    # Output directory names and collision check after transliteration
    out_names = {w: to_ascii(w, args.keep_umlauts) for w in words}
    if len(set(out_names.values())) != len(out_names):
        sys.exit('Two words become identical after transliteration: use --keep-umlauts')

    video_root = os.path.join(args.out_dir, 'videos')
    os.makedirs(video_root, exist_ok=True)
    rng = random.Random(args.seed)
    csv_rows, mapping_rows = [], []
    n_files_total = 0

    for wi, word in enumerate(words, 1):
        wdir = os.path.join(args.glips_dir, word)
        # All .mp4 files for the word, including those in subdirectories
        videos = []
        for root, _, files in os.walk(wdir):
            for fn in files:
                if fn.lower().endswith('.mp4'):
                    videos.append(os.path.join(root, fn))
        videos.sort()
        if len(videos) <= args.n_val + args.n_test:
            print(f'WARNING: "{word}" has only {len(videos)} videos, skipped')
            continue

        rng.shuffle(videos)
        parts = (['val'] * args.n_val + ['test'] * args.n_test +
                 ['train'] * (len(videos) - args.n_val - args.n_test))

        used_stems = set()
        for src_video, part in zip(videos, parts):
            src_dir = os.path.dirname(src_video)
            src_stem = os.path.splitext(os.path.basename(src_video))[0]
            stem = to_ascii(src_stem, args.keep_umlauts).replace(' ', '_')
            # Avoid duplicate names (e.g. the same name in different subdirectories)
            base, k = stem, 1
            while stem in used_stems:
                stem, k = f'{base}_{k}', k + 1
            used_stems.add(stem)

            dst_dir = os.path.join(video_root, out_names[word], part)
            os.makedirs(dst_dir, exist_ok=True)
            # Video and all files with the same name (metadata .txt, audio, ...)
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
        w.writerow(['original_word', 'folder', 'n_videos'])
        w.writerows(mapping_rows)

    print(f'\nDone: {len(labels)} words, {len(csv_rows)} videos, {n_files_total} linked files.')
    print(f'Labels:         {os.path.join(args.out_dir, "GLipsWordsSortedList.txt")}  '
          f'(--num-classes {len(labels)})')
    print(f'Video list:     {os.path.join(args.out_dir, "glips_files.csv")}')


if __name__ == '__main__':
    main()
