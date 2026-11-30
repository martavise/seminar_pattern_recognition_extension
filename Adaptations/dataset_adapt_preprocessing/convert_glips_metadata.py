#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Converts GLips .txt metadata into the format read by vsr_phm's lipreading/dataset.py.

The original code (LRW format) reads the word duration as follows:
    float( info[4].split(‘ ’)[1] )      # fifth line, second element
while GLips reports it on the fourth line as
    “Duration of utterance in seconds: 0.539”

The script reads the .txt files from the “videos” folder created by prepare_glips.py and writes
NEW files to a separate folder (the .txt files in “videos” are linked to the original
GLips files: 

    Text: <word>
    Start: <startpoint (in seconds) in the original video>
    End: <endpoint (in seconds) in the original video>
    Source: GLips
    Duration: <duration> seconds

example (Windows):
  python convert_glips_metadata.py --video-dir "C:\\...\\GLips_lrw\\videos" ^
                                   --out-dir   "C:\\...\\GLips_lrw\\annotations"
Then in main.py:  --annonation-direc "C:\\...\\GLips_lrw\\annotations"
"""
import argparse
import os
import re
import sys

NUM = r'([-+]?\d+(?:[.,]\d+)?)'
PATTERNS = {
    'start': re.compile(r'^\s*Start\s*time.*?:\s*' + NUM, re.I),
    'end': re.compile(r'^\s*End\s*time.*?:\s*' + NUM, re.I),
    'duration': re.compile(r'^\s*Duration.*?:\s*' + NUM, re.I),
}


def read_text(path):
    raw = open(path, 'rb').read()
    for enc in ('utf-8-sig', 'cp1252', 'latin-1'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='replace')


def parse(path):
    values = {}
    for line in read_text(path).splitlines():
        for key, pat in PATTERNS.items():
            if key not in values:
                m = pat.match(line)
                if m:
                    values[key] = float(m.group(1).replace(',', '.'))
    if 'duration' not in values and 'start' in values and 'end' in values:
        values['duration'] = values['end'] - values['start']
    return values


def main():
    p = argparse.ArgumentParser(description='Metadati GLips -> formato atteso da vsr_phm')
    p.add_argument('--video-dir', required=True, help='cartella videos creata da prepare_glips.py')
    p.add_argument('--out-dir', required=True, help='nuova cartella per i metadati convertiti')
    args = p.parse_args()

    if os.path.abspath(args.out_dir) == os.path.abspath(args.video_dir):
        sys.exit('--out-dir deve essere diversa da --video-dir (i .txt sono collegati agli originali)')

    n_ok, bad = 0, []
    for root, _, files in os.walk(args.video_dir):
        for fn in files:
            if not fn.lower().endswith('.txt'):
                continue
            src = os.path.join(root, fn)
            rel = os.path.relpath(src, args.video_dir)          # parola/partizione/nome.txt
            word = rel.replace('\\', '/').split('/')[0]
            vals = parse(src)
            dur = vals.get('duration')
            if dur is None or not (0 < dur < 1.16 + 1e-6):
                bad.append(f'{rel}  (durata letta: {dur})')
                # durata mancante -> 1.16 s (intera clip): l'augmentation non taglia nulla,
                # cosi' il video resta utilizzabile e l'addestramento non si blocca
                dur = 1.16 if dur is None else min(max(dur, 0.04), 1.16)
            dst = os.path.join(args.out_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'w', encoding='utf-8', newline='\n') as f:
                f.write(f'Text: {word}\n'
                        f'Start: {vals.get("start", -1):.3f}\n'
                        f'End: {vals.get("end", -1):.3f}\n'
                        f'Source: GLips\n'
                        f'Duration: {dur:.3f} seconds\n')
            n_ok += 1

    print(f'Convertiti: {n_ok} file in {args.out_dir}')
    if bad:
        log = os.path.join(args.out_dir, 'metadati_problematici.txt')
        with open(log, 'w', encoding='utf-8') as f:
            f.write('\n'.join(bad) + '\n')
        print(f'ATTENZIONE: {len(bad)} file con durata mancante o anomala, elenco in {log}')


if __name__ == '__main__':
    main()
