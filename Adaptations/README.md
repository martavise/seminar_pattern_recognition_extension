# VSR with Compact Hypercomplex Networks on GLips

This repository adapts the official code of

> I. I. Panagos, G. Sfikas, C. Nikou, *Visual Speech Recognition Using Compact Hypercomplex Neural Networks*, Pattern Recognition Letters, 2024 — [code](https://github.com/jpanagos/vsr_phm)

to the German word-level lip-reading dataset **GLips**, and extends it with a study of **robustness to visual distortions** (evaluation-only and distortion-aware training).

The model, the configuration and the training recipe are **unchanged** with respect to the original repository. All changes concern data preparation, Windows compatibility, the distortion extension and result analysis. They are listed in detail below.

---

## Contents

1. [Overview of changes](#1-overview-of-changes)
2. [Unchanged components](#2-unchanged-components)
3. [Requirements](#3-requirements)
4. [Pipeline](#4-pipeline)
5. [Distortion extension](#5-distortion-extension)
6. [Result analysis](#6-result-analysis)
7. [Design decisions and limitations](#7-design-decisions-and-limitations)
8. [Licences and citations](#8-licences-and-citations)

---

## 1. Overview of changes

Files are grouped by experimental phase. **New** = written for this project; **Modified** = file of the original repository with changes.

### 1.1 GLips dataset adaptation (new files, `preprocessing/`)

| File | Purpose |
|---|---|
| `prepare_glips.py` | Reorganises GLips into the LRW-style layout `<word>/<partition>/<clip>` expected by the code (hard links, no extra disk space). Builds a reproducible train/val/test split (default: 50 val + 50 test clips per word, seed 0). Transliterates German umlauts (ä→ae, ö→oe, ü→ue, ß→ss) in folder and file names. Writes the file list `glips_files.csv`, the label file `GLipsWordsSortedList.txt` and `word_mapping.csv` (original word → folder name). |
| `landmarks_deutsch.py` | Computes 68-point facial landmarks with [face-alignment](https://github.com/1adrianb/face-alignment) (SFD detector + 2D FAN) on GPU and saves one `.pkl` per clip in the exact format read by the original `crop_mouth_from_video.py` (a list with one `(68, 2)` array or `None` per frame). Keeps the largest face per frame, writes files atomically and can be interrupted and resumed. |
| `check_landmarks.py` | Finds (and with `--delete` removes) corrupted landmark files, e.g. after a power loss, so that they can be recomputed. |
| `convert_glips_metadata.py` | Converts GLips metadata `.txt` files into the LRW format read by `lipreading/dataset.py` (word duration on line 5: `Duration: <s> seconds`). Writes new files in a separate folder, since the files in the reorganised dataset are hard links to the original GLips files. Missing or anomalous durations fall back to 1.16 s (whole clip) and are listed in `metadati_problematici.txt`. |
| `view_crops.py` | Saves a grid of random mouth crops (`.npz`) as a PNG for visual inspection. |



### 1.2 Distortion extension (`vsr_phm_distorsioni/`)

| File | Type | Purpose |
|---|---|---|
| `lipreading/distortions.py` | new | Gaussian noise and Gaussian blur, 5 levels each (see [§5](#5-distortion-extension)). |
| `lipreading/dataset.py` | modified | Applies distortions when a clip is loaded: random type and level during training (distortion-aware mode), fixed and deterministic on the test set, never on the validation set. Includes the Windows fix of §1.2. |
| `lipreading/dataloaders.py` | modified | Passes the distortion parameters to the dataset (test partition only for evaluation distortions). |
| `main.py` | modified | New command-line options (`--distortion`, `--distortion-level`, `--distortion-seed`, `--train-distort-p`, `--train-distort-kinds`); the distortion type and level are written in the test log line. Without these options the behaviour is identical to the original. |
| `run_distortion_eval.py` | new | Evaluates a list of models on the clean test set and on every distortion type and level, calling `main.py --test`, and collects the results in a CSV. Resumable. |
| `preview_distortions.py` | new | Produces a figure showing one mouth crop under every distortion type and level. |

### 1.3 Analysis (new files)

| File | Purpose |
|---|---|
| `collect_results.py` | Reads the logs and best checkpoints of all runs in a folder and writes `risultati.csv` (parameters, checkpoint size, completed epochs, best validation accuracy, test accuracy) and `curve_validazione.csv` (validation accuracy per epoch). For resumed runs, the most recent value of each epoch is kept. |
| `modelli.txt` | List of models evaluated by `run_distortion_eval.py` (name; checkpoint; model options). |

---

## 2. Unchanged components

The following parts of the original repository are used **as they are**:

- **Model**: ResNet-18 visual back-end, DC-TCN temporal model and parameterized hypercomplex (PHM) layers (`lipreading/models/`, `lipreading/model.py`).
- **Configuration**: `configs/resnet_dctcn.json`.
- **Training recipe**: AdamW, learning rate 3e-4 with cosine schedule, batch size 32, mixup (α = 0.4), random crop 88×88, horizontal flip, time masking, variable-length augmentation; best checkpoint selected on validation accuracy and evaluated on the test set at the end of training.
- **Mouth cropping**: `preprocessing/crop_mouth_from_video.py`, `dataloader.py`, `transform.py` (landmark interpolation and smoothing, alignment to the mean face, 96×96 grayscale crops).

The only training setting that differs from the paper is the **number of epochs** (40 and 100, see [§7](#7-design-decisions-and-limitations)).

---

## 3. Requirements

- Python 3.11 (tested; the original code targets 3.7)
- PyTorch with CUDA support (install it first, from the selector on [pytorch.org](https://pytorch.org/get-started/locally/))
- `pip install -r requirements.txt` (original requirements)
- `pip install face-alignment` (only for landmark extraction)

Tested on Windows 11 with NVIDIA RTX 4080 and RTX 3090 GPUs.

**Windows notes**

- If PyTorch fails with *"An Application Control policy has blocked this file"*, Windows Smart App Control is blocking a PyTorch DLL.
- Run each command on a single line in PowerShell.

---

## 4. Pipeline

Paths in angle brackets are placeholders. `<GLIPS>` is the folder containing the 500 GLips word folders (`lipread_files`); `<OUT>` is the working folder for the prepared data.

### 4.1 Prepare the dataset

```
python preprocessing/prepare_glips.py --glips-dir <GLIPS> --out-dir <OUT>
```

Output: `<OUT>/videos/<word>/<partition>/<clip>.mp4` (+ metadata), `<OUT>/glips_files.csv`, `<OUT>/GLipsWordsSortedList.txt`, `<OUT>/word_mapping.csv`.

Options: `--words-file` (subset of words), `--n-val`, `--n-test`, `--seed`, `--keep-umlauts`, `--copy`.

### 4.2 Facial landmarks

```
python preprocessing/glips_landmarks.py --video-dir <OUT>/videos --csv <OUT>/glips_files.csv --landmark-dir <OUT>/landmarks
```

Use `--partition test` for a quick trial on the test set first. Re-running the command skips clips already processed. After an unexpected shutdown, check and remove corrupted files, then re-run the command above:

```
python preprocessing/check_landmarks.py --landmark-dir <OUT>/landmarks --delete
```

### 4.3 Mouth crops (original script)

```
python preprocessing/crop_mouth_from_video.py --video-direc <OUT>/videos --landmark-direc <OUT>/landmarks --filename-path <OUT>/glips_files.csv --save-direc <OUT>/rois --convert-gray
```

Visual check:

```
python preprocessing/view_crops.py --rois-dir <OUT>/rois --out crops_check.png
```

### 4.4 Metadata conversion

```
python preprocessing/convert_glips_metadata.py --video-dir <OUT>/videos --out-dir <OUT>/annotations
```

### 4.5 Training and testing

Each command trains, validates after every epoch and tests the best checkpoint at the end. Example for N = 4:

```
python main.py --config-path configs/resnet_dctcn.json --data-dir <OUT>/rois --annonation-direc <OUT>/annotations --label-path <OUT>/GLipsWordsSortedList.txt --num-classes 500 --h --n 4 --epochs 40 --workers 4 --expn runs/glips_n4
```

- Other compression levels: change `--n` (2, 4, 8, 16) and `--expn`.
- Real-valued baseline: remove `--h --n <N>`.
- **Resume** an interrupted run: same command plus `--model-path runs/<run>/ckpt.pth --init-epoch 1`, keeping `--epochs`, `--h` and `--n` unchanged.

Runs performed:

| Group | Models | Epochs |
|---|---|---|
| Reproduction | baseline, N = 2, 4, 8, 16 | 40 |
| Long training | baseline, N = 2, 4, 16 | 100 |
| Distortion-aware training | N = 4, N = 16 | 40 |

---

## 5. Distortion extension

Distortions are applied to the mouth crops (`uint8`, 96×96) **when they are loaded**, before normalisation and cropping to 88×88. Files on disk are never modified. Each distortion is the same on all 29 frames of a clip.

| Type | Parameter | Levels 1 → 5 |
|---|---|---|
| `noise` | Gaussian noise, standard deviation (grey levels, 0–255) | 5, 10, 20, 35, 50 |
| `blur` | Gaussian blur, σ (pixels) | 0.5, 1.0, 1.5, 2.5, 4.0 |

Levels are defined at the top of `lipreading/distortions.py`.

Preview:

```
python preview_distortions.py --npz <OUT>/rois/<word>/test/<clip>.npz
```

### 5.1 Evaluation-only (robustness of trained models)

1. List the models in `modelli.txt`, one per line: `name ; checkpoint ; options used in training`.

   ```
   baseline ; runs/glips_baseline/ckpt.best.pth ;
   n4       ; runs/glips_n4/ckpt.best.pth       ; --h --n 4
   n16      ; runs/glips_n16/ckpt.best.pth      ; --h --n 16
   ```

2. Run the evaluation (clean test set + 2 types × 5 levels per model):

   ```
   python run_distortion_eval.py --models-file modelli.txt --data-dir <OUT>/rois --annonation-direc <OUT>/annotations --label-path <OUT>/GLipsWordsSortedList.txt
   ```

   Results: `risultati_distorsioni.csv` (model, distortion, level, test accuracy, test loss). Re-running skips combinations already evaluated.

A single evaluation can also be run directly with `main.py --test --model-path <ckpt> --distortion noise --distortion-level 3`.

### 5.2 Distortion-aware training

Add `--train-distort-p 0.5` to the training command: each training clip is distorted with probability 0.5, with a random type and a random level (1–5).

```
python main.py --config-path configs/resnet_dctcn.json --data-dir <OUT>/rois --annonation-direc <OUT>/annotations --label-path <OUT>/GLipsWordsSortedList.txt --num-classes 500 --h --n 16 --epochs 40 --workers 4 --expn runs/glips_n16_aware --train-distort-p 0.5
```

`--train-distort-kinds` restricts the distortion types used in training (e.g. `--train-distort-kinds noise`, to test generalisation to an unseen distortion).

---

## 6. Result analysis

```
python collect_results.py --runs-dir runs
```

Run it once per folder containing runs. It writes `risultati.csv` and `curve_validazione.csv`.

Sanity checks:

- the parameter counts must match the original paper (26.72 M, 13.82 M, 7.44 M, 4.84 M for N = 2, 4, 8, 16) and do not depend on the number of epochs or on distortion-aware training;
- validation and test accuracy should be close, since both partitions are random samples of the same data.

---

## 7. Design decisions and limitations

- **Split.** GLips has no official split. A random split with 50 validation and 50 test clips per word is used (seed 0). As in the original GLips paper, the split is **not speaker-independent**.
- **Transliteration.** Umlauts are transliterated in folder and file names to avoid encoding problems on Windows, where the original code opens files without specifying an encoding. `word_mapping.csv` keeps the correspondence with the original words.
- **Landmarks.** LRW landmarks are distributed with the original TCN repository; GLips landmarks were computed with face-alignment (SFD + FAN). Clips with no detected face in any frame are skipped by the cropping script.
- **Epochs.** The paper trains for 100 epochs. Runs with 40 epochs were used for the full comparison for time reasons; selected configurations were repeated with 100 epochs. All runs within a comparison share the same number of epochs.
- **Validation set.** The validation set is always clean, also in distortion-aware training, so that the best checkpoint is selected with the same criterion in all configurations. The automatic test at the end of training is also clean.
- **Deterministic test distortions.** On the test set, the random state of each distortion depends only on the clip file name and a fixed seed (`--distortion-seed`): every model sees exactly the same distorted inputs.
- **Distortions on crops, not on raw videos.** Distorting the mouth crops isolates the robustness of the model. Distorting the raw videos would also affect face detection and landmark estimation (robustness of the whole pipeline) and would require repeating landmark extraction and cropping for every distortion level.
- **Normalisation.** The input normalisation constants (mean 0.421, std 0.165) were computed by the original authors on LRW and are kept unchanged.
- **Single runs.** Each configuration was trained once. Differences of about one percentage point or less between configurations may be due to random variation.

---

## 8. Licences and citations

- Original code: [jpanagos/vsr_phm](https://github.com/jpanagos/vsr_phm), CC BY-NC 4.0. It builds on [mpc001/Lipreading_using_Temporal_Convolutional_Networks](https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks).
- GLips dataset: [Universität Hamburg](https://www.fdr.uni-hamburg.de/record/10048), CC BY-NC-ND 4.0 (non-commercial use; the processed dataset must not be redistributed).
- LRW dataset: BBC licence agreement, research use.

```bibtex
@article{S0167865524002587,
  title   = {Visual Speech Recognition Using Compact Hypercomplex Neural Networks},
  author  = {Panagos, Iason Ioannis and Sfikas, Giorgos and Nikou, Christophoros},
  journal = {Pattern Recognition Letters},
  year    = {2024},
  doi     = {10.1016/j.patrec.2024.09.002}
}

@inproceedings{schwiebert2022glips,
  title     = {A Multimodal German Dataset for Automatic Lip Reading Systems and Transfer Learning},
  author    = {Schwiebert, Gerald and Weber, Cornelius and Qu, Leyuan and Siqueira, Henrique and Wermter, Stefan},
  booktitle = {Proceedings of the Thirteenth Language Resources and Evaluation Conference (LREC)},
  year      = {2022}
}
```
## 9. LLM usage
Claude.ai was used to better layout the markdowns and help in the debugging phase