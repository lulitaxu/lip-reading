# Lip Reading

Silent video in, text out. Mouth frames go through a 3D CNN, a bidirectional GRU reads them over time, and CTC turns that into characters. LipNet style, trained on the GRID corpus.

## Honest limits

Safe claim today: I built a LipNet-style training and inference pipeline from scratch in PyTorch. It does not yet read lips reliably, even on GRID.

GRID sentences follow one fixed grammar: command, colour, preposition, letter, digit, adverb. Example: `bin blue at f two now`. It does not read free conversation, Bangla, or random English.

V1 to V3 are failed runs, not a working reader. Best reported CER was 0.5869 on a validation set that took the first 200 sorted clips, which are all "bin" sentences because GRID filenames start with the command letter. A constant no-video guess scores about 0.52 CER on all-bin simulated sentences and 0.62 on uniform GRID (`python scripts/no_video_baseline.py`), and a position-dependent bias-only CTC model that never sees a frame reaches about 1.24 loss, below the 1.34 to 1.35 training loss reported. The model is not measurably reading lips yet.

Likely cause, unproven as the whole story: notebooks installed mediapipe unpinned, current mediapipe has no `mp.solutions`, and the crop code silently fell back to a fixed crop at 72% of frame height. FaceMesh may never have run. Now mediapipe is pinned `<0.10.30` and missing FaceMesh raises instead of falling back, unless `LIP_ALLOW_FIXED_CROP=1` is set on purpose.

Next milestones, in order: inspect real mouth crops by eye, pass the 32-clip overfit test (`python scripts/overfit_32.py`, CER under 0.05, no augmentation), then 4 speakers, then all GRID with seeded random validation and the no-video baseline reported beside CER and WER. Do not spend GPU hours on v4 before the overfit test passes. Do not warm-start from v1 to v3 checkpoints.

No pretrained checkpoint is bundled in git (checkpoints are gitignored). Public LipNet weights exist in old Keras repos, but their licenses and preprocessing do not match this code.

## Train on Colab or Kaggle

1. Open `notebooks/train_grid_colab.ipynb` in Colab.
2. Runtime, change runtime type, GPU.
3. Run all cells. It clones this repo, downloads GRID speakers 1 to 5 plus alignments from Zenodo, builds mouth crops, shows a mouth-crop montage to check before training, trains on speakers 1 to 4 with speaker 5 held out for validation, warm-starting from the epoch-10 checkpoint in Drive if present and running to epoch 40, prints train vs val character error rate every 5 epochs, and saves `checkpoints/lipnet-grid.pt` with a checkpoint to Drive every epoch.
4. Download that checkpoint file to your laptop into `checkpoints/`.
5. Widen `SPEAKERS` in the notebook for a better model. Each speaker is about 400 MB. Speaker 21 has no video.

Training on a 4 GB RAM laptop is not realistic. Inference on CPU is fine.

## Grammar snap decoder

GRID sentences fit fixed slots: command, colour, preposition, letter, digit, adverb. The snap decoder replaces each predicted word with the closest legal word for its slot, fixing spelling-level near misses without retraining. It cannot fix a wrong meaning.

On the 5 saved v2 validation examples (not the full set), with digit words scored consistently on both sides, snap moved CER 0.4237 to 0.3983 and word error rate 0.8000 to 0.5667. Earlier numbers were a scoring bug: labels say "two", snap emitted "2". Snap now emits digit words. Whether snap helps on a full random validation set is untested; the old "snap hurts" claim is withdrawn. Reproduce with `python scripts/evaluate_grammar_snap.py`, or score your own pairs with `--pairs pairs.json`.

## V3 training result

`notebooks/train_grid_kaggle_v3.ipynb` trained on speakers 1 to 9, validated on held-out speaker 10, ran 25 epochs (epochs 0 to 24), and warm-started from the v2 epoch-19 checkpoint. Kaggle run `bybllessed/train-grid-kaggle` Version 4 finished successfully. Best validation CER was 0.5869 raw at the epoch 9 evaluation, on the all-bin first-200 validation set described above. Snap CER numbers from that run used the digit scoring bug and are withdrawn. Final logged training value was 1.3544 at epoch 24.

The v3 numbers are not comparable with v2, and neither beats the no-video baseline. Treat both as failed runs.

The best v3 checkpoint is `lipnet-grid-best.pt` (54.94 MB on Kaggle). Checkpoints stay out of git.

## V4 training, paused

`notebooks/train_grid_kaggle_v4.ipynb` runs `scripts/train_grid_v4.py` on Kaggle GPU. It trains on 19 speakers (1 to 20 except held-out speaker 10, so CER compares directly with the v3 speaker-10 best CER 0.5869), 30 epochs, augmentation (horizontal flip, shift, brightness, speed, time mask), cosine learning rate with 2-epoch warmup at lr 3e-4, mixed precision, EMA weights evaluated beside raw weights every epoch, and the best raw-CER checkpoint saved as `lipnet-grid-v4-best.pt`. Grammar snap stays off. Fresh start only; do not warm-start from v3. Validation is now a seeded random 200 clips with command counts and the constant baseline printed. Augmentation shift uses edge padding, not wraparound, and speed resampling keeps the full sentence. The speaker guard requires the exact speaker set at exactly 1000 clips each. Expect about 8 GB of GRID downloads and about 7 GB of mouth-crop cache on disk. The first v4 Kaggle run never trained: Zenodo alignment folders are mis-assigned beyond the known 5/6 swap (align s13 belongs to speaker 10, s10 to 11, s11 to 12, s12 to 13, 14/15 swapped, 18/19 swapped, s21 to 20), so speakers dropped out and val was empty. The script now maps every folder (verified by stem-set matching against each speaker zip), preflights all URLs, verifies 1000 clips per speaker with retry/resume, deletes zips after extraction, and fails before preprocessing if any speaker is short.

The v3 best checkpoint load test passes on CPU: `python scripts/smoke_checkpoint.py --checkpoint checkpoints/lipnet-grid-v3-best.pt` loads strict with 0 missing and 0 unexpected keys, 4,575,174 parameters, finite logits of shape (1, 75, 38).

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python infer.py --synthetic
python infer.py --video clip.mp4 --checkpoint checkpoints/lipnet-grid.pt
python infer.py --webcam --checkpoint checkpoints/lipnet-grid-epoch19.pt --grammar-snap
python demo.py
python demo.py --video clip.mp4
python demo.py --text "bin gren in d fife agan"
```

`--synthetic` needs no checkpoint or dataset. It proves frame shapes and CTC decoding end to end.

Webcam mode records about 3 seconds. Face the camera, good light, say one GRID-style sentence.

## Layout

- `lipreading/vocab.py` character set and encoding
- `lipreading/ctc.py` greedy CTC decoding
- `lipreading/preprocess.py` mouth crop (strict FaceMesh, pinned mediapipe), resize, normalize
- `scripts/overfit_32.py` 32-clip overfit gate
- `scripts/no_video_baseline.py` constant-guess CER baseline
- `lipreading/model.py` 3D CNN plus bidirectional GRU
- `infer.py` video file, webcam, and synthetic modes
- `demo.py` raw vs grammar-snap demo, synthetic by default
- `lipreading/grammar.py` GRID grammar snap decoder
- `scripts/evaluate_grammar_snap.py` raw vs snap CER/WER scorer
- `notebooks/train_grid_kaggle_v3.ipynb` speakers 1 to 10 v3 training
- `notebooks/train_grid_colab.ipynb` GRID download, training, export
- `tests/test_pipeline.py` pipeline tests

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Credits

- GRID corpus, University of Sheffield, Cooke et al. Dataset via Zenodo record 3625687.
- LipNet architecture, Assael et al., "LipNet: End-to-End Sentence-level Lipreading", 2016.
- PyTorch, OpenCV, MediaPipe, NumPy.
