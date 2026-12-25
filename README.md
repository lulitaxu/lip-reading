# Lip Reading

Silent video in, text out. Mouth frames go through a 3D CNN, a bidirectional GRU reads them over time, and CTC turns that into characters. LipNet style, trained on the GRID corpus.

## Honest limits

GRID sentences follow one fixed grammar: command, colour, preposition, letter, digit, adverb. Example: `bin blue at f 2 now`. A model trained on GRID reads sentences like that. It does not read free conversation, Bangla, or random English. Papers report high accuracy on GRID because the grammar is narrow. Measured v2 result: trained on GRID speakers 1 to 4 (4,000 clips), validated on held-out speaker 5. Best validation CER 0.5724 at epoch 19, final 0.5903 at epoch 39, train loss 5.29 down to 1.34. That is a working prototype reading partial phrases on an unseen speaker, not an accurate reader yet.

No pretrained checkpoint is bundled in git (checkpoints are gitignored). The best v2 checkpoint is `lipnet-grid-epoch19.pt` from the Kaggle output; use epoch 19, not the final epoch 39 file. Public LipNet weights exist in old Keras repos, but their licenses and preprocessing do not match this code, so training is required. The notebook does it on a free GPU.

## Train on Colab or Kaggle

1. Open `notebooks/train_grid_colab.ipynb` in Colab.
2. Runtime, change runtime type, GPU.
3. Run all cells. It clones this repo, downloads GRID speakers 1 to 5 plus alignments from Zenodo, builds mouth crops, shows a mouth-crop montage to check before training, trains on speakers 1 to 4 with speaker 5 held out for validation, warm-starting from the epoch-10 checkpoint in Drive if present and running to epoch 40, prints train vs val character error rate every 5 epochs, and saves `checkpoints/lipnet-grid.pt` with a checkpoint to Drive every epoch.
4. Download that checkpoint file to your laptop into `checkpoints/`.
5. Widen `SPEAKERS` in the notebook for a better model. Each speaker is about 400 MB. Speaker 21 has no video.

Training on a 4 GB RAM laptop is not realistic. Inference on CPU is fine.

## Grammar snap decoder

GRID sentences fit fixed slots: command, colour, preposition, letter, digit, adverb. The snap decoder replaces each predicted word with the closest legal word for its slot, fixing spelling-level near misses without retraining. It cannot fix a wrong meaning.

On the 5 saved v2 validation examples (not the full 200-clip validation set), snap moved CER 0.5049 to 0.3495 and word error rate 0.8333 to 0.5667. Reproduce with `python scripts/evaluate_grammar_snap.py`, or score your own pairs with `--pairs pairs.json`.

## V3 training result

`notebooks/train_grid_kaggle_v3.ipynb` trained on speakers 1 to 9, validated on held-out speaker 10, ran 25 epochs (epochs 0 to 24), and warm-started from the v2 epoch-19 checkpoint. Kaggle run `bybllessed/train-grid-kaggle` Version 4 finished successfully. Best validation CER was 0.5869 raw and 0.621 grammar-snap at the epoch 9 evaluation. Final validation CER was 0.5907 raw and 0.6373 grammar-snap. Final logged training value was 1.3544 at epoch 24. Baseline before v3 training was 0.5944 raw and 0.6473 grammar-snap on speaker 10.

Grammar snap was worse than raw CER at every full 200-clip validation evaluation in v3, even though it helped on the 5 saved v2 examples. Do not claim snap helps on the full set. The v3 numbers are not directly comparable with the v2 best CER 0.5724, because v2 validated on held-out speaker 5 and v3 validated on held-out speaker 10. Over half the characters are still wrong on the unseen speaker, so this is still a working prototype, not an accurate reader.

The best v3 checkpoint is `lipnet-grid-best.pt` (54.94 MB on Kaggle). Checkpoints stay out of git.

## V4 training, ready to run

`notebooks/train_grid_kaggle_v4.ipynb` runs `scripts/train_grid_v4.py` on Kaggle GPU. It trains on 19 speakers (1 to 20 except held-out speaker 10, so CER compares directly with the v3 speaker-10 best CER 0.5869), 30 epochs, augmentation (horizontal flip, shift, brightness, speed, time mask), cosine learning rate with 2-epoch warmup at lr 3e-4, mixed precision, EMA weights evaluated beside raw weights every epoch, and the best raw-CER checkpoint saved as `lipnet-grid-v4-best.pt`. Grammar snap stays off. Attach the v3 best checkpoint as a Kaggle input to warm-start, or it starts fresh. Expect about 8 GB of GRID downloads and about 7 GB of mouth-crop cache on disk. The first v4 Kaggle run never trained: Zenodo alignment folders are mis-assigned beyond the known 5/6 swap (align s13 belongs to speaker 10, s10 to 11, s11 to 12, s12 to 13, 14/15 swapped, 18/19 swapped, s21 to 20), so speakers dropped out and val was empty. The script now maps every folder (verified by stem-set matching against each speaker zip), preflights all URLs, verifies 1000 clips per speaker with retry/resume, deletes zips after extraction, and fails before preprocessing if any speaker is short.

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
- `lipreading/preprocess.py` MediaPipe mouth crop, resize, normalize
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
