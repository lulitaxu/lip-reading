# Lip Reading

Silent video in, text out. Mouth frames go through a 3D CNN, a bidirectional GRU reads them over time, and CTC turns that into characters. LipNet style, trained on the GRID corpus.

## Honest limits

GRID sentences follow one fixed grammar: command, colour, preposition, letter, digit, adverb. Example: `bin blue at f 2 now`. A model trained on GRID reads sentences like that. It does not read free conversation, Bangla, or random English. Papers report high accuracy on GRID because the grammar is narrow. This repo makes no accuracy claim until a checkpoint is trained and measured on held-out speakers.

No pretrained checkpoint is bundled. Public LipNet weights exist in old Keras repos, but their licenses and preprocessing do not match this code, so training is required. The notebook does it on a free GPU.

## Train on Colab or Kaggle

1. Open `notebooks/train_grid_colab.ipynb` in Colab.
2. Runtime, change runtime type, GPU.
3. Run all cells. It clones this repo, downloads GRID speakers 1 to 5 plus alignments from Zenodo, builds mouth crops, shows a mouth-crop montage to check before training, trains on speakers 1 to 4 with speaker 5 held out for validation, warm-starting from the epoch-10 checkpoint in Drive if present and running to epoch 40, prints train vs val character error rate every 5 epochs, and saves `checkpoints/lipnet-grid.pt` with a checkpoint to Drive every epoch.
4. Download that checkpoint file to your laptop into `checkpoints/`.
5. Widen `SPEAKERS` in the notebook for a better model. Each speaker is about 400 MB. Speaker 21 has no video.

Training on a 4 GB RAM laptop is not realistic. Inference on CPU is fine.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python infer.py --synthetic
python infer.py --video clip.mp4 --checkpoint checkpoints/lipnet-grid.pt
python infer.py --webcam --checkpoint checkpoints/lipnet-grid.pt
```

`--synthetic` needs no checkpoint or dataset. It proves frame shapes and CTC decoding end to end.

Webcam mode records about 3 seconds. Face the camera, good light, say one GRID-style sentence.

## Layout

- `lipreading/vocab.py` character set and encoding
- `lipreading/ctc.py` greedy CTC decoding
- `lipreading/preprocess.py` MediaPipe mouth crop, resize, normalize
- `lipreading/model.py` 3D CNN plus bidirectional GRU
- `infer.py` video file, webcam, and synthetic modes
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
