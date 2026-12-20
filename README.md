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

## V3 training plan

`notebooks/train_grid_kaggle_v3.ipynb` trains on speakers 1 to 9 (about 9,000 clips), validates on held-out speaker 10, runs 25 epochs, warm-starts from the epoch-19 checkpoint if attached as a Kaggle input, reports raw and grammar-snap CER, and saves `lipnet-grid-best.pt` at the best validation eval point. Check Kaggle GPU quota and session limits before starting. V2 plateaued after about epoch 15, so more speakers is the lever, not more epochs on the same speakers.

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
