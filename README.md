# Lip Reading

Silent video in, text out. Mouth frames go through a 3D CNN, a bidirectional GRU reads them over time, and CTC turns that into characters. LipNet style, trained on the GRID corpus.

## Honest limits

Safe claim today: I built a LipNet-style training and inference pipeline from scratch in PyTorch. It does not yet read lips reliably, even on GRID.

GRID sentences follow one fixed grammar: command, colour, preposition, letter, digit, adverb. Example: `bin blue at f two now`. It does not read free conversation, Bangla, or random English.

V1 to V3 are failed runs, not a working reader. The v3 CER previously quoted is withdrawn and unverified (see V3 section). No-video baselines on simulated GRID (`python scripts/no_video_baseline.py`): fixed real sentence 0.62 uniform / 0.52 all-bin, best real sentence searched on the same texts 0.57 / 0.49, optimized non-sentence constant searched on the same texts 0.52 / 0.44. The optimized constant is a blind upper bound, not a held-out baseline, and a model must beat it to count as reading lips. and a position-dependent bias-only CTC model that never sees a frame reaches about 1.24 loss, below the 1.34 to 1.35 training loss reported. The model is not measurably reading lips yet.

Likely cause, unproven as the whole story: notebooks installed mediapipe unpinned, current mediapipe has no `mp.solutions`, and the crop code silently fell back to a fixed crop at 72% of frame height. FaceMesh may never have run. Now the crop code uses the MediaPipe Tasks API FaceLandmarker (`mediapipe>=0.10.30`, model auto-downloaded to `~/.cache/lip-reading/`, same landmarks 61/291/13/14), which works on Kaggle Python 3.13; `mp.solutions` FaceMesh is only a fallback for `mediapipe<0.10.30` on Python 3.12 or lower. Missing landmarker raises instead of falling back, unless `LIP_ALLOW_FIXED_CROP=1` is set on purpose. Isolated missed faces reuse the previous crop and are counted. Strict inference and the overfit gate still fail a clip when misses pass 25% of its frames; the full-GRID crop cache is tolerant so one bad clip cannot kill a 19,000-clip run: high-miss clips keep previous-crop reuse, no-face clips get a counted centre crop, decode failures are zero-filled, and every non-strict clip is logged by speaker, clip and miss count in the cache metadata quality stats.

Crop montage checked 2026-12-25 on real GRID speakers 1 and 10 (1000 clips each matched, FaceMesh 0.10.21 on Python 3.12): the old fixed-ratio box (42% of frame width) left the mouth small with nose-to-neck in frame, so crops now scale to mouth-corner width (box 2.2x mouth width, mouth about 45% of box width), use the per-clip median mouth width, and smooth centres across frames. Re-montaged mouths are centred and similar size across both speakers (`scripts/crop_montage.py`). Held-out speaker 10 seeded-random validation (n=200, commands bin 60, lay 48, place 36, set 56) blind baselines: fixed real sentence CER 0.616, best real sentence on same texts 0.579, optimized constant 0.541. Gate passed 2026-12-25 on Kaggle (Tasks API, Python 3.13, GPU T4 x2): montage mouths centred and consistent across speakers 1 and 10, then 32-clip overfit CER 0.0149 at step 300 with the exact sentence predicted. That proves the pipeline can fit; it does not prove the model reads unseen speakers. Next: full GRID fresh training (`notebooks/train_grid_kaggle_v5.ipynb`) with seeded random validation and the no-video baselines reported beside CER and WER. Do not warm-start from v1 to v3 checkpoints; the training script has no warm-start option.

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

`notebooks/train_grid_kaggle_v3.ipynb` trained on speakers 1 to 9, ran 25 epochs, and warm-started from the v2 epoch-19 checkpoint. Its quoted best CER (0.5869) is withdrawn and unverified: validation took the first 200 sorted clips (all "bin" sentences), and v3 only swapped alignment folders 5 and 6, so speaker 10 may have had far fewer than 200 matching clips. Check the `val (...)` shape line in the v3 Kaggle log before quoting that number anywhere. Snap CER numbers from that run used the digit scoring bug and are also withdrawn.

The v3 numbers are not comparable with v2, and neither beats the no-video baseline. Treat both as failed runs.

The best v3 checkpoint is `lipnet-grid-best.pt` (54.94 MB on Kaggle). Checkpoints stay out of git.

## V5 training, ready to launch

`notebooks/train_grid_kaggle_v5.ipynb` runs `scripts/train_grid_v4.py` on Kaggle GPU (script name kept; run version is 5). It trains on 19 speakers (1 to 20 except held-out speaker 10), exactly 1000 clips each enforced before preprocessing, seeded-random validation 200 clips with command counts and all no-video baselines printed, 30 epochs, augmentation (horizontal flip, shift, brightness, speed, time mask), cosine learning rate with 2-epoch warmup at lr 3e-4, mixed precision, EMA weights evaluated beside raw weights every epoch, train-subset CER/WER logged, and the best checkpoint saved as `lipnet-grid-v5-best.pt`. Grammar snap stays off. Fresh start only; there is no warm-start flag. The mouth-crop cache is a fingerprint-checked resumable memmap (partial progress saved every 100 clips, stale cache refuses, 4 cache workers); attaching a previous notebook version as input reuses its complete cache or copies its partial cache to resume from the saved done count, and resumes from its own v5 last checkpoint (optimizer, scheduler, scaler, EMA and RNG state included). Expect about 8 GB of GRID downloads and about 7 GB of mouth-crop cache on disk. The first v4 Kaggle run never trained: Zenodo alignment folders are mis-assigned beyond the known 5/6 swap (align s13 belongs to speaker 10, s10 to 11, s11 to 12, s12 to 13, 14/15 swapped, 18/19 swapped, s21 to 20), so speakers dropped out and val was empty. The script now maps every folder (verified by stem-set matching against each speaker zip), preflights all URLs, verifies 1000 clips per speaker with retry/resume, deletes zips after extraction, and fails before preprocessing if any speaker is short.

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
- `lipreading/preprocess.py` mouth crop (strict landmarker, Tasks API default), resize, normalize
- `scripts/overfit_32.py` 32-clip overfit gate
- `scripts/crop_montage.py` real-crop montage plus split/baseline proof
- `notebooks/overfit_gate_kaggle.ipynb` Kaggle gate: montage, then overfit (passed 2026-12-25)
- `notebooks/train_grid_kaggle_v5.ipynb` full GRID fresh training, resumable
- `scripts/no_video_baseline.py` fixed, best-real, and optimized-constant no-video baselines
- `docs/track-a.md` Track A plan, `MODEL_CARD.md` limits and withdrawn scores, `config.yaml` run settings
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
