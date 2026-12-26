# Model card: lip-reading (GRID prototype)

## What it is

A LipNet-style model built and trained from scratch in PyTorch: mouth-crop frames, 3D CNN, bidirectional GRU, CTC character decoding. MediaPipe crops the mouth only; it does not read lips. No pretrained lip-reading weights are used. The v5 best checkpoint is raw weights from epoch 16, 4,575,174 parameters, verified locally with `weights_only=True`, strict state-dict load, and finite logits. Checkpoint SHA-256: `ce7a5f2d1a28ae1a5b4959ef0aede4c9efe2ff261ca60affa24140f939ec453c`. Checkpoints are not bundled in git.

## Data

GRID corpus (University of Sheffield, via Zenodo record 3625687), fixed grammar only: command, colour, preposition, letter, digit, adverb. Example: `bin blue at f two now`.

V5 trained fresh for 30 epochs on 19 speakers (1 to 20 except speaker 10), exactly 1000 clips per speaker, 19,000 train clips. Speaker 10 was held out completely. Augmentation, cosine learning rate with warmup, mixed precision, and EMA evaluation were used; the best checkpoint was raw weights, not EMA.

## Scores

Validation, used for checkpoint selection: seeded random 200 speaker-10 clips, command counts bin 60, lay 48, place 36, set 56. Best epoch 16 CER 0.0915, WER 0.2463. No-video baselines on the same texts: fixed real sentence CER 0.6164, best real sentence searched on the same texts 0.5791, optimized constant searched on the same texts 0.5411. Final epoch 29: raw CER 0.0943 / WER 0.2463, EMA CER 0.0941 / WER 0.2455.

Separate unseen test, not used for checkpoint selection: the next 200 clips from the same seed-7 speaker-10 shuffle after the validation 200, zero overlap, command counts bin 34, lay 59, place 45, set 62. All 200 passed strict mouth crops with 0 face-miss frames. Raw greedy CER 0.1056, WER 0.2687, exact sentences 9/200. Grammar snap CER 0.1019, WER 0.2443, exact sentences 12/200. No-video baselines on the unseen texts: fixed real sentence CER 0.6384, best real sentence searched on the same texts 0.5538, optimized constant searched on the same texts 0.5188. Per-clip predictions and split hashes are in `results/lip-v5-unseen200.json`.

Safe claim: "I trained a LipNet-style model from scratch on GRID. Speaker 10 was held out completely. On 200 validation clips it got 9.15% character error against 54.11% for a blind optimized constant, and on a separate 200 unseen clips from that speaker it got 10.56% character error against 51.88% blind. It only reads GRID fixed-grammar sentences, not free speech."

V1 to V3 remain failed runs. The v3 number previously quoted (CER 0.5869) is withdrawn and unverified: its validation set was the first 200 sorted clips (all "bin" sentences), and because v3 only swapped alignment folders 5 and 6, speaker 10 may have had far fewer than 200 matching clips. Do not quote v1 to v3 scores as model performance.

## Limits and failure cases

- Does not read free conversation, Bangla, random English, YouTube speech, or anyone saying anything.
- Evidence is one held-out GRID speaker. The planned final multi-speaker test (speakers 1, 2, 20, 22) has not been run, and speakers 1, 2, and 20 were in v5 training, so that split needs a fresh training run or a clearly labelled seen-speaker caveat before it can be called a final test.
- Exact-sentence accuracy is low even when CER is good: 9/200 raw and 12/200 snapped on the unseen set. Letter and preposition slots are common errors.
- One face, good light, GRID-style sentence, about 25 fps. No-face and many-missed-face clips error out in strict inference instead of guessing silently.
- Training crops used MediaPipe Tasks API on Kaggle; the local unseen test used the MediaPipe solutions backend. Both use landmarks 61/291/13/14 and the same mouth-scaled crop, but backend differences are a reproducibility caveat.
- Output will guess wrong. Get consent from people filmed. Never use for anything high-stakes.
- Demo must state it only reads GRID sentences. Any pretrained comparison model must be labelled as not this model, with its own terms checked.
