# Model card: lip-reading (GRID prototype)

## What it is

A LipNet-style training and inference pipeline built from scratch in PyTorch: mouth-crop frames, 3D CNN, bidirectional GRU, CTC character decoding. MediaPipe FaceMesh is intended to crop the mouth; in v1 to v3 it may never have run because of a silent fixed-crop fallback, now removed.

## Data

GRID corpus (University of Sheffield, via Zenodo record 3625687), fixed grammar only: command, colour, preposition, letter, digit, adverb. Example: `bin blue at f two now`.

## Scores

No trustworthy score yet. V1 to V3 are failed runs: they did not beat a no-video constant-guess baseline. The v3 number previously quoted (CER 0.5869) is withdrawn and unverified: its validation set was the first 200 sorted clips (all "bin" sentences), and because v3 only swapped alignment folders 5 and 6, speaker 10 may have had far fewer than 200 matching clips. Check the `val (...)` shape line in the v3 Kaggle log before quoting it anywhere.

## Limits and failure cases

- Does not read free conversation, Bangla, random English, or anyone saying anything.
- One face, good light, GRID-style sentence, about 25 fps. No-face and many-missed-face clips error out instead of guessing silently.
- Output will guess wrong. Get consent from people filmed. Never use for anything high-stakes.
- Demo must state it only reads GRID sentences. Any pretrained comparison model must be labelled as not this model, with its own terms checked.
