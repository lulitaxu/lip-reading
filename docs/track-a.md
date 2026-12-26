# Track A: own GRID model, well-engineered

Goal: a LipNet-style model built from scratch that reads GRID sentences. Not free speech, not anyone saying anything, not a sellable lip reader. A stronger pretrained demo (Track B, for example Auto-AVSR) is a separate, clearly labelled comparison only if its weight terms allow the use; never present its results as this model's.

## Order of work

| Step | Work | Done when |
|---|---|---|
| 1 | Crops aligned on eye and nose landmarks, scaled to face size, smoothed across frames | Mouths centred and same size across speakers, checked by eye on a montage |
| 2 | 32-clip overfit, dropout off, about 2000 steps (`scripts/overfit_32.py`) | PASSED 2026-12-25 on Kaggle: CER 0.0149 at step 300, exact sentence predicted |
| 3 | Crop once into a fingerprint-checked resumable memmap cache | Training never re-crops; partial cache resumes; stale cache refuses; face-miss frames counted |
| 4 | Full GRID, fresh start, resumable checkpoints, one change per run | PASSED 2026-12-26: v5 validation CER 0.0915 vs blind optimized constant 0.5411; separate unseen 200 speaker-10 clips raw CER 0.1056 vs blind 0.5188 |
| 5 | Beam search with GRID grammar | Grammar snap already beats greedy on the unseen set (CER 0.1019 vs 0.1056, WER 0.2443 vs 0.2687); beam search still to test |
| 6 | Final test once: speakers 1, 2, 20, 22 | Not run. V5 trained on speakers 1, 2, and 20, so this needs a fresh run excluding the final-test speakers or a clearly labelled seen-speaker caveat |

## Engineering rules

- Settings live in `config.yaml`; a run records the commit, seed, config, speaker split, CER, WER, train CER, and both no-video baselines (fixed real sentence and optimized constant searched on the same texts, labelled as a blind upper bound) in one JSON line appended to `runs.jsonl`.
- Tests run on every push (`.github/workflows/tests.yml`).
- MediaPipe: Tasks API FaceLandmarker (`mediapipe>=0.10.30`, model auto-downloaded, landmarks 61/291/13/14) is the default path and works on Kaggle Python 3.13; `mp.solutions` FaceMesh remains a fallback for `mediapipe<0.10.30` on Python 3.12 or lower (`LIP_MEDIAPIPE_BACKEND=auto|tasks|solutions`). Missing landmarker raises; there is no silent fixed crop.
- Isolated missed faces reuse the previous crop and are counted. Strict inference/gate clips fail over 25% misses or no face. The full-GRID cache never dies on one clip: high-miss previous-reuse, counted centre fallback, zero-filled decode failures, all logged in cache quality stats; a circuit breaker stops only if over half of the first 100 new clips fail strict crop, which means systemic breakage.
- Inference handles no face, two faces, wrong frame rate, and short clips with clear errors, and resamples video to 25 fps. Until that lands, the demo states it only reads GRID-style sentences, one face, good light.
- Every score claim needs the split, the sample size, and the blind baseline beside it. No claim from a first-200-sorted validation set.

## Kill criteria

- Overfit gate fails after crop and optimizer checks: compare against a working LipNet reimplementation before more GPU hours.
- Full GRID validation stays above 0.20 CER or does not beat the optimized constant: stop, do not move to bigger data.
- Legal data access for words or sentences is not confirmed: stop at GRID.
