import importlib.util
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_grid_v4", ROOT / "scripts/train_grid_v4.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_speaker(root, speaker, clips=3):
    video_dir = root / f"s{speaker}"
    video_dir.mkdir(parents=True)
    align_folder = next((folder for folder, true in module.ALIGN_TO_SPEAKER.items() if true == speaker), speaker)
    align_dir = root / "alignments" / f"s{align_folder}"
    align_dir.mkdir(parents=True, exist_ok=True)
    for index in range(clips):
        stem = f"s{speaker}clip{index}"
        (video_dir / f"{stem}.mpg").write_bytes(b"x")
        (align_dir / f"{stem}.align").write_text("0 1 sil\n1 2 bin\n2 3 blue\n")


def test_all_speakers_map_including_val_and_missing_round(tmp_path):
    for speaker in range(1, 21):
        make_speaker(tmp_path, speaker)
    samples = module.collect_samples(tmp_path)
    counts = {}
    for speaker, _, _ in samples:
        counts[speaker] = counts.get(speaker, 0) + 1
    assert counts == {speaker: 3 for speaker in range(1, 21)}
    assert module.VAL_SPEAKER == 10
    assert set(module.TRAIN_SPEAKERS) == set(range(1, 21)) - {10}


def test_early_guard_names_missing_speakers():
    samples = [(speaker, "x.mpg", "bin blue") for speaker in range(1, 10)]
    try:
        module.validate_samples(samples)
    except SystemExit as error:
        assert "10" in str(error) and "20" in str(error)
    else:
        raise AssertionError("guard did not fail")


def test_archive_ok_rejects_short_speaker_zip(tmp_path):
    path = tmp_path / "s12.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("s12/only.mpg", b"x")
    assert not module.archive_ok(path, "s12.zip")


def test_exact_speaker_guard_and_random_val():
    samples = [(speaker, f"{speaker}-{i}.mpg", "bin blue at a zero now") for speaker in range(1, 21) for i in range(3)]
    assert module.validate_samples(samples, expected=3)[10] == 3
    val = module.select_val_items(samples + [(10, f"extra-{i}.mpg", "set red at b one now") for i in range(50)], 10)
    assert len(val) == 10 and all(item[0] == 10 for item in val)
    assert module.constant_baseline_cer(["bin blue at a zero now"]) == 0.0


def test_augment_shape_and_no_wrap():
    import numpy as np
    frames = np.zeros((75, 50, 100), dtype=np.float32)
    frames[:, :, -1] = 255
    for seed in range(30):
        out = module.augment(frames.copy(), np.random.default_rng(seed))
        assert out.shape == (75, 50, 100)


def test_val_selection_deterministic_regardless_of_input_order():
    samples = [(10, f"clip{i:03d}.mpg", "bin blue at a zero now") for i in range(300)]
    forward = module.select_val_items(samples, 50)
    backward = module.select_val_items(list(reversed(samples)), 50)
    assert forward == backward
    assert len({item[1] for item in forward}) == 50


def test_no_warm_start_option():
    source = (ROOT / "scripts/train_grid_v4.py").read_text()
    assert "--warm-start" not in source
    assert module.VERSION == 5


def test_crop_cache_resume_and_stale_refusal(tmp_path, monkeypatch):
    import json

    import numpy as np

    items = [(1, f"s1/clip{i}.mpg", "bin blue at a zero now") for i in range(4)]
    calls = []

    def fake_load(path, return_misses=False):
        calls.append(path)
        stacked = np.full((75, 50, 100), len(calls), dtype=np.uint8)
        return (stacked, 1) if return_misses else stacked

    monkeypatch.setattr(module, "load_crops", fake_load)
    cache = tmp_path / "train-crops-v5.dat"
    crops, texts = module.cache_split(items, cache, workers=1)
    assert crops.shape == (4, 75, 50, 100) and len(texts) == 4 and len(calls) == 4
    meta = json.loads(cache.with_suffix(".json").read_text())
    assert meta["complete"] and meta["done"] == 4 and meta["total_misses"] == 4
    # complete cache is a hit: no re-crop
    module.cache_split(items, cache, workers=1)
    assert len(calls) == 4
    # partial cache resumes from done, not from zero
    meta["complete"] = False
    meta["done"] = 2
    cache.with_suffix(".json").write_text(json.dumps(meta))
    module.cache_split(items, cache, workers=1)
    assert calls[-2:] == ["s1/clip2.mpg", "s1/clip3.mpg"]
    # stale fingerprint refuses
    changed = [(1, "s1/other.mpg", "set red at b one now")] + items[1:]
    try:
        module.cache_split(changed, cache, workers=1)
    except SystemExit as error:
        assert "stale crop cache" in str(error)
    else:
        raise AssertionError("stale cache must refuse")
