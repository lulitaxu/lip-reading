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
