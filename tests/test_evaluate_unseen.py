from scripts.evaluate_unseen import score, select_split


def test_unseen_split_has_no_validation_overlap():
    items = [{"stem": f"clip{index:04d}", "text": "bin blue at a zero now"} for index in range(1000)]
    val, test = select_split(items, seed=7, val_count=200, test_count=200)
    assert len(val) == 200
    assert len(test) == 200
    assert not ({item["stem"] for item in val} & {item["stem"] for item in test})


def test_score_counts_exact_sentences():
    result = score(["bin blue at a zero now"], ["bin blue at a zero now"])
    assert result == {"cer": 0.0, "wer": 0.0, "exact": 1, "exact_fraction": 1.0}
