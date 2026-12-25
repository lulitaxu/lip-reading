from lipreading.grammar import edit_distance, snap_sentence


def test_edit_distance():
    assert edit_distance("gren", "green") == 1
    assert edit_distance("agan", "again") == 1


def test_snap_near_miss():
    assert snap_sentence("bin gren in d one agan") == "bin green in d one again"


def test_snap_legal_sentence_unchanged():
    assert snap_sentence("place white with z nine please") == "place white with z nine please"


def test_snap_excludes_letter_w():
    assert snap_sentence("set red at w 2 now").split()[3] != "w"


def test_snap_fuzzy_digit_word():
    assert snap_sentence("bin red at l fife soon") == "bin red at l five soon"
    assert snap_sentence("set blue at a fie now") == "set blue at a five now"
