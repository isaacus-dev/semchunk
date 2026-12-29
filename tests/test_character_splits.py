from semchunk import chunk


def test_character_offsets_after_a_separator() -> None:
    text = "ID\n发票抬头购买方名称"
    chunks, offsets = chunk(text, 4, len, offsets=True)
    assert chunks == ["ID", "发票抬头", "购买方名", "称"]
    assert offsets == [(0, 2), (3, 7), (7, 11), (11, 12)]


def test_overlapping_character_offsets() -> None:
    text = "東京駅🚉時刻表"
    chunks, offsets = chunk(text, 4, len, overlap=2, offsets=True)
    assert offsets == [(0, 4), (2, 6), (4, 7)]
    assert chunks == [text[start:end] for start, end in offsets]
