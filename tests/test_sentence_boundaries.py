import pytest

import semchunk


@pytest.mark.parametrize("mark", ["。", "？", "！"])
def test_unspaced_sentences_keep_their_terminator(mark):
    sentences = [word + mark for word in ("今天下雨", "明天放晴", "带好雨伞")]
    text = "".join(sentences)

    chunks, offsets = semchunk.chunkerify(len, 7)(text, offsets=True)

    assert chunks == sentences
    assert offsets == [(0, 5), (5, 10), (10, 15)]
