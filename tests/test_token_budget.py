"""Chunking with tokenizers that can return several tokens per code point."""

import pytest

import semchunk


def byte_count(text):
    return len(text.encode('utf-8'))


@pytest.mark.parametrize('character', ['界', '🙂', '—'])
def test_indivisible_character_exceeds_budget(character):
    with pytest.raises(ValueError, match=r'offset 4.*chunk size of 2'):
        semchunk.chunk('a b ' + character + 'z', 2, byte_count)


def test_overlap_reduces_effective_budget():
    chunker = semchunk.chunkerify(byte_count, chunk_size=8)
    with pytest.raises(ValueError, match=r'offset 1.*chunk size of 1'):
        chunker('a🙂bcdefghijkl', overlap=1)


def test_exact_fit_keeps_character_and_offsets():
    chunks, offsets = semchunk.chunk('a 🙂 b', 4, byte_count, offsets=True)
    assert chunks == ['a', '🙂', 'b']
    assert offsets == [(0, 1), (2, 3), (4, 5)]
