"""Check the lifetime of tokenizers used by chunkerify."""

import gc
import weakref

import pytest

import semchunk


class CharacterTokenizer:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, text: str) -> list[str]:
        self.calls += 1
        return list(text)


@pytest.mark.parametrize("max_token_chars", [None, 1])
def test_discarded_chunker_releases_tokenizer(max_token_chars: int | None) -> None:
    tokenizer = CharacterTokenizer()
    reference = weakref.ref(tokenizer)
    chunker = semchunk.chunkerify(tokenizer, chunk_size=3, max_token_chars=max_token_chars)
    assert chunker("one two") == ["one", "two"]
    calls = tokenizer.calls
    assert chunker("one two") == ["one", "two"]
    assert tokenizer.calls == calls

    del chunker, tokenizer
    gc.collect()
    assert reference() is None
