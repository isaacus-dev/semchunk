"""Exercise AI span-based chunking without an SDK, API key, or network calls."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import semchunk


def _document(spans: list[tuple[int, int]]) -> SimpleNamespace:
    """Build the subset of an enrichment document consumed by the chunker."""
    return SimpleNamespace(
        segments=[
            SimpleNamespace(
                type_name=None,
                code=None,
                title=None,
                span=SimpleNamespace(start=start, end=end),
            )
            for start, end in spans
        ],
        title=None,
        subtitle=None,
        crossreferences=[],
        locations=[],
        persons=[],
        emails=[],
        websites=[],
        phone_numbers=[],
        id_numbers=[],
        terms=[],
        external_documents=[],
        dates=[],
        quotes=[],
        headings=[],
        junk=[],
    )


@pytest.mark.parametrize("return_offsets", [False, True])
@pytest.mark.parametrize(
    ("text", "spans", "chunk_size", "expected_offsets"),
    [
        pytest.param(
            "abcdefghij",
            [(0, 3), (3, 7), (7, 10)],
            4,
            [(0, 3), (3, 7), (7, 10)],
            id="segment-boundaries",
        ),
        pytest.param(
            "abcdefghij",
            [(7, 10), (3, 7), (0, 3), (0, 3)],
            4,
            [(0, 3), (3, 7), (7, 10)],
            id="unsorted-duplicate-spans",
        ),
        pytest.param(
            "abcdefghijkl",
            [(0, 12), (0, 8), (0, 4), (4, 8), (8, 12)],
            4,
            [(0, 4), (4, 8), (8, 12)],
            id="nested-spans",
        ),
        pytest.param(
            "abcdefghijkl",
            [(2, 5), (8, 10)],
            4,
            [(0, 2), (2, 5), (5, 8), (8, 12)],
            id="uncovered-prefix-gap-and-suffix",
        ),
        pytest.param(
            "abcdefghijkl",
            [(0, 8)],
            4,
            [(0, 4), (4, 8), (8, 12)],
            id="oversized-leaf-falls-back-to-naive-chunking",
        ),
        pytest.param(
            "abcdefghij",
            [],
            4,
            [(0, 4), (4, 8), (8, 10)],
            id="no-spans-falls-back-to-naive-chunking",
        ),
        pytest.param(
            "  abcd  efgh  ijkl  ",
            [(2, 6), (8, 12), (14, 18)],
            6,
            [(2, 6), (8, 12), (14, 18)],
            id="trim-whitespace-with-source-offsets",
        ),
        pytest.param(
            "αβγδεζηθικλμ",
            [(0, 4), (4, 8), (8, 12)],
            4,
            [(0, 4), (4, 8), (8, 12)],
            id="unicode-code-point-offsets",
        ),
    ],
)
def test_ai_chunking_preserves_spans_and_source_offsets(
    text: str,
    spans: list[tuple[int, int]],
    chunk_size: int,
    expected_offsets: list[tuple[int, int]],
    return_offsets: bool,
) -> None:
    """Retain every non-whitespace character and the original source positions."""
    client = Mock()
    client.enrichments.create.return_value = SimpleNamespace(results=[SimpleNamespace(document=_document(spans))])

    result = semchunk.chunk(
        text,
        chunk_size,
        len,
        memoize=False,
        offsets=return_offsets,
        chunking_model="test-model",
        isaacus_client=client,
    )

    expected_chunks = [text[start:end] for start, end in expected_offsets]
    if return_offsets:
        assert result == (expected_chunks, expected_offsets)
    else:
        assert result == expected_chunks
    assert all(chunk and not chunk.isspace() and len(chunk) <= chunk_size for chunk in expected_chunks)
    assert "".join("".join(expected_chunks).split()) == "".join(text.split())
    client.enrichments.create.assert_called_once_with(model="test-model", texts=[text], overflow_strategy="auto")


@pytest.mark.parametrize("text", ["", "   ", "  \n\t  ", "abcd"])
def test_ai_chunking_does_not_enrich_short_or_whitespace_inputs(text: str) -> None:
    """Inputs requiring no AI segmentation must not invoke enrichment."""
    client = Mock()
    chunker = semchunk.chunkerify(len, 4, memoize=False, chunking_model="test-model", isaacus_client=client)

    chunks, offsets = chunker(text, offsets=True)

    expected_chunks = [text] if text and not text.isspace() else []
    assert chunks == expected_chunks
    assert offsets == ([(0, len(text))] if expected_chunks else [])
    client.enrichments.create.assert_not_called()
