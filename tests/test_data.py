import numpy as np

from post_adam.data import _synthetic_corpus, _strip_gutenberg_boilerplate


def test_synthetic_corpus_is_nonempty_ascii_text():
    text = _synthetic_corpus(n_chars=1000)
    assert len(text) >= 1000
    assert all(c.isascii() for c in text)


def test_synthetic_corpus_is_deterministic():
    assert _synthetic_corpus(500) == _synthetic_corpus(500)


def test_strip_gutenberg_boilerplate_removes_header_and_footer():
    text = (
        "Some license header text\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK FOO ***\n"
        "This is the actual book content.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK FOO ***\n"
        "Some license footer text"
    )
    stripped = _strip_gutenberg_boilerplate(text)
    assert "license header" not in stripped
    assert "license footer" not in stripped
    assert "actual book content" in stripped


def test_strip_gutenberg_boilerplate_noop_without_markers():
    text = "Plain text with no Gutenberg markers at all."
    assert _strip_gutenberg_boilerplate(text) == text
