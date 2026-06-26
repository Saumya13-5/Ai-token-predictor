"""Token counting via tiktoken with heuristic fallback."""

import tiktoken


def count_tokens(text: str, encoding: str) -> int:
    """Count tokens in text using tiktoken, falling back to len(text) // 4.

    Args:
        text: Input string to tokenize.
        encoding: tiktoken encoding name, e.g. 'cl100k_base'.

    Returns:
        Estimated token count.
    """
    try:
        enc = tiktoken.get_encoding(encoding)
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4