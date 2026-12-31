"""Tokens and character spans. Saved offsets depend on the tokenizer, so changing it invalidates token labels."""

import re

from tasks.definitions import OUTSIDE_TAG

TOKEN_PATTERN = re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]")


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """Words and punctuation as (text, start, end)."""
    return [(match.group(), match.start(), match.end()) for match in TOKEN_PATTERN.finditer(text)]


def group_spans(text: str, tags: list[str]) -> list[dict]:
    """Join runs of the same tag, one tag per token, into labeled character spans. BIO prefixes are honoured."""
    spans = []
    for index, ((_, start, end), tag) in enumerate(zip(tokenize(text), tags)):
        if tag == OUTSIDE_TAG:
            continue
        label = tag[2:] if tag.startswith(("B-", "I-")) else tag
        last = spans[-1] if spans else None
        if last and last["label"] == label and last["token_end"] == index - 1 and not tag.startswith("B-"):
            last.update(end=end, token_end=index, text=text[last["start"]:end])
        else:
            spans.append({"start": start, "end": end, "text": text[start:end], "label": label,
                          "token_start": index, "token_end": index})
    return spans


def place_span(spans: list[dict], span: dict, replacing: int | None = None) -> list[dict]:
    """
    Add a span in reading order, optionally in place of the one at an index.

    Overlapping and nested spans are allowed; an exact repeat raises ValueError.
    """
    kept = [other for index, other in enumerate(spans) if index != replacing]
    identity = ("start", "end", "label")
    if any(all(other[key] == span[key] for key in identity) for other in kept):
        raise ValueError("That exact span and label already exists.")
    return sorted([*kept, span], key=lambda member: (member["start"], member["end"]))
