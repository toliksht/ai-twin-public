"""Keep the spoken line in modern Russian letters.

The 8B model sometimes spells a Russian word with Latin pieces
(«Расputein»), inserts a Chinese character, or copies old orthography
and stress marks. Fact-sheet lines never pass through here.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

_OLD_LETTERS = str.maketrans({
    "ѣ": "е",
    "Ѣ": "Е",
    "і": "и",
    "І": "И",
    "ѳ": "ф",
    "Ѳ": "Ф",
    "ѵ": "и",
    "Ѵ": "И",
})
_CYRILLIC_WORD = re.compile(r"[\u0400-\u04FF]+")
_SOFT_AFTER = set("еёюяЕЁЮЯ")
_CONSONANT = set("бвгджзйклмнпрстфхцчшщБВГДЖЗЙКЛМНПРСТФХЦЧШЩ")


def _cyrillic_letter(ch: str) -> bool:
    code = ord(ch)
    return 0x0400 <= code <= 0x04FF or 0x0500 <= code <= 0x052F


def _cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3400 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def has_foreign_letter(text: str) -> bool:
    """True when the piece contains a letter that is not Cyrillic."""
    return any(ch.isalpha() and not _cyrillic_letter(ch) for ch in text)


def foreign_token_ids(tokenizer) -> list[int]:
    """Vocab ids the model must not emit: Latin, Chinese, other alphabets.

    Special tokens stay allowed, including the end-of-reply marker, which
    itself contains Latin letters.
    """
    special = set(tokenizer.all_special_ids)
    banned: list[int] = []
    for token_id in range(len(tokenizer)):
        if token_id in special:
            continue
        if has_foreign_letter(tokenizer.decode([token_id])):
            banned.append(token_id)
    return banned


def _modernize_word(word: str) -> str:
    chars: list[str] = []
    for index, ch in enumerate(word):
        if ch in "ъЪ":
            nxt = word[index + 1] if index + 1 < len(word) else ""
            if not nxt:
                continue
            if nxt in _SOFT_AFTER:
                chars.append(ch)
            elif nxt in _CONSONANT:
                chars.append("ь" if ch == "ъ" else "Ь")
            else:
                chars.append(ch)
        else:
            chars.append(ch)
    word = "".join(chars)
    if len(word) > 4 and word.endswith(("аго", "Аго")):
        ending = "ого" if word.endswith("аго") else "Ого"
        word = word[:-3] + ending
    elif len(word) > 4 and word.endswith(("яго", "Яго")):
        ending = "его" if word.endswith("яго") else "Его"
        word = word[:-3] + ending
    return word


def _scrub_chars(text: str) -> str:
    cleaned = "".join(ch for ch in text if ch not in "\u0301\u0300" and not _cjk(ch))
    return cleaned.translate(_OLD_LETTERS)


def plain_russian(text: str) -> str:
    """Drop stress marks, Chinese characters, and pre-reform spelling."""
    return _CYRILLIC_WORD.sub(lambda match: _modernize_word(match.group(0)), _scrub_chars(text))


def plain_russian_stream(chunks: Iterator[str]) -> Iterator[str]:
    """Same cleanup, but a word is rewritten only after it has finished.

    Token chunks split «Тоболъскаго» in the middle. Rewriting a piece on
    its own would turn the tail «скаго» into «сого».
    """
    pending = ""
    for chunk in chunks:
        pending += _scrub_chars(chunk)
        ready, pending = _split_finished(pending)
        spoken = plain_russian(ready) if ready else ""
        if spoken:
            yield spoken
    if pending:
        yield plain_russian(pending)


def _split_finished(text: str) -> tuple[str, str]:
    index = len(text)
    while index > 0 and _cyrillic_letter(text[index - 1]):
        index -= 1
    return text[:index], text[index:]
