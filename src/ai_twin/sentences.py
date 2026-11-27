from __future__ import annotations

import re
from collections.abc import Iterator

_END = re.compile(r"(.+?[\.!?…]+)(\s+|$)", re.DOTALL)


def sentences_from_tokens(tokens: Iterator[str]) -> Iterator[str]:
    buffer = ""
    for token in tokens:
        buffer += token
        while True:
            match = _END.search(buffer)
            if not match:
                break
            sentence = match.group(1).strip()
            buffer = buffer[match.end() :]
            if sentence:
                yield sentence
    leftover = buffer.strip()
    if leftover:
        yield leftover
