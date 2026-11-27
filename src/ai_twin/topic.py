"""Replace a pronoun in the search text with the last named person.

The model still receives the original question. Only retrieval changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class _Person:
    nominative: str
    genitive: str
    gender: str
    stem: str


_PEOPLE = (
    _Person("императрица", "императрицы", "f", "императриц"),
    _Person("Юсупов", "Юсупова", "m", "юсупов"),
    _Person("Вырубова", "Вырубовой", "f", "вырубов"),
    _Person("Головина", "Головиной", "f", "головин"),
    _Person("Прасковья", "Прасковьи", "f", "прасков"),
)

_SELF = re.compile(
    r"\b(тебя|тебе|тобой|тобою|твой|твоя|твои|твое|твоего|твоей|твоему|"
    r"твоим|твоих|твою|твоем)\b"
)
_YOU = re.compile(r"\bты\b")
_YEAR = re.compile(r"в каком году")
_LEADING_A = re.compile(r"^[Аа]\s+")

# Genitive after "у неё / у него". Nominative for "она / он / ей".
_F_GEN = re.compile(r"\b(неё|нее|её|ее|ней|нею)\b", re.IGNORECASE)
_F_NOM = re.compile(r"\b(она|ей)\b", re.IGNORECASE)
_M_GEN = re.compile(r"\b(него|его)\b", re.IGNORECASE)
_M_NOM = re.compile(r"\bон\b", re.IGNORECASE)


def _fold(text: str) -> str:
    return text.lower().replace("ё", "е")


class TopicMemory:
    """Last woman and last man named by the user. Model replies are ignored."""

    def __init__(self) -> None:
        self.feminine: _Person | None = None
        self.masculine: _Person | None = None
        self.latest: _Person | None = None

    def clear(self) -> None:
        self.feminine = None
        self.masculine = None
        self.latest = None

    def rewrite(self, query: str) -> str:
        named = _people_in(query)
        if named:
            for person in named:
                self._remember(person)
            return query
        folded = _fold(query)
        if _SELF.search(folded):
            return query
        if _F_GEN.search(query) or _F_NOM.search(query):
            if self.feminine is not None:
                return _swap_pronouns(query, self.feminine, feminine=True)
            return query
        if _M_GEN.search(query) or _M_NOM.search(query):
            if self.masculine is not None:
                return _swap_pronouns(query, self.masculine, feminine=False)
            return query
        if (
            self.latest is not None
            and _YEAR.search(folded)
            and not _YOU.search(folded)
            and len(folded.split()) <= 6
        ):
            rest = _LEADING_A.sub("", query.strip())
            return f"{self.latest.nominative} {rest}"
        return query

    def _remember(self, person: _Person) -> None:
        if person.gender == "f":
            self.feminine = person
        else:
            self.masculine = person
        self.latest = person


def _people_in(query: str) -> list[_Person]:
    folded = _fold(query)
    found: list[tuple[int, _Person]] = []
    for person in _PEOPLE:
        match = re.search(rf"\b{person.stem}", folded)
        if match:
            found.append((match.start(), person))
    found.sort(key=lambda item: item[0])
    return [person for _, person in found]


def _swap_pronouns(query: str, person: _Person, feminine: bool) -> str:
    if feminine:
        query = _F_GEN.sub(person.genitive, query)
        return _F_NOM.sub(person.nominative, query)
    query = _M_GEN.sub(person.genitive, query)
    return _M_NOM.sub(person.nominative, query)
