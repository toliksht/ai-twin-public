from __future__ import annotations

import re
from dataclasses import dataclass, replace

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from ai_twin.config import AppConfig


# A fact-sheet card this close to the question is spoken as written.
SHEET_VERBATIM = 0.80
# Below that, speak the sheet only when its question is the one just asked.
SHEET_FLOOR = 0.72
SHEET_FIT = 0.75


@dataclass(frozen=True)
class RagHit:
    score: float
    text: str
    source: str
    sheet: bool = False
    reply: str = ""
    question: str = ""
    speak: bool = False


class RagEngine:
    """Vector search against the already-running qdrant.exe collection."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._client = QdrantClient(host=config.qdrant_host, port=config.qdrant_port)
        self._embedder = SentenceTransformer(config.embedder_model, device="cpu")

    def search(self, query: str) -> list[RagHit]:
        vector = self._embedder.encode(query, normalize_embeddings=True).tolist()
        response = self._client.query_points(
            collection_name=self._config.collection,
            query=vector,
            limit=max(self._config.top_k * 3, 30),
        )
        hits: list[tuple[bool, RagHit]] = []
        seen: set[str] = set()
        for point in response.points:
            payload = point.payload or {}
            text = str(payload.get("chunk_text", "")).strip()
            quote = str(payload.get("evidence_quote") or "").strip()
            key_source = quote or text
            key = " ".join(key_source.lower().split())[:180]
            if not key or key in seen:
                continue
            seen.add(key)
            title = str(payload.get("source_title") or payload.get("source_file") or "")
            kind = str(payload.get("type") or "")
            source = f"{title} [{kind}]" if kind else title
            fiction = str(payload.get("source_kind") or "") == "художественная книга"
            if not fiction and (
                "Источник: художественная книга" in text
                or "В художественном изображении" in text
            ):
                fiction = True
            sheet = str(payload.get("book_id") or "") == "facts" or str(
                payload.get("source_title") or ""
            ) == "Справка"
            hits.append(
                (
                    fiction,
                    RagHit(
                        score=float(point.score),
                        text=text,
                        source=source,
                        sheet=sheet,
                        reply=str(payload.get("description") or "").strip(),
                        question=_card_question(quote),
                    ),
                )
            )
        facts = [hit for fiction, hit in hits if not fiction]
        novels = [hit for fiction, hit in hits if fiction]
        # Pikul's novel outranks the murder memoirs on "how did you die".
        # Keep novels only when there are not enough factual cards.
        ordered = facts if len(facts) >= self._config.top_k else facts + novels
        ordered = _drop_bad_death_cards(query, ordered)
        ordered = _apply_sheet(query, ordered)
        return ordered[: self._config.top_k]


def sheet_reply(hits: list[RagHit]) -> str | None:
    """Short fact-sheet line, when the search marked the top card to read aloud."""
    if not hits:
        return None
    top = hits[0]
    if top.speak and top.reply:
        return top.reply
    return None


_STOP = {
    "как", "кто", "что", "где", "когда", "какой", "какая", "какие", "какое",
    "был", "была", "были", "было", "у", "в", "на", "не", "ли", "ты", "тебя",
    "тебе", "твой", "твоя", "твои", "твоего", "твоей", "твою", "это", "этот",
    "эта", "или", "да", "нет", "про", "за", "из", "от", "до", "по", "со",
    "об", "же", "бы", "мне", "меня", "мой", "моя", "мои",
}
_WORD = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def _card_question(quote: str) -> str:
    mark = quote.find("?")
    if mark == -1:
        return ""
    return quote[: mark + 1].strip()


def _content_words(text: str) -> set[str]:
    folded = text.lower().replace("ё", "е")
    return {
        word
        for word in _WORD.findall(folded)
        if len(word) > 2 and word not in _STOP
    }


def _question_fit(query: str, card_question: str) -> float:
    left = _content_words(query)
    right = _content_words(card_question)
    if not left or not right:
        return 0.0
    shared = len(left & right)
    return shared / len(left | right)


def _apply_sheet(query: str, hits: list[RagHit]) -> list[RagHit]:
    """Read a fact sheet aloud, or hide it so the model sees a book.

    Two sheets often clear 0.80 together. The nearer question wins, so
    «сколько детей» does not speak «сколько сыновей». A sheet under 0.80
    is spoken only when its question is the one just asked.
    """
    pool = [
        hit
        for hit in hits
        if hit.sheet and hit.reply and hit.question and hit.score >= SHEET_FLOOR
    ]
    chosen = _matching_sheet(query, pool)
    if chosen is not None:
        spoken = replace(chosen, speak=True)
        return [spoken, *[hit for hit in hits if hit is not chosen]]
    books = [hit for hit in hits if not hit.sheet]
    return books or hits


def _matching_sheet(query: str, pool: list[RagHit]) -> RagHit | None:
    if not pool:
        return None
    leader = pool[0]
    best = max(pool, key=lambda hit: (_question_fit(query, hit.question), hit.score))
    chosen = leader
    best_fit = _question_fit(query, best.question)
    if (
        best is not leader
        and best_fit >= _question_fit(query, leader.question) + 0.15
        and best_fit >= 0.6
    ):
        chosen = best
    fit = _question_fit(query, chosen.question)
    if chosen.score >= SHEET_VERBATIM or fit >= SHEET_FIT:
        return chosen
    return None


def _drop_bad_death_cards(query: str, hits: list[RagHit]) -> list[RagHit]:
    folded = query.lower().replace("ё", "е")
    if not any(word in folded for word in ("умер", "убил", "убит", "смерть", "погиб")):
        return hits
    good = [hit for hit in hits if _is_murder_card(hit.text)]
    if not good:
        return hits
    return [hit for hit in hits if not _is_junk_death_card(hit.text)]


def _is_murder_card(text: str) -> bool:
    folded = text.lower().replace("ё", "е")
    return any(word in folded for word in ("убит", "выстрел", "яд", "цианист", "event/убийство"))


def _is_junk_death_card(text: str) -> bool:
    folded = text.lower().replace("ё", "е")
    return any(
        phrase in folded
        for phrase in (
            "себе в рот",
            "сам себе",
            "в тексте: «она»",
            "она умирает",
        )
    )
