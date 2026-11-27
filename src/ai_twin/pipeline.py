from __future__ import annotations

from collections.abc import Iterator

from ai_twin.config import AppConfig
from ai_twin.engines import LlmEngine, RagEngine, RagHit, SttEngine, TtsEngine
from ai_twin.engines.rag import sheet_reply
from ai_twin.sentences import sentences_from_tokens
from ai_twin.topic import TopicMemory


_NAME_REPLY = "Меня звать Григорием Ефимовичем Распутиным."
_PARENTS_REPLY = "Отец мой Ефим Яковлевич Распутин, мать Анна Васильевна Паршукова."
_EMPRESS_CHILDREN_REPLY = (
    "У императрицы Александры Фёдоровны было пятеро детей: "
    "четыре дочери, Ольга, Татьяна, Мария и Анастасия, и один сын, цесаревич Алексей."
)
_SELF_WORDS = (
    "тебя",
    "тебе",
    "тобой",
    "твой",
    "твоя",
    "твои",
    "твоего",
    "твоей",
    "твою",
)
_OTHER_PERSONS = ("юсупов", "вырубов", "головин", "прасков")
_CHILD_STEMS = ("дет", "ребен", "ребя")


def _asks_name(query: str) -> bool:
    folded = query.lower().replace("ё", "е")
    if "жен" in folded or "головин" in folded:
        return False
    return "зовут" in folded or "как тебя звать" in folded or "твое имя" in folded


def _asks_parents(query: str) -> bool:
    folded = query.lower().replace("ё", "е")
    if "родител" in folded or "parents" in folded:
        return True
    if "your father" in folded or "your mother" in folded:
        return True
    markers = (
        "твой отец",
        "твоего отца",
        "твоем отце",
        "твоя мать",
        "твою мать",
        "твоей матери",
        "кто отец",
        "кто мать",
    )
    return any(marker in folded for marker in markers)


def _asks_empress_children(query: str, topics: TopicMemory) -> bool:
    folded = query.lower().replace("ё", "е")
    if not any(stem in folded for stem in _CHILD_STEMS):
        return False
    if "императриц" in folded:
        return True
    if any(word in folded for word in _SELF_WORDS):
        return False
    if any(stem in folded for stem in _OTHER_PERSONS):
        return False
    woman = topics.feminine
    if woman is None or woman.stem != "императриц":
        return False
    return any(word in folded for word in ("она", "ее", "нее", "ней", "ей"))


class TextPipeline:
    """Step 1: console in, RAG + LoRA out as a token stream."""

    def __init__(self, config: AppConfig) -> None:
        self._history_limit = max(config.history_turns, 0) * 2
        self._history: list[dict[str, str]] = []
        self._pending_query: str | None = None
        self._topics = TopicMemory()
        self.last_hits: list[RagHit] = []
        self.rag = RagEngine(config)
        self.llm = LlmEngine(config)

    def retrieve(self, query: str) -> list[RagHit]:
        looked_up = self._topics.rewrite(query)
        if looked_up != query:
            print(f"Search: {looked_up}", flush=True)
        self.last_hits = self.rag.search(looked_up)
        self._pending_query = query
        return self.last_hits

    def answer_stream(self, query: str) -> Iterator[str]:
        if self._pending_query != query:
            self.retrieve(query)
        parts: list[str] = []
        ready = sheet_reply(self.last_hits)
        if _asks_empress_children(query, self._topics):
            parts.append(_EMPRESS_CHILDREN_REPLY)
            yield _EMPRESS_CHILDREN_REPLY
        elif _asks_name(query):
            parts.append(_NAME_REPLY)
            yield _NAME_REPLY
        elif _asks_parents(query):
            parts.append(_PARENTS_REPLY)
            yield _PARENTS_REPLY
        elif ready:
            parts.append(ready)
            yield ready
        else:
            for chunk in self.llm.generate(query, self.last_hits, self._history):
                parts.append(chunk)
                yield chunk
        self._pending_query = None
        reply = "".join(parts).strip()
        if not reply:
            return
        self._history.append({"role": "user", "content": query})
        self._history.append({"role": "assistant", "content": reply})
        if self._history_limit:
            self._history = self._history[-self._history_limit :]

    def clear(self) -> None:
        self._history.clear()
        self._topics.clear()
        self._pending_query = None
        self.last_hits = []

    def answer(self, query: str) -> str:
        self.retrieve(query)
        return "".join(self.answer_stream(query))


class VoicePipeline:
    """Step 2: mic → STT → TextPipeline → sentence TTS."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.text = TextPipeline(config)
        self.stt = SttEngine(config)
        self.tts = TtsEngine(config)

    def reply_sentences(self, query: str):
        yield from sentences_from_tokens(self.text.answer_stream(query))
