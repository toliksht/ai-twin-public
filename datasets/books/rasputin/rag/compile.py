"""Собрать карточки RAG из ответов модели.

Ждет jobs/<книга>/<проход>/llm.jsonl. Если отдельного файла нет,
берет chunks.jsonl, когда в нем уже есть llm_structured_1.

Одна карточка = один факт = одна строка в cards/<книга>__<проход>.jsonl.
Цитата обязана находиться в чанке. Чужой type, пустой наблюдатель
у характера и цитата не из фрагмента уходят в cards/rejects.jsonl.

Проверка без книг: python compile.py --self-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

RAG_DIR = Path(__file__).resolve().parent
BOOKS_PATH = RAG_DIR / "books.json"
JOBS = RAG_DIR / "jobs"
CARDS = RAG_DIR / "cards"

PASS_TYPE = {
    "events": "event",
    "beliefs": "belief",
    "character": "character",
}

SUBTYPES = {
    "event": {
        "встреча",
        "беседа",
        "визит",
        "поездка",
        "прибытие",
        "отъезд",
        "аудиенция",
        "молитва",
        "религиозная_деятельность",
        "исцеление",
        "попытка_исцеления",
        "рекомендация",
        "назначение",
        "увольнение",
        "болезнь",
        "лечение",
        "расследование",
        "наблюдение",
        "допрос",
        "арест",
        "нападение",
        "покушение",
        "ранение",
        "обнаружение_тела",
        "смерть",
        "убийство",
        "похороны",
        "выступление",
        "переписка",
        "публикация",
        "прочее_событие",
    },
    "belief": {
        "вера",
        "нравственное_учение",
        "политическое_мнение",
        "самоописание",
        "прямая_речь",
        "пересказанная_речь",
    },
    "character": {
        "нрав",
        "привычка",
        "манера_речи",
        "манера_поведения",
        "отношение_к_людям",
        "репутация",
    },
}

SUBTYPE_FIX = {
    "проче_событие": "прочее_событие",
    "прочее": "прочее_событие",
}

IMPORTANCE = {
    "high": "high",
    "medium": "medium",
    "low": "low",
    "высокая": "high",
    "средняя": "medium",
    "низкая": "low",
}

TYPE_FIX = {
    "event": "event",
    "belief": "belief",
    "character": "character",
    "событие": "event",
    "убеждение": "belief",
    "характер": "character",
}

CANONICAL = "Григорий Ефимович Распутин"
SELF_KINDS = {"автобиография", "письмо"}


def load_books() -> dict[str, dict]:
    data = json.loads(BOOKS_PATH.read_text(encoding="utf-8"))
    return {book["id"]: book for book in data["books"]}


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = (
        text.replace("«", " ")
        .replace("»", " ")
        .replace("“", " ")
        .replace("”", " ")
        .replace("—", " ")
        .replace("–", " ")
        .replace("-", " ")
        .replace("‐", " ")
        .replace("\u00ad", "")
    )
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_llm(raw) -> tuple[list | None, str | None]:
    if raw is None:
        return None, "empty"
    if isinstance(raw, list):
        return raw, None
    if isinstance(raw, dict):
        if raw.get("field") == "SKIP" or raw.get("output") == "SKIP":
            return [], None
        return [raw], None
    if not isinstance(raw, str):
        return None, "not_json"
    text = raw.strip()
    if not text or text == "SKIP":
        return [], None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, "not_json"
    if isinstance(payload, list):
        return payload, None
    if isinstance(payload, dict):
        return [payload], None
    return None, "not_json"


def as_list(value) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    return []


def quote_in_chunk(quote: str, chunk: str) -> bool:
    if "..." in quote or "…" in quote:
        return False
    folded_quote = normalize(quote)
    if len(folded_quote) < 40:
        return False
    return folded_quote in normalize(chunk)


def render_card(fact: dict, book: dict) -> str:
    observer = fact["observer"] or "не назван"
    lines = [
        f"Григорий Ефимович Распутин. Тип: {fact['type']}/{fact['subtype']}.",
        (
            f"Источник: {book['source_kind']}, {book['title']}. "
            f"Наблюдатель: {observer}."
        ),
    ]
    if fact["date"]:
        lines.append(f"Время: {fact['date']}.")
    if fact["location"]:
        lines.append(f"Место: {fact['location']}.")
    lines.append(fact["description"].strip())
    lines.append(f"Цитата: «{fact['evidence_quote'].strip()}»")
    return "\n".join(lines)


def validate_fact(item, pass_name: str, book: dict, chunk: str) -> tuple[dict | None, str | None]:
    if not isinstance(item, dict):
        return None, "not_object"
    expected = PASS_TYPE[pass_name]
    raw_type = str(item.get("type") or expected).strip().lower()
    fact_type = TYPE_FIX.get(raw_type)
    if fact_type != expected:
        return None, "wrong_type"
    subtype = str(item.get("subtype") or "").strip()
    subtype = SUBTYPE_FIX.get(subtype, subtype)
    if subtype not in SUBTYPES[fact_type]:
        return None, "bad_subtype"
    description = str(item.get("description") or "").strip()
    quote = str(item.get("evidence_quote") or "").strip()
    if len(description.split()) < 8:
        return None, "short_description"
    if "распутин" not in normalize(description):
        return None, "no_name_in_description"
    if not quote_in_chunk(quote, chunk):
        return None, "quote_not_in_chunk"
    observer = str(item.get("observer") or "").strip()
    if fact_type == "character" and not observer:
        return None, "no_observer"
    if fact_type == "belief" and book["source_kind"] not in SELF_KINDS and not observer:
        return None, "no_observer"
    if book["source_kind"] in SELF_KINDS and not observer:
        observer = CANONICAL
    importance = IMPORTANCE.get(str(item.get("importance") or "").strip().lower(), "medium")
    return (
        {
            "type": fact_type,
            "subtype": subtype,
            "name": CANONICAL,
            "aliases_in_chunk": as_list(item.get("aliases_in_chunk")),
            "observer": observer,
            "date": str(item.get("date") or "").strip(),
            "location": str(item.get("location") or "").strip(),
            "participants": as_list(item.get("participants")),
            "importance": importance,
            "description": description,
            "evidence_quote": quote,
        },
        None,
    )


def result_files() -> list[Path]:
    found: list[Path] = []
    if not JOBS.exists():
        return found
    for folder in sorted(JOBS.glob("*/*")):
        if not folder.is_dir():
            continue
        llm = folder / "llm.jsonl"
        chunks = folder / "chunks.jsonl"
        if llm.exists():
            found.append(llm)
        elif chunks.exists() and "llm_structured_1" in chunks.read_text(encoding="utf-8"):
            found.append(chunks)
    return found


def compile_file(path: Path, books: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    book_id = path.parent.parent.name
    pass_name = path.parent.name
    book = books.get(book_id)
    if book is None or pass_name not in PASS_TYPE:
        return [], [{"file": str(path), "reason": "unknown_job"}]
    cards: list[dict] = []
    rejects: list[dict] = []
    seen: set[str] = set()
    for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            rejects.append({"file": str(path), "line": line_num, "reason": "bad_line"})
            continue
        if "llm_structured_1" not in row:
            continue
        chunk = str(row.get("chunk_text") or "")
        facts, error = parse_llm(row.get("llm_structured_1"))
        if error:
            rejects.append({"file": str(path), "line": line_num, "reason": error})
            continue
        for item in facts or []:
            fact, reason = validate_fact(item, pass_name, book, chunk)
            if reason or fact is None:
                rejects.append(
                    {
                        "file": book_id,
                        "pass": pass_name,
                        "line": line_num,
                        "reason": reason,
                        "chunk_id": row.get("chunk_id", ""),
                    }
                )
                continue
            key = normalize(fact["evidence_quote"])
            if key in seen:
                continue
            seen.add(key)
            stored = {
                "type": f"{fact['type']}/{fact['subtype']}",
                "name": fact["name"],
                "observer": fact["observer"],
                "importance": fact["importance"],
                "description": fact["description"],
                "evidence_quote": fact["evidence_quote"],
            }
            cards.append(
                {
                    "chunk_text": render_card(fact, book),
                    "source_file": row.get("source_file", ""),
                    "book_id": book_id,
                    "source_kind": book["source_kind"],
                    "source_title": book["title"],
                    "narrator": book["narrator"],
                    "pass": pass_name,
                    "chunk_id": row.get("chunk_id", ""),
                    **fact,
                    "llm_structured_1": json.dumps([stored], ensure_ascii=False),
                }
            )
    return cards, rejects


def write_outputs(files: list[Path]) -> None:
    books = load_books()
    CARDS.mkdir(parents=True, exist_ok=True)
    all_rejects: list[dict] = []
    total = 0
    for path in files:
        cards, rejects = compile_file(path, books)
        all_rejects.extend(rejects)
        out = CARDS / f"{path.parent.parent.name}__{path.parent.name}.jsonl"
        body = "\n".join(json.dumps(card, ensure_ascii=False) for card in cards)
        out.write_text(body + ("\n" if body else ""), encoding="utf-8")
        print(f"{out.name}: карточек {len(cards)}, отброшено {len(rejects)}")
        total += len(cards)
    reject_path = CARDS / "rejects.jsonl"
    reject_body = "\n".join(json.dumps(item, ensure_ascii=False) for item in all_rejects)
    reject_path.write_text(reject_body + ("\n" if reject_body else ""), encoding="utf-8")
    print(f"Всего карточек: {total}")


def self_test() -> None:
    book = {
        "id": "yusupov",
        "title": "Конец Распутина",
        "source_kind": "мемуары",
        "narrator": "Феликс Юсупов",
    }
    chunk = (
        "И потому, когда Распутин был убит, его смерть была встречена всеобщим ликованием. "
        "Ловкому старцу нетрудно было заставить Вырубову уверовать в свою святость."
    )
    good = {
        "type": "event",
        "subtype": "убийство",
        "observer": "Феликс Юсупов",
        "importance": "high",
        "description": "Григорий Ефимович Распутин был убит, и его смерть встретили ликованием.",
        "evidence_quote": "когда Распутин был убит, его смерть была встречена всеобщим ликованием",
    }
    character = {
        "type": "character",
        "subtype": "репутация",
        "observer": "",
        "description": "Григорий Ефимович Распутин казался Вырубовой святым и легко внушал ей эту веру.",
        "evidence_quote": "Ловкому старцу нетрудно было заставить Вырубову уверовать в свою святость.",
    }
    fact, reason = validate_fact(good, "events", book, chunk)
    assert reason is None and fact is not None, reason
    assert "Григорий Ефимович Распутин" in render_card(fact, book)
    assert "Феликс Юсупов" in render_card(fact, book)
    _, reason = validate_fact(character, "character", book, chunk)
    assert reason == "no_observer", reason
    drifted = dict(good)
    drifted["evidence_quote"] = "Распутин был отравлен в подвале Юсупова ночью"
    _, reason = validate_fact(drifted, "events", book, chunk)
    assert reason == "quote_not_in_chunk", reason
    facts, error = parse_llm("```json\n[" + json.dumps(good, ensure_ascii=False) + "]\n```")
    assert error is None and facts and len(facts) == 1
    facts, error = parse_llm("SKIP")
    assert error is None and facts == []
    print("self-test ok")


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать карточки RAG из ответов модели")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    files = [Path(item) for item in args.files] if args.files else result_files()
    if not files:
        print("Нет llm.jsonl. Сначала прогони задания из jobs/ и сохрани ответ как llm.jsonl.", file=sys.stderr)
        raise SystemExit(1)
    write_outputs(files)


if __name__ == "__main__":
    main()
