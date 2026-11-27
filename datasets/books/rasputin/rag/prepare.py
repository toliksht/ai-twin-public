"""Собрать задания на три прохода извлечения.

Читает чанки книг из books.json, отбрасывает оглавления и куски без
Распутина и кладет в jobs/<книга>/<проход>/ готовый prompt.txt и chunks.jsonl.
В prompt остается плейсхолдер {{ chunk_text }} — его подставляет внешний прогон.

Дальше ответ модели сохрани в ту же папку как llm.jsonl
(поля chunk_text, source_file, llm_structured_1) и запусти compile.py.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RAG_DIR = Path(__file__).resolve().parent
BOOKS_PATH = RAG_DIR / "books.json"
PROMPTS = RAG_DIR / "prompts"
JOBS = RAG_DIR / "jobs"

PASSES = ("events", "beliefs", "character")
NAME_NEEDLES = (
    "распутин",
    "григорий",
    "гришка",
    "гриша",
    "старец",
)
R_ABBREV = re.compile(r"(?<![0-9A-Za-zА-Яа-яЁё])Р\.")


def load_books() -> list[dict]:
    data = json.loads(BOOKS_PATH.read_text(encoding="utf-8"))
    return data["books"]


def fill_prompt(pass_name: str, book: dict) -> str:
    template = (PROMPTS / f"{pass_name}.txt").read_text(encoding="utf-8")
    replacements = {
        "{{source_kind}}": book["source_kind"],
        "{{source_title}}": book["title"],
        "{{narrator}}": book["narrator"],
        "{{alias_note}}": book["alias_note"],
    }
    text = template
    for key, value in replacements.items():
        text = text.replace(key, value)
    if "{{ chunk_text }}" not in text:
        raise SystemExit(f"В промпте {pass_name} нет плейсхолдера {{{{ chunk_text }}}}")
    return text


def source_paths(book: dict) -> list[Path]:
    paths: list[Path] = []
    for rel in book.get("files", []):
        paths.append(ROOT / rel)
    for rel in book.get("directories", []):
        folder = ROOT / rel
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".txt", ".jsonl"}:
                continue
            if path.name == "prompt.txt" or path.name.endswith("_100.txt"):
                continue
            paths.append(path)
    return paths


def iter_records(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        payload = json.loads(raw)
        return [item for item in payload if isinstance(item, dict)]
    records = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if isinstance(item, dict):
            records.append(item)
    return records


def chunk_of(record: dict) -> str:
    text = record.get("chunk_text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    blob = record.get("input")
    if isinstance(blob, str) and "Source context:" in blob:
        return blob.split("Source context:", 1)[1].strip()
    return ""


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def digit_ratio(text: str) -> float:
    digits = sum(char.isdigit() for char in text)
    letters = sum(char.isalpha() for char in text)
    total = digits + letters
    if total == 0:
        return 1.0
    return digits / total


def mentions_rasputin(text: str, book: dict) -> bool:
    folded = normalize(text)
    if any(needle in folded for needle in NAME_NEEDLES):
        return True
    for needle in book.get("needles", []):
        if normalize(needle) in folded:
            return True
    if book.get("abbreviation_r") and R_ABBREV.search(text):
        return True
    return False


def keep_chunk(text: str, book: dict) -> bool:
    words = text.split()
    min_words = int(book.get("min_words", 40))
    if len(words) < min_words:
        return False
    if text.count("Глава") > 8 and len(words) < 120:
        return False
    if digit_ratio(text) > 0.35 and sum(char.isalpha() for char in text) < 250:
        return False
    if book.get("keep_without_name"):
        return True
    return mentions_rasputin(text, book)


def collect_chunks(book: dict) -> tuple[list[dict], list[str]]:
    seen: set[str] = set()
    chunks: list[dict] = []
    notes: list[str] = []
    for path in source_paths(book):
        if not path.exists():
            notes.append(f"нет файла: {path.relative_to(ROOT)}")
            continue
        try:
            records = iter_records(path)
        except json.JSONDecodeError as exc:
            notes.append(f"битый json: {path.name}: {exc}")
            continue
        taken = 0
        for record in records:
            text = chunk_of(record)
            if not text or not keep_chunk(text, book):
                continue
            key = normalize(text)
            if key in seen:
                continue
            seen.add(key)
            taken += 1
            chunks.append(
                {
                    "chunk_text": text,
                    "source_file": str(record.get("source_file") or path.name),
                    "book_id": book["id"],
                }
            )
        notes.append(f"{path.name}: чанков {taken}")
    return chunks, notes


def write_jobs(books: list[dict], only_book: str | None, only_pass: str | None) -> None:
    if JOBS.exists():
        pass
    total = 0
    for book in books:
        if only_book and book["id"] != only_book:
            continue
        chunks, notes = collect_chunks(book)
        print(f"\n{book['id']} — {book['title']}")
        for note in notes:
            print(f"  {note}")
        if book.get("note"):
            print(f"  заметка: {book['note']}")
        print(f"  к прогону: {len(chunks)}")
        passes = book.get("passes", list(PASSES))
        for pass_name in passes:
            if only_pass and pass_name != only_pass:
                continue
            if pass_name not in PASSES:
                raise SystemExit(f"Неизвестный проход: {pass_name}")
            folder = JOBS / book["id"] / pass_name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "prompt.txt").write_text(fill_prompt(pass_name, book), encoding="utf-8")
            lines = []
            for index, chunk in enumerate(chunks, start=1):
                row = dict(chunk)
                row["pass"] = pass_name
                row["chunk_id"] = f"{book['id']}-{pass_name}-{index:04d}"
                lines.append(json.dumps(row, ensure_ascii=False))
            (folder / "chunks.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            total += len(lines)
    print(f"\nЗаданий записано: {total}")
    print(f"Папка: {JOBS}")
    print("Ответ модели сохрани как llm.jsonl рядом с chunks.jsonl, затем запусти compile.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовить три прохода извлечения для RAG")
    parser.add_argument("--book", help="id книги из books.json")
    parser.add_argument("--pass", dest="pass_name", choices=PASSES, help="один проход")
    args = parser.parse_args()
    write_jobs(load_books(), args.book, args.pass_name)


if __name__ == "__main__":
    main()
