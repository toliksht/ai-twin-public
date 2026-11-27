"""Склеить прогоны речи в один файл для Unsloth.

Читает lora/jobs/zhitie, letters, zhukovskaya — файл llm.jsonl.
SKIP и пустые ответы выбрасывает. Пишет lora/speech.jsonl
с колонками instruction и output.

    python datasets/books/rasputin/lora/merge_speech.py
"""

from __future__ import annotations

import json
from pathlib import Path

JOBS = Path(__file__).resolve().parent / "jobs"
OUT = Path(__file__).resolve().parent / "speech.jsonl"
BOOKS = ("zhitie", "letters", "zhukovskaya")


def parse(raw):
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if not text or text == "SKIP":
        return {"field": "SKIP"}
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def main() -> None:
    rows = []
    seen = set()
    for book in BOOKS:
        path = JOBS / book / "llm.jsonl"
        kept = skipped = bad = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = parse(json.loads(line).get("llm_structured_1"))
            if not isinstance(item, dict):
                bad += 1
                continue
            if item.get("field") == "SKIP" or item.get("output") == "SKIP":
                skipped += 1
                continue
            instruction = str(item.get("instruction") or "").strip()
            answer = str(item.get("answer") or item.get("output") or "").strip()
            if not instruction or not answer or instruction == "SKIP" or answer == "SKIP":
                skipped += 1
                continue
            key = " ".join((instruction + "\n" + answer).lower().split())
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            rows.append({"instruction": instruction, "output": answer})
            kept += 1
        print(book, "kept", kept, "skipped", skipped, "bad", bad)
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    OUT.write_text(body + ("\n" if body else ""), encoding="utf-8")
    print("total", len(rows), OUT)


if __name__ == "__main__":
    main()
