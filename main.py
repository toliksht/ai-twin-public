from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ai_twin.config import AppConfig, load_config
from ai_twin.engines.lipsync import LipsyncEngine
from ai_twin.pipeline import TextPipeline, VoicePipeline
from ai_twin.sentences import sentences_from_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local AI twin avatar")
    parser.add_argument(
        "--mode",
        choices=("text", "voice", "avatar"),
        default="text",
        help="text = step 1, voice = step 2, avatar = step 3+",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="text file, one question per line; runs them and exits",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write Q/A (default: next to --questions, .answers.txt)",
    )
    return parser.parse_args()


def _print_hits(hits) -> None:  # type: ignore[no-untyped-def]
    if hits:
        print("RAG:")
        for hit in hits:
            print(f"  [{hit.score:.3f}] {hit.source}")
    else:
        print("RAG: no hits")


def _load_questions(path: Path) -> list[str]:
    questions: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        questions.append(line)
    return questions


def run_questions(config: AppConfig, questions_path: Path, out_path: Path) -> None:
    questions = _load_questions(questions_path)
    if not questions:
        raise SystemExit(f"No questions in {questions_path}")
    print(f"Loading embedder + LLM. {len(questions)} questions. Qdrant must be running...\n")
    pipeline = TextPipeline(config)
    blocks: list[str] = []
    for index, query in enumerate(questions, start=1):
        pipeline.clear()
        print(f"[{index}/{len(questions)}] {query}", flush=True)
        reply = pipeline.answer(query).strip()
        hits = pipeline.last_hits
        sources = ", ".join(f"{hit.source} ({hit.score:.2f})" for hit in hits) or "no hits"
        block = f"Q: {query}\nRAG: {sources}\nA: {reply}\n"
        blocks.append(block)
        print(block, flush=True)
    out_path.write_text("\n".join(blocks), encoding="utf-8")
    print(f"Wrote {out_path}")


def run_text(config: AppConfig) -> None:
    print("Loading embedder + LLM. Qdrant must already be running...\n")
    pipeline = TextPipeline(config)
    print("Text core ready. Empty line exits.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not query:
            return
        _print_hits(pipeline.retrieve(query))
        print("Twin: ", end="", flush=True)
        for chunk in pipeline.answer_stream(query):
            print(chunk, end="", flush=True)
        print("\n")


def run_voice(config: AppConfig) -> None:
    print("Loading embedder + LLM + Whisper + TTS. Qdrant must already be running...\n")
    voice = VoicePipeline(config)
    print(
        "Voice ready. Speak a phrase; recording starts on voice and stops on silence. "
        "Press q to quit. Text tests: python main.py --mode text\n"
    )
    while True:
        try:
            query = voice.stt.listen_once()
        except KeyboardInterrupt:
            print()
            return
        except Exception as exc:
            print(f"STT error: {exc}")
            continue
        if query is None:
            return
        if not query:
            print("Empty transcript, listening again.\n")
            continue
        print(f"You: {query}")
        _print_hits(voice.text.retrieve(query))
        print("Twin: ", end="", flush=True)

        def _tokens():
            for chunk in voice.text.answer_stream(query):
                print(chunk, end="", flush=True)
                yield chunk

        for sentence in sentences_from_tokens(_tokens()):
            if config.tts_enabled:
                try:
                    voice.tts.speak_text(sentence)
                except Exception as exc:
                    print(f"\nTTS error: {exc}")
        print("\n")


def run_avatar(config: AppConfig) -> None:
    print("Loading embedder + LLM + Whisper + TTS. Qdrant must already be running...\n")
    voice = VoicePipeline(config)
    portrait = LipsyncEngine(config)
    print(
        "Avatar ready. The portrait stays open. Speak a phrase; it moves with the answer. "
        "Press q while listening to quit, Esc in the video window to stop the clip.\n"
    )
    try:
        while True:
            try:
                query = voice.stt.listen_once()
            except KeyboardInterrupt:
                print()
                return
            except Exception as exc:
                print(f"STT error: {exc}")
                continue
            if query is None:
                return
            if not query:
                print("Empty transcript, listening again.\n")
                continue
            print(f"You: {query}")
            _print_hits(voice.text.retrieve(query))
            print("Twin: ", end="", flush=True)

            def _tokens():
                for chunk in voice.text.answer_stream(query):
                    print(chunk, end="", flush=True)
                    yield chunk

            portrait.begin_reply()
            started = False
            try:
                for sentence in sentences_from_tokens(_tokens()):
                    if not config.tts_enabled:
                        continue
                    try:
                        clip = voice.tts.synthesize(sentence)
                    except Exception as exc:
                        print(f"\nTTS error: {exc}")
                        continue
                    if not started:
                        print("\nPlaying portrait...", flush=True)
                        started = True
                    portrait.enqueue(clip.wav, clip.sample_rate, sentence)
            except Exception as exc:
                print(f"\nAvatar error: {exc}")
            print()
            portrait.wait_done()
    finally:
        portrait.close()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.mode == "text":
        if args.questions is not None:
            out = args.out or args.questions.with_suffix(".answers.txt")
            run_questions(config, args.questions, out)
            return
        run_text(config)
        return
    if args.mode == "avatar":
        run_avatar(config)
        return
    run_voice(config)


if __name__ == "__main__":
    main()
