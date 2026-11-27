from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    raw: dict
    root: Path

    def resolve(self, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return self.root / path

    @property
    def qdrant_host(self) -> str:
        return self.raw["qdrant"]["host"]

    @property
    def qdrant_port(self) -> int:
        return int(self.raw["qdrant"]["port"])

    @property
    def collection(self) -> str:
        return self.raw["qdrant"]["collection"]

    @property
    def embedder_model(self) -> str:
        return self.raw["embedder"]["model"]

    @property
    def top_k(self) -> int:
        return int(self.raw["embedder"]["top_k"])

    @property
    def min_score(self) -> float:
        return float(self.raw["embedder"].get("min_score", 0.4))

    @property
    def context_hits(self) -> int:
        return int(self.raw["llm"].get("context_hits", 1))

    @property
    def base_model(self) -> str:
        return self.raw["llm"]["base_model"]

    @property
    def lora_dir(self) -> Path | None:
        value = (self.raw["llm"].get("lora_dir") or "").strip()
        if not value:
            return None
        return self.resolve(value)

    @property
    def llm_device(self) -> str:
        return self.raw["llm"].get("device", "cuda")

    @property
    def max_new_tokens(self) -> int:
        return int(self.raw["llm"].get("max_new_tokens", 384))

    @property
    def temperature(self) -> float:
        return float(self.raw["llm"].get("temperature", 0.7))

    @property
    def top_p(self) -> float:
        return float(self.raw["llm"].get("top_p", 0.9))

    @property
    def repetition_penalty(self) -> float:
        return float(self.raw["llm"].get("repetition_penalty", 1.15))

    @property
    def no_repeat_ngram_size(self) -> int:
        return int(self.raw["llm"].get("no_repeat_ngram_size", 12))

    @property
    def load_in_4bit(self) -> bool:
        return bool(self.raw["llm"].get("load_in_4bit", False))

    @property
    def max_context_chars(self) -> int:
        return int(self.raw["llm"].get("max_context_chars", 4000))

    @property
    def history_turns(self) -> int:
        return int(self.raw["llm"].get("history_turns", 6))

    @property
    def system_prompt_file(self) -> Path:
        return self.resolve(self.raw["llm"]["system_prompt_file"])

    @property
    def stt_model(self) -> str:
        return str(self.raw["stt"].get("model", "small"))

    @property
    def stt_device(self) -> str:
        return str(self.raw["stt"].get("device", "cpu"))

    @property
    def stt_language(self) -> str:
        return str(self.raw["stt"].get("language", "ru"))

    @property
    def stt_hotwords(self) -> str:
        return str(self.raw["stt"].get("hotwords", "")).strip()

    @property
    def stt_sample_rate(self) -> int:
        return int(self.raw["stt"].get("sample_rate", 16000))

    @property
    def stt_max_seconds(self) -> int:
        return int(self.raw["stt"].get("max_seconds", 20))

    @property
    def stt_input_device(self):
        return self.raw["stt"].get("input_device")

    @property
    def stt_vad(self) -> bool:
        return bool(self.raw["stt"].get("vad", True))

    @property
    def stt_silence_ms(self) -> int:
        return int(self.raw["stt"].get("silence_ms", 800))

    @property
    def stt_min_speech_ms(self) -> int:
        return int(self.raw["stt"].get("min_speech_ms", 250))

    @property
    def stt_pad_ms(self) -> int:
        return int(self.raw["stt"].get("pad_ms", 300))

    @property
    def tts_enabled(self) -> bool:
        return bool(self.raw["tts"].get("enabled", True))

    @property
    def tts_model(self) -> str:
        return str(self.raw["tts"].get("model", "v5_6_ru"))

    @property
    def tts_speaker(self) -> str:
        return str(self.raw["tts"].get("speaker", "aidar"))

    @property
    def tts_sample_rate(self) -> int:
        return int(self.raw["tts"].get("sample_rate", 48000))

    @property
    def avatar_image(self) -> Path:
        return self.resolve(self.raw["avatar"].get("image", "models/avatar/rasputin.jpg"))

    @property
    def avatar_video(self) -> Path:
        return self.resolve(self.raw["avatar"]["video"])


def load_config(path: Path | None = None) -> AppConfig:
    config_path = path or (REPO_ROOT / "config.yaml")
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return AppConfig(raw=raw, root=REPO_ROOT)
