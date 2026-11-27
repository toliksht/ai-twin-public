from __future__ import annotations

import inspect
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import torch

from ai_twin.config import AppConfig


@dataclass(frozen=True)
class SpeechChunk:
    text: str
    wav: np.ndarray
    sample_rate: int

    @property
    def duration_sec(self) -> float:
        if self.wav.size == 0:
            return 0.0
        return float(self.wav.shape[0] / self.sample_rate)


_STRESS = {
    "put_accent": True,
    "put_yo": True,
    "put_stress_homo": True,
    "put_yo_homo": True,
}


class TtsEngine:
    """Local Russian TTS via Silero v5. Stress and yo are marked automatically."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._sample_rate = config.tts_sample_rate
        self._speaker = config.tts_speaker
        self._tail_ms = int(config.raw["tts"].get("tail_ms", 350))
        self._speed = float(config.raw["tts"].get("speed", 0.86))
        self._hoarse = float(config.raw["tts"].get("hoarse", 0.4))
        self._model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language="ru",
            speaker=config.tts_model,
            trust_repo=True,
        )
        self._model.to("cpu")
        accepted = inspect.signature(self._model.apply_tts).parameters
        self._stress = {name: value for name, value in _STRESS.items() if name in accepted}

    def synthesize(self, text: str) -> SpeechChunk:
        clean = text.strip()
        if not clean:
            return SpeechChunk(text=clean, wav=np.zeros(0, dtype=np.float32), sample_rate=self._sample_rate)
        if clean[-1] not in ".!?…":
            tts_text = clean + "."
        else:
            tts_text = clean
        wav = self._model.apply_tts(
            text=tts_text,
            speaker=self._speaker,
            sample_rate=self._sample_rate,
            **self._stress,
        )
        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        audio = _slower(audio, self._speed)
        audio = _hoarse(audio, self._hoarse, self._sample_rate)
        pad = int(self._sample_rate * self._tail_ms / 1000)
        if pad > 0:
            audio = np.concatenate([audio, np.zeros(pad, dtype=np.float32)])
        return SpeechChunk(text=clean, wav=audio, sample_rate=self._sample_rate)

    def speak_text(self, text: str) -> SpeechChunk:
        chunk = self.synthesize(text)
        if chunk.wav.size:
            sd.play(chunk.wav, chunk.sample_rate, blocking=True)
            time.sleep(0.08)
        return chunk


def _slower(audio: np.ndarray, speed: float) -> np.ndarray:
    """Stretch the clip so speech is slower. Pitch stays. speed 1 is unchanged."""
    speed = float(speed)
    if speed >= 0.995 or speed <= 0.05 or audio.size < 2048:
        return audio
    stretch = 1.0 / speed
    n_fft = 1024
    hop = 256
    window = np.hanning(n_fft).astype(np.float32)
    padded = np.pad(audio, n_fft // 2)
    frames = 1 + max(0, (padded.size - n_fft) // hop)
    if frames < 2:
        return audio
    spec = np.empty((frames, n_fft // 2 + 1), np.complex64)
    for index in range(frames):
        start = index * hop
        spec[index] = np.fft.rfft(padded[start : start + n_fft] * window)
    hop_out = max(hop + 1, int(round(hop * stretch)))
    phase = np.angle(spec[0])
    previous = phase.copy()
    bins = (2.0 * np.pi * hop / n_fft) * np.arange(spec.shape[1])
    out_len = n_fft + hop_out * (frames - 1)
    mixed = np.zeros(out_len, np.float32)
    weight = np.zeros(out_len, np.float32)
    for index in range(frames):
        magnitude = np.abs(spec[index])
        angle = np.angle(spec[index])
        if index:
            delta = angle - previous - bins
            delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
            previous = angle
            phase = phase + bins * (hop_out / hop) + delta * (hop_out / hop)
        frame = np.fft.irfft(magnitude * np.exp(1j * phase), n=n_fft).astype(np.float32)
        start = index * hop_out
        mixed[start : start + n_fft] += frame * window
        weight[start : start + n_fft] += window * window
    heard = weight > 1e-6
    mixed[heard] /= weight[heard]
    trim = int(round((n_fft // 2) * (hop_out / hop)))
    target = int(round(audio.size * stretch))
    mixed = mixed[trim : trim + target]
    src = float(np.max(np.abs(audio)))
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 1e-6 and src > 1e-6:
        mixed *= src / peak
    return mixed.astype(np.float32)


def _hoarse(audio: np.ndarray, amount: float, sample_rate: int) -> np.ndarray:
    """Add a little rasp on the voiced part. Silence stays silence."""
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0.0 or audio.size == 0:
        return audio
    win = max(1, int(sample_rate * 0.02))
    kernel = np.ones(win, np.float32) / win
    envelope = np.convolve(np.abs(audio), kernel, mode="same")
    peak = float(np.percentile(envelope, 95))
    if peak < 1e-4:
        return audio
    voice = np.clip(envelope / peak, 0.0, 1.0)
    drive = 1.0 + 2.2 * amount
    shaped = np.tanh(drive * audio) / np.tanh(drive)
    grit = np.tanh(3.5 * audio) * audio
    raspy = audio * (1.0 - 0.4 * amount) + shaped * (0.4 * amount) + grit * (0.1 * amount)
    noise = np.random.default_rng(1).standard_normal(audio.size).astype(np.float32)
    noise -= np.convolve(noise, np.ones(12, np.float32) / 12, mode="same")
    breath = noise * (voice ** 1.4) * (0.035 * amount)
    mixed = raspy + breath
    gate = np.clip(voice * 6.0, 0.0, 1.0)
    mixed = audio * (1.0 - gate) + mixed * gate
    peak_out = float(np.max(np.abs(mixed)))
    if peak_out > 0.98:
        mixed *= 0.98 / peak_out
    return mixed.astype(np.float32)
