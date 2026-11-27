from __future__ import annotations

import msvcrt
import queue
import re
import sys
import time
from collections import deque

import numpy as np
import sounddevice as sd

from ai_twin.config import AppConfig

FRAME_SAMPLES = 512  # 32 ms at 16 kHz, also Silero VAD's native size
# Stems only. "голова" is a different word and must stay.
_NAME_STEMS = (
    ("вирубов", "Вырубов"),
    ("верубов", "Вырубов"),
    ("вырубав", "Вырубов"),
    ("вырубов", "Вырубов"),
    ("галовин", "Головин"),
    ("каловин", "Головин"),
    ("головин", "Головин"),
)


class ListenAborted(Exception):
    """User pressed q while waiting for a phrase."""


class SttEngine:
    """Microphone capture with VAD (speech start, silence end) + Faster-Whisper."""

    def __init__(self, config: AppConfig) -> None:
        from faster_whisper import WhisperModel

        self._config = config
        self._WhisperModel = WhisperModel
        self._on_gpu = False
        self._model = self._load_whisper(prefer_cuda=config.stt_device.startswith("cuda"))
        device = sd.query_devices(self._input_device(), "input")
        print(f"Mic: {device['name']} ({int(device['default_samplerate'])} Hz)", flush=True)
        self._vad = _SileroVad(config.stt_sample_rate) if config.stt_vad else None
        if config.stt_vad:
            kind = "silero" if self._vad.ready else "energy"
            print(
                f"VAD: {kind}, start on speech, end after {config.stt_silence_ms} ms silence",
                flush=True,
            )

    def _load_whisper(self, prefer_cuda: bool):  # type: ignore[no-untyped-def]
        name = self._config.stt_model
        if prefer_cuda:
            try:
                model = self._WhisperModel(name, device="cuda", compute_type="float16")
                self._on_gpu = True
                return model
            except Exception as exc:
                print(f"Whisper CUDA unavailable ({exc}). Using CPU.", file=sys.stderr)
        self._on_gpu = False
        print("Whisper on CPU (CTranslate2 needs CUDA 12 cuBLAS; this venv is CUDA 13).", flush=True)
        return self._WhisperModel(name, device="cpu", compute_type="int8")

    def listen_once(self) -> str | None:
        try:
            audio = self._record_vad() if self._config.stt_vad else self._record_push_to_talk()
        except ListenAborted:
            return None
        duration = audio.size / max(self._config.stt_sample_rate, 1)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        print(f"Recorded {duration:.1f}s, peak {peak:.3f}", flush=True)
        if audio.size == 0 or duration < 0.3 or peak < 0.02:
            if peak < 0.02 and duration >= 0.3:
                print("Too quiet, listening again.", flush=True)
            return ""
        try:
            return self._transcribe(audio)
        except Exception as exc:
            if self._on_gpu and "cublas" in str(exc).lower():
                print("Whisper CUDA failed at runtime, reloading on CPU.", flush=True)
                self._model = self._load_whisper(prefer_cuda=False)
                return self._transcribe(audio)
            raise

    def _transcribe(self, audio: np.ndarray) -> str:
        kwargs = {
            "language": self._config.stt_language,
            "vad_filter": False,
            "beam_size": 5,
            "temperature": 0.0,
        }
        hotwords = self._config.stt_hotwords
        if hotwords:
            kwargs["hotwords"] = hotwords
        segments, _info = self._model.transcribe(audio, **kwargs)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return _fix_name_stems(text)

    def _input_device(self):
        return self._config.stt_input_device

    def _record_push_to_talk(self) -> np.ndarray:
        chunks: list[np.ndarray] = []

        def on_audio(indata, _frames, _time, status) -> None:  # type: ignore[no-untyped-def]
            if status:
                print(status, file=sys.stderr)
            chunks.append(indata.copy())

        _flush_keypresses()
        print("Recording... speak now, then press any key to stop (min 1s).", flush=True)
        with sd.InputStream(
            samplerate=self._config.stt_sample_rate,
            channels=1,
            dtype="float32",
            device=self._input_device(),
            callback=on_audio,
        ):
            _wait_for_stop_key(1.0, self._config.stt_max_seconds)
        return _concat_limit(chunks, self._config.stt_sample_rate * self._config.stt_max_seconds)

    def _record_vad(self) -> np.ndarray:
        sample_rate = self._config.stt_sample_rate
        frame = FRAME_SAMPLES
        min_speech = max(1, int(self._config.stt_min_speech_ms / 1000 * sample_rate / frame))
        max_silence = max(1, int(self._config.stt_silence_ms / 1000 * sample_rate / frame))
        pad_frames = max(1, int(self._config.stt_pad_ms / 1000 * sample_rate / frame))
        max_frames = int(self._config.stt_max_seconds * sample_rate / frame)
        incoming: queue.Queue[np.ndarray | None] = queue.Queue()

        def on_audio(indata, _frames, _time, status) -> None:  # type: ignore[no-untyped-def]
            if status:
                print(status, file=sys.stderr)
            incoming.put(indata.copy().reshape(-1))

        _flush_keypresses()
        if self._vad is not None:
            self._vad.reset()
        print("Listening...", flush=True)
        preroll: deque[np.ndarray] = deque(maxlen=pad_frames)
        spoken: list[np.ndarray] = []
        pending = np.zeros(0, dtype=np.float32)
        in_speech = False
        voiced = 0
        silent = 0
        noise = 0.01
        started_at = time.monotonic()

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=self._input_device(),
            blocksize=frame,
            callback=on_audio,
        ):
            while True:
                if _quit_pressed():
                    raise ListenAborted
                try:
                    piece = incoming.get(timeout=0.05)
                except queue.Empty:
                    if time.monotonic() - started_at > self._config.stt_max_seconds + 30:
                        return np.zeros(0, dtype=np.float32)
                    continue
                pending = np.concatenate([pending, piece])
                while pending.size >= frame:
                    chunk = pending[:frame]
                    pending = pending[frame:]
                    speaking = self._is_speech(chunk, noise)
                    rms = float(np.sqrt(np.mean(np.square(chunk))) + 1e-8)
                    if not in_speech:
                        noise = 0.95 * noise + 0.05 * rms
                        preroll.append(chunk)
                        if speaking:
                            voiced += 1
                        else:
                            voiced = 0
                        if voiced >= min_speech:
                            in_speech = True
                            silent = 0
                            spoken = list(preroll)
                            print("Speech...", flush=True)
                        continue
                    spoken.append(chunk)
                    if speaking:
                        silent = 0
                    else:
                        silent += 1
                    if silent >= max_silence:
                        print("Silence, stopping phrase.", flush=True)
                        audio = np.concatenate(spoken) if spoken else np.zeros(0, dtype=np.float32)
                        return audio[: sample_rate * self._config.stt_max_seconds]
                    if len(spoken) >= max_frames:
                        print("Recording cap reached.", flush=True)
                        audio = np.concatenate(spoken)
                        return audio[: sample_rate * self._config.stt_max_seconds]

    def _is_speech(self, chunk: np.ndarray, noise: float) -> bool:
        if self._vad is not None and self._vad.ready:
            return self._vad.is_speech(chunk)
        rms = float(np.sqrt(np.mean(np.square(chunk))) + 1e-8)
        return rms > max(0.02, noise * 4.0)


class _SileroVad:
    def __init__(self, sample_rate: int) -> None:
        self.ready = False
        self._iterator = None
        if sample_rate != 16000:
            return
        try:
            import torch

            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                trust_repo=True,
            )
            vad_iterator = utils[3]
            self._iterator = vad_iterator(model, sampling_rate=16000, threshold=0.5)
            self._torch = torch
            self.ready = True
            self._speaking = False
        except Exception as exc:
            print(f"Silero VAD unavailable ({exc}). Using energy VAD.", file=sys.stderr)

    def reset(self) -> None:
        self._speaking = False
        if self._iterator is not None and hasattr(self._iterator, "reset_states"):
            self._iterator.reset_states()

    def is_speech(self, chunk: np.ndarray) -> bool:
        if not self.ready:
            return False
        tensor = self._torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32))
        result = self._iterator(tensor)
        if result and "start" in result:
            self._speaking = True
        elif result and "end" in result:
            self._speaking = False
        return self._speaking


def _fix_name_stems(text: str) -> str:
    for wrong, right in _NAME_STEMS:
        text = re.sub(wrong, right, text, flags=re.IGNORECASE)
    return text


def _concat_limit(chunks: list[np.ndarray], max_samples: int) -> np.ndarray:
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(chunks, axis=0).reshape(-1)
    return audio[:max_samples]


def _flush_keypresses() -> None:
    while msvcrt.kbhit():
        msvcrt.getch()


def _quit_pressed() -> bool:
    if not msvcrt.kbhit():
        return False
    key = msvcrt.getch()
    if key in {b"q", b"Q"}:
        return True
    return False


def _wait_for_stop_key(min_seconds: float, max_seconds: float) -> None:
    started = time.monotonic()
    while True:
        elapsed = time.monotonic() - started
        if elapsed >= max_seconds:
            print("Recording cap reached.", flush=True)
            return
        if elapsed >= min_seconds and msvcrt.kbhit():
            _flush_keypresses()
            return
        time.sleep(0.05)
