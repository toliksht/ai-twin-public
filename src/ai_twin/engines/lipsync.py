from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd

from ai_twin.config import AppConfig

_WINDOW = "Rasputin"
# Fractions of models/avatar/rasputin.jpg: center x, center y, radius x, radius y.
_EYES = (
    (0.470, 0.343, 0.050, 0.024),
    (0.674, 0.355, 0.048, 0.022),
)


_MOUTH_NAMES = ("closed", "a", "o", "i", "teeth")
# 1.0 keeps the drawing. Lower values pull the lips closer so the mouth opens less.
_MOUTH_OPEN = {
    "closed": 1.0,
    "a": 0.55,
    "o": 0.82,
    "i": 0.88,
    "teeth": 0.8,
}
_Clip = tuple[np.ndarray, int, np.ndarray, list[str] | None]


class LipsyncEngine:
    """Keep one OpenCV window and move the mouth with the spoken reply.

    Five drawings (closed, а, о, и, teeth) are fitted onto the same face.
    Letters of the reply pick the drawing for each loud frame. A blink and a
    small nod sit on top. If those drawings are missing, the beard still
    shifts with loudness. Neural lipsync stays out of VRAM.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        image_path = config.avatar_image
        if not image_path.exists():
            raise FileNotFoundError(f"Avatar image not found: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read avatar image: {image_path}")
        self._image = image
        self._mouths = _fit_mouths(image, image_path.parent / "mouths")
        self._fps = int(config.raw["avatar"].get("target_fps", 25))
        self._lock = threading.Lock()
        self._closed = False
        self._stop_clip = False
        self._playing = False
        self._envelope: np.ndarray | None = None
        self._visemes: list[str] | None = None
        self._started = 0.0
        self._duration = 0.0
        now = time.perf_counter()
        self._blink_started = now - 10.0
        self._next_blink = now + 2.4
        self._stream: sd.OutputStream | None = None
        self._pending = 0
        self._clips: queue.Queue[_Clip | None] = queue.Queue()
        self._speech_started = threading.Event()
        self._clip_done = threading.Event()
        self._audio_thread = threading.Thread(
            target=self._audio_loop,
            name="rasputin-speaker",
            daemon=True,
        )
        self._audio_thread.start()
        self._thread = threading.Thread(
            target=self._ui_loop,
            name="rasputin-portrait",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._closed = True
        self._stop_clip = True
        self._abort_stream()
        self._clips.put(None)
        self._thread.join(timeout=2.0)
        self._audio_thread.join(timeout=2.0)
        self._drop_stream()

    def begin_reply(self) -> None:
        self._stop_clip = False

    def enqueue(self, wav: np.ndarray, sample_rate: int, text: str = "") -> None:
        """Queue one sentence. The next sentence can be prepared while this one plays."""
        if self._stop_clip or self._closed:
            return
        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return
        envelope = _envelope(audio, sample_rate, self._fps)
        visemes = _viseme_frames(text, envelope) if self._mouths else None
        speech = np.ascontiguousarray(audio, dtype=np.float32)
        with self._lock:
            self._pending += 1
        self._clips.put((speech, sample_rate, envelope, visemes))

    def wait_done(self) -> None:
        while not self._closed:
            with self._lock:
                idle = self._pending == 0 and not self._playing
            if idle:
                return
            time.sleep(0.05)

    def play(self, wav: np.ndarray, sample_rate: int, text: str = "") -> None:
        self.begin_reply()
        self.enqueue(wav, sample_rate, text)
        self.wait_done()

    def _audio_loop(self) -> None:
        """Play replies on one output stream. Idle is real silence, no added hiss."""
        stream: sd.OutputStream | None = None
        rate = 0
        while not self._closed:
            try:
                item = self._clips.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            audio, sample_rate, envelope, visemes = item
            try:
                if self._stop_clip or self._closed:
                    self._discard_queued()
                    continue
                if stream is None or rate != sample_rate or not stream.active:
                    self._drop_stream()
                    try:
                        stream = self._open_output(sample_rate)
                    except (sd.PortAudioError, RuntimeError):
                        stream = None
                        continue
                    rate = sample_rate
                with self._lock:
                    self._envelope = envelope
                    self._visemes = visemes
                    self._duration = audio.size / sample_rate
                    self._started = time.perf_counter()
                    self._playing = True
                self._speech_started.set()
                block = max(1, int(sample_rate * 0.08))
                pos = 0
                try:
                    while pos < audio.size and not self._stop_clip and not self._closed:
                        stream.write(audio[pos : pos + block])
                        pos += block
                    if not self._stop_clip:
                        stream.write(np.zeros(int(sample_rate * 0.12), dtype=np.float32))
                except (sd.PortAudioError, RuntimeError):
                    self._drop_stream()
                    stream = None
                if self._stop_clip:
                    self._discard_queued()
            finally:
                with self._lock:
                    self._playing = False
                    self._envelope = None
                    self._visemes = None
                    self._pending = max(0, self._pending - 1)
                self._clip_done.set()

    def _discard_queued(self) -> None:
        while True:
            try:
                extra = self._clips.get_nowait()
            except queue.Empty:
                return
            if extra is None:
                self._clips.put(None)
                return
            with self._lock:
                self._pending = max(0, self._pending - 1)

    def _open_output(self, sample_rate: int) -> sd.OutputStream:
        stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            latency="high",
        )
        stream.start()
        self._stream = stream
        return stream

    def _abort_stream(self) -> None:
        stream = self._stream
        if stream is None:
            return
        try:
            stream.abort()
        except (sd.PortAudioError, RuntimeError):
            pass

    def _drop_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.close()
        except (sd.PortAudioError, RuntimeError):
            pass

    def frame_at(
        self,
        opening: float,
        blink: float = 0.0,
        nod: float = 0.0,
        mouth: str = "",
    ) -> np.ndarray:
        if mouth and mouth in self._mouths:
            canvas = self._mouths[mouth]
        else:
            canvas = _warp_beard(self._image, opening)
        if blink > 0.05:
            canvas = _blink(canvas, blink)
        pixels = int(round(nod))
        if pixels != 0:
            canvas = _shift_y(canvas, pixels)
        return canvas

    def _pose(self, now: float) -> tuple[float, float, float, str]:
        with self._lock:
            playing = self._playing
            envelope = self._envelope
            started = self._started
            visemes = self._visemes
        opening = 0.0
        nod = 0.0
        mouth = "closed" if self._mouths else ""
        if playing and envelope is not None and envelope.size:
            index = int((now - started) * self._fps)
            if index >= 0:
                index = min(index, int(envelope.size) - 1)
                opening = float(envelope[index])
                if visemes is not None and index < len(visemes):
                    mouth = visemes[index]
            nod = opening * 5.0
        return opening, self._blink_amount(now), nod, mouth

    def _blink_amount(self, now: float) -> float:
        if now >= self._next_blink:
            self._blink_started = now
            self._next_blink = now + 3.4
        elapsed = now - self._blink_started
        duration = 0.16
        if elapsed < 0.0 or elapsed > duration:
            return 0.0
        half = duration / 2
        if elapsed < half:
            return elapsed / half
        return 1.0 - (elapsed - half) / half

    def _ui_loop(self) -> None:
        try:
            cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
            delay = max(1, int(1000 / self._fps))
            while not self._closed:
                frame = self.frame_at(*self._pose(time.perf_counter()))
                cv2.imshow(_WINDOW, frame)
                key = cv2.waitKey(delay) & 0xFF
                if key in (27, ord("q")):
                    self._stop_clip = True
                    self._abort_stream()
                if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except cv2.error:
            self._stop_clip = True
        finally:
            self._closed = True
            try:
                cv2.destroyWindow(_WINDOW)
            except cv2.error:
                pass


def _fit_mouths(base: np.ndarray, folder: Path) -> dict[str, np.ndarray]:
    """Paste each mouth drawing onto the base face. Empty if a drawing is missing."""
    if not folder.is_dir():
        return {}
    fitted: dict[str, np.ndarray] = {}
    for name in _MOUTH_NAMES:
        path = folder / f"rasputin_mouth_{name}.jpg"
        if not path.exists():
            return {}
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return {}
        fitted[name] = _paste_mouth(base, image, _MOUTH_OPEN[name])
    return fitted


def _paste_mouth(base: np.ndarray, mouth: np.ndarray, open_scale: float = 1.0) -> np.ndarray:
    aligned = _align_face(base, mouth)
    if open_scale < 0.99:
        aligned = _smaller_mouth(aligned, open_scale)
    height, width = base.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    cv2.ellipse(
        mask,
        (int(width * 0.50), int(height * 0.60)),
        (int(width * 0.16), int(height * 0.12)),
        0,
        0,
        360,
        255,
        -1,
    )
    soft = cv2.GaussianBlur(mask, (0, 0), max(1.0, width * 0.018))
    alpha = soft.astype(np.float32) / 255.0
    mixed = aligned.astype(np.float32) * alpha[:, :, None]
    mixed += base.astype(np.float32) * (1.0 - alpha[:, :, None])
    return np.clip(mixed, 0, 255).astype(np.uint8)


def _smaller_mouth(image: np.ndarray, open_scale: float) -> np.ndarray:
    """Pull the lips toward the mouth center. The face outside that spot stays put."""
    height, width = image.shape[:2]
    center_y = height * 0.60
    center_x = width * 0.50
    radius_y = height * 0.14
    radius_x = width * 0.18
    ys, xs = np.indices((height, width))
    distance = np.sqrt(((xs - center_x) / radius_x) ** 2 + ((ys - center_y) / radius_y) ** 2)
    strength = np.clip(1.0 - distance, 0.0, 1.0) ** 1.4
    factor = 1.0 + strength * (1.0 / open_scale - 1.0)
    map_x = xs.astype(np.float32)
    map_y = (center_y + (ys - center_y) * factor).astype(np.float32)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _align_face(base: np.ndarray, mouth: np.ndarray) -> np.ndarray:
    """Match the mouth drawing to the base using the two irises. Fall back to a resize."""
    height, width = base.shape[:2]
    src = _iris_pair(mouth)
    dst = _iris_pair(base)
    if src is None or dst is None:
        return cv2.resize(mouth, (width, height), interpolation=cv2.INTER_LINEAR)
    scale = float(np.linalg.norm(dst[1] - dst[0]) / max(np.linalg.norm(src[1] - src[0]), 1.0))
    angle = np.degrees(
        np.arctan2(dst[1, 1] - dst[0, 1], dst[1, 0] - dst[0, 0])
        - np.arctan2(src[1, 1] - src[0, 1], src[1, 0] - src[0, 0])
    )
    center = (float(src[:, 0].mean()), float(src[:, 1].mean()))
    matrix = cv2.getRotationMatrix2D(center, float(angle), scale)
    rotated = matrix[:, :2] @ center + matrix[:, 2]
    target = (float(dst[:, 0].mean()), float(dst[:, 1].mean()))
    matrix[:, 2] += (target[0] - rotated[0], target[1] - rotated[1])
    return cv2.warpAffine(
        mouth,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _iris_pair(image: np.ndarray) -> np.ndarray | None:
    height, width = image.shape[:2]
    blue, _, red = (channel.astype(np.int16) for channel in cv2.split(image))
    score = np.zeros((height, width), np.int16)
    y0, y1 = int(height * 0.25), int(height * 0.50)
    x0, x1 = int(width * 0.28), int(width * 0.85)
    score[y0:y1, x0:x1] = (blue - red)[y0:y1, x0:x1]
    mask = ((score > 35) & (blue > 90)).astype(np.uint8)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    points = []
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < 80:
            continue
        points.append(centroids[index])
    if len(points) < 2:
        return None
    points.sort(key=lambda point: point[0])
    return np.array(points[:2], np.float32)


def _viseme_frames(text: str, envelope: np.ndarray) -> list[str]:
    """Spread reply letters across the loud part of the clip. Silence stays closed."""
    count = int(envelope.size)
    frames = ["closed"] * count
    loud = np.flatnonzero(envelope >= 0.06)
    if loud.size == 0:
        return frames
    start = int(loud[0])
    spoken = _spread_visemes(text, int(loud[-1]) - start + 1)
    frames[start : start + len(spoken)] = spoken
    return frames


def _spread_visemes(text: str, count: int) -> list[str]:
    if count <= 0:
        return []
    pieces: list[tuple[str, float]] = []
    for char in text.casefold():
        name = _viseme_name(char)
        if name is None:
            if char.isspace() or char in ",.;:!?…-—":
                pieces.append(("closed", 0.55))
            continue
        pieces.append((name, 1.45 if name in ("a", "o", "i") else 0.85))
    if not pieces:
        return ["closed"] * count
    total = sum(weight for _, weight in pieces)
    frames: list[str] = []
    filled = 0.0
    for name, weight in pieces:
        filled += weight
        target = int(round(filled / total * count))
        while len(frames) < target:
            frames.append(name)
    while len(frames) < count:
        frames.append(frames[-1])
    return frames[:count]


def _viseme_name(char: str) -> str | None:
    if char in "ая":
        return "a"
    if char in "оёую":
        return "o"
    if char in "иыэе":
        return "i"
    if char in "мбп":
        return "closed"
    if char in "вгджзйклнрстфхцчшщ":
        return "teeth"
    return None


def _warp_beard(image: np.ndarray, opening: float) -> np.ndarray:
    height, width = image.shape[:2]
    y0 = int(height * 0.55)
    y1 = int(height * 0.88)
    shift = int(np.clip(opening, 0.0, 1.0) * 28)
    if shift <= 0:
        return image.copy()
    band = image[y0:y1]
    stretched = cv2.resize(
        band,
        (width, band.shape[0] + shift),
        interpolation=cv2.INTER_LINEAR,
    )
    canvas = image.copy()
    end = min(height, y0 + stretched.shape[0])
    patch = stretched[: end - y0]
    alpha = _beard_mask(patch.shape[0], width)
    base = canvas[y0:end].astype(np.float32)
    canvas[y0:end] = np.clip(
        patch.astype(np.float32) * alpha + base * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)
    return canvas


def _blink(image: np.ndarray, amount: float) -> np.ndarray:
    canvas = image.copy()
    height, width = canvas.shape[:2]
    strength = float(np.clip(amount, 0.0, 1.0))
    for cx, cy, rx, ry in _EYES:
        x0 = max(0, int((cx - rx) * width))
        x1 = min(width, int((cx + rx) * width))
        y0 = max(0, int((cy - ry) * height))
        y1 = min(height, int((cy + ry) * height))
        if x1 <= x0 or y1 <= y0:
            continue
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.ellipse(
            mask,
            ((x1 - x0) // 2, (y1 - y0) // 2),
            (max(1, (x1 - x0) // 2 - 1), max(1, (y1 - y0) // 2 - 1)),
            0,
            0,
            360,
            255,
            -1,
        )
        soft = cv2.GaussianBlur(mask, (0, 0), 1.4).astype(np.float32) / 255.0
        factor = 1.0 - 0.55 * strength * soft
        region = canvas[y0:y1, x0:x1].astype(np.float32)
        canvas[y0:y1, x0:x1] = np.clip(region * factor[:, :, None], 0, 255).astype(np.uint8)
    return canvas


def _shift_y(image: np.ndarray, pixels: int) -> np.ndarray:
    out = np.empty_like(image)
    if pixels > 0:
        out[:pixels] = image[0]
        out[pixels:] = image[:-pixels]
    else:
        pixels = -pixels
        out[-pixels:] = image[-1]
        out[:-pixels] = image[pixels:]
    return out


def _beard_mask(height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (width // 2, int(height * 0.45)),
        (int(width * 0.28), int(height * 0.48)),
        0,
        0,
        360,
        255,
        -1,
    )
    soft = cv2.GaussianBlur(mask, (0, 0), max(1.0, width * 0.012))
    return (soft.astype(np.float32) / 255.0)[:, :, None]


def _envelope(audio: np.ndarray, sample_rate: int, fps: int) -> np.ndarray:
    hop = max(1, int(sample_rate / fps))
    frames = max(1, int(np.ceil(audio.size / hop)))
    padded = np.pad(audio, (0, frames * hop - audio.size))
    chunks = padded.reshape(frames, hop)
    rms = np.sqrt(np.mean(np.square(chunks), axis=1) + 1e-8)
    peak = float(np.percentile(rms, 95))
    if peak < 1e-4:
        return np.zeros(frames, dtype=np.float32)
    opened = np.clip(rms / peak, 0.0, 1.0)
    if frames > 2:
        opened[1:-1] = (opened[:-2] + opened[1:-1] + opened[2:]) / 3
    return opened.astype(np.float32)
