# Stage 2: local voice on the text core

**Status:** built.  
**Depends on:** `python main.py --mode text`.  
**Related:** `product_spec.md`, `project_plan.md`.

## Goal

Same pipeline, microphone in and speakers out, one Python process.

```text
Microphone → Faster-Whisper small (CPU)
          → TextPipeline (prepared line, or RAG + LoRA)
          → sentences → Silero v5_6_ru, speaker aidar → speakers
```

`--mode text` stays. Launch: `python main.py --mode voice`. No browser, no API, no microservices.

## How a turn works

Recording starts when speech is detected and stops after silence (`stt.silence_ms`, 800). `q` quits. The transcript is printed, then the RAG lines, then the reply. Each finished sentence is spoken as it arrives. A recognized closed fact is the prepared sentence and is spoken as that sentence.

Empty audio is ignored and the loop listens again. A missing microphone or a TTS failure is printed; the process stays up.

## Stack

| Piece | Choice |
|---|---|
| STT | Faster-Whisper `small`, CPU, `ru`, 16 kHz, max 20 s |
| VAD | Silero VAD, stop on silence. Not push-to-talk |
| RAG / LLM | existing `TextPipeline` |
| TTS | Silero hub model `v5_6_ru`, speaker `aidar`, 48 kHz, CPU. Then a little slower (`tts.speed` 0.86) and a little hoarse (`tts.hoarse` 0.4). Rasp sits on the voice; the silence tail stays empty |
| Playback | `sounddevice` |
| Stress | Silero flags `put_accent`, `put_yo`, `put_stress_homo`, `put_yo_homo` when the model accepts them |

Silero reads the string. It does not fix case, number, or names. Kokoro and Piper are not in this stage.

## Avatar hook

`synthesize` returns an in-process `SpeechChunk`: text, wav, sample rate. Voice mode plays sentence by sentence. Avatar mode calls `synthesize` on each finished sentence and queues it.

## Out of scope

Web UI, audio upload, always-on listening that hears the speakers, voice cloning, a latency SLA, neural lips.

## Done when

1. `python main.py --mode voice` hears a short Russian question and prints it.
2. The reply uses the same `TextPipeline` as text mode.
3. The reply is spoken locally.
4. `--mode text` still works.
5. One turn with Whisper on CPU does not OOM the 5080.
