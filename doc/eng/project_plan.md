# Architecture: local Rasputin twin

Windows 11, Python 3.11, CUDA 13 (torch cu130), Qdrant.exe.  
Hardware: RTX 5080, 16 GB. The models are not all resident in VRAM.

The Russian set is `doc/rus/`. If the texts diverge, the code and the Russian file win.

## 1. One turn

One `main.py` process. No asyncio queues. Stages run in order.

1. Input. Text mode reads a line. Voice and avatar use Faster-Whisper `small` on CPU: record while speech is present, stop after silence.
2. Memory. The CPU embedder searches `qdrant.exe`, collection `rasputin`. A pronoun in the search string may be replaced with the last named person. Printed hits are those left after the fact-sheet decision.
3. Reply. Fixed lines first: the empress's children, the name, the parents, then a recognized fact-sheet line. Only otherwise do Qwen3-8B-FP8 and the LoRA stream a retelling of one card. Thinking is off. History is the last 30 turns of the session. Layers and thresholds: `layers_and_prompt.md`.
4. Speech. Silero v5.6 on CPU. Both `--mode voice` and `--mode avatar` speak sentence by sentence and do not wait for the rest of the paragraph.
5. Portrait. An OpenCV window named Rasputin keeps one face and changes the mouth from the letters of that reply while the WAV plays. The 8B stays on the GPU.

A recognized closed fact does not call the model for that turn.

## 2. Memory map

| Piece | Where it runs |
|---|---|
| Qdrant | CPU and disk, port 6333 |
| Embedder paraphrase-multilingual-mpnet-base-v2, 768 | CPU |
| Qwen3-8B-FP8 + LoRA | GPU for the whole session |
| Faster-Whisper small | CPU. CTranslate2 wants CUDA 12; torch is CUDA 13 |
| Silero v5_6_ru, speaker aidar | CPU |
| OpenCV portrait | CPU |

Neural lipsync is not in this table. It must not sit beside the 8B. A later experiment can unload the LLM and then run LivePortrait. That path is not built.

## 3. Tree

```text
ai-twin/
├── main.py                         # text | voice | avatar and the question batch
├── config.yaml
├── requirements-avatar.txt
├── src/ai_twin/
│   ├── config.py
│   ├── pipeline.py                 # prepared lines, then the model
│   ├── topic.py                    # pronoun in search, not in the prompt
│   ├── sentences.py
│   └── engines/
│       ├── rag.py
│       ├── llm.py
│       ├── speech_clean.py        # foreign alphabets and old orthography
│       ├── stt.py
│       ├── tts.py
│       └── lipsync.py             # letter mouths, not neural lips
├── datasets/books/rasputin/        # books, prompt, rag/cards
├── rasputin-rag/                   # create and check the collection
├── eval/                           # questions.txt and runs
├── doc/
│   ├── rus/
│   └── eng/
└── models/avatar/                  # portrait photo, not in git
```

The LoRA lives outside the repo. `config.yaml` field `llm.lora_dir` points at it.

## 4. Built and not built

Built: text core, fact-sheet thresholds, pronoun substitution for search, voice, portrait with five mouths, question batch.

Not built: neural lips, a second TTS (Qwen3-TTS, ESpeech). The previous question is not glued onto the current one. There is no separate grammar pass: the model reply drops foreign alphabets and old orthography.
