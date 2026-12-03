# AI twin

A local talking portrait of Grigory Rasputin. One machine, no internet. The person types or speaks; the twin answers in a synthesized voice and moves the mouth on a portrait.

Search runs first, against a local Qdrant collection. A recognized fact is spoken as a prepared line. Otherwise Qwen3-8B with a LoRA adapter retells one found card, or says it does not remember.

## Demo

[Watch the demo](doc/rasputin%20demo.mp4) (3 minutes). Prepared lines first, then the model answers.

The same recording sits on the last slides of the [Russian deck](doc/slides.md) and the [English deck](doc/slides-en.md). GitHub does not play a video embedded inside those slides, so the link above is the one that opens the player.

## Not in this repository

Book texts, the book list, RAG cards, training pairs, and model weights stay out. Qwen3-8B is downloaded separately under its own license. `config.yaml` points the LoRA at `models/lora_adapter`, which is empty here. The portrait in `models/avatar/` is an original drawing.

## License

This repository is released under the [Unlicense](LICENSE). You can copy, change, and sell it with no conditions. Qwen3-8B is not included and stays under its own license.

## Slides

The talk is a Marp deck.

- English: [doc/slides-en.md](doc/slides-en.md)
- Russian: [doc/slides.md](doc/slides.md)

## Source code

### The running twin

| File | What it does |
|---|---|
| `main.py` | Entry point. `--mode text` is a typed chat, `--mode voice` listens and speaks, `--mode avatar` adds the portrait. `--questions` runs a list of questions and writes the answers to a file. |
| `src/ai_twin/__init__.py` | Package marker. Holds the version. |
| `src/ai_twin/config.py` | Reads `config.yaml` into `AppConfig`: Qdrant, the embedder, the model, the voice, and the portrait paths. |
| `src/ai_twin/pipeline.py` | One turn. Fixed lines first (name, parents, the empress's children, a recognized fact sheet). Otherwise search, then the model. `VoicePipeline` speaks each finished sentence while the rest is still being written. |
| `src/ai_twin/topic.py` | Rewrites the search text only. A short "she" or "and in what year?" is looked up with the last named person filled in. The model still sees the original question. |
| `src/ai_twin/sentences.py` | Splits the model's token stream on `.`, `?`, and `!`, so the first finished sentence can be spoken before the reply is done. |
| `src/ai_twin/engines/__init__.py` | Re-exports the engines used by the pipeline. |
| `src/ai_twin/engines/rag.py` | Embeds the question and searches the `rasputin` collection. Decides when a fact-sheet card is close enough to be spoken as written. |
| `src/ai_twin/engines/llm.py` | Loads Qwen3-8B and the LoRA, builds the prompt from one card, and streams the reply. |
| `src/ai_twin/engines/stt.py` | Listens on the microphone. Silero VAD finds the start of speech and the silence after it. Faster-Whisper writes the phrase as text. |
| `src/ai_twin/engines/tts.py` | Speaks a sentence with Silero, a little slower and with a light rasp. |
| `src/ai_twin/engines/lipsync.py` | Keeps one portrait window open. Five mouth drawings (closed, "a", "o", "i", teeth) follow the letters of the line being spoken. |
| `src/ai_twin/engines/speech_clean.py` | Cleans the model's words before they are printed or spoken: drops foreign letters, stress marks, and old orthography. Prepared fact-sheet lines skip this. |

### Building the search cards and the training file

These scripts prepare data. They are not part of a live conversation. The book files they read are not in this repository.

| File | What it does |
|---|---|
| `datasets/books/rasputin/rag/prepare.py` | Reads a local book list, drops empty pieces, and writes one prompt plus chunks for each pass: events, beliefs, character. The book list is not in this repository. |
| `datasets/books/rasputin/rag/compile.py` | Turns the model's extraction output into one card per fact. A quote that is not in the fragment goes to `rejects.jsonl`. |
| `datasets/books/rasputin/lora/merge_speech.py` | Joins the speech runs from the Life, the letters, and Zhukovskaya's notes into `speech.jsonl`. Drops `SKIP`, empty lines, and duplicates. |
| `rasputin-rag/create_collection_improved.py` | Deletes the local `rasputin` collection and loads the card files into Qdrant. |
| `rasputin-rag/check_collection.py` | Prints the collection summary from Qdrant. |
| `rasputin-rag/check_loading_rag.py` | Prints a few stored cards, without vectors. |
| `rasputin-rag/test_search.py` | Embeds one hardcoded question and prints the nearest cards. |
