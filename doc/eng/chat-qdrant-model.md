# Text core: Qdrant and the LoRA

**Status:** built. Launch: `python main.py --mode text`.  
**This is not a web chat.** There is no form that loads a LoRA, no dialogue list, and no API. The adapter path is set in `config.yaml`.

## Goal

A console question searches cards in the collection `rasputin` and answers with Qwen3-8B-FP8 plus the current LoRA, in the role of Rasputin.

## One turn

```text
Line
  → a pronoun may become a name, for search only
  → embedder on CPU
  → Qdrant localhost:6333, collection rasputin
  → the fact sheet is read aloud when the question is recognized
  → otherwise one book card enters the prompt, if score ≥ min_score
  → a token stream in the console
```

Thresholds and the prompt are in `layers_and_prompt.md`. Session history is 30 turns. A batch run clears history and the name memory before each question.

```text
python main.py --mode text --questions eval\questions.txt --out eval\questions.runN.txt
```

An empty line in the interactive console quits. A line that starts with `#` is skipped in a batch.

## Search

Embedder `paraphrase-multilingual-mpnet-base-v2`, size 768, CPU. The console shows `top_k` cards after the sheet decision. The prompt receives `llm.context_hits` (currently 1), and only when the score is at least `embedder.min_score` (0.4).

The fact sheet (`book_id: facts`) and the books are searched together. From 0.80 a sheet is read as written. Between 0.72 and 0.80 it is read only when the card's question matches what was asked. Otherwise the sheet is removed and the model sees a book. Neighboring sheets above 0.80 are separated by the words of the question, not by cosine alone.

Fiction cards yield to documentary cards when there are enough of those. On a death question, junk death cards are dropped when a murder card is present.

Search may receive a name in place of «она» or «а в каком году?». The previous question is not appended whole. The model receives the original sentence.

## Model

Base `Qwen/Qwen3-8B-FP8`, device `cuda`, not 4-bit. Thinking is off. The adapter is the Unsloth directory in `llm.lora_dir` (currently `Qwen_Qwen3-8B-FP8_1794058035`). The role text is `datasets/books/rasputin/prompt_for_chat.txt`.

Reply length is bounded by `max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`, and `no_repeat_ngram_size`.

## Cards

Live facts are in `datasets/books/rasputin/rag/cards/*.jsonl`. A full rebuild is `rasputin-rag/create_collection_improved.py`: the collection is deleted and filled again. `rejects.jsonl` and cards shorter than 20 words are skipped. Restarting `qdrant.exe` from the same folder keeps the points on disk.

## Done when

1. With Qdrant running, the console prints cards and a reply.
2. A question batch writes a file and does not carry history between lines.
3. `--mode voice` and `--mode avatar` use the same `TextPipeline`.
4. There is no web UI, and that matches the task.
